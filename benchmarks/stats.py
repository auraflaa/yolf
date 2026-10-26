# Copyright 2026 Anonymous Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Bootstrap uncertainty estimates for benchmark results.

The resampling unit is the image, not the detection.  Detections from the same
image are correlated, so resampling detections would produce intervals that are
far too narrow.  Everything is seeded and standard-library-only, which keeps a
reported interval reproducible on a different machine.
"""

from __future__ import annotations

import math
import random
import statistics
from typing import Any, Callable, Dict, Iterable, List, Sequence

CI_METHOD = "percentile"


def percentile(values: Sequence[float], fraction: float) -> float:
    """Return a linearly interpolated percentile in ``[0, 1]``."""
    if not values:
        raise ValueError("percentile requires at least one value")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be between 0 and 1")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _statistic(name: str) -> Callable[[Sequence[float]], float]:
    if name == "mean":
        return lambda values: float(statistics.mean(values))
    if name == "median":
        return lambda values: float(statistics.median(values))
    if name == "p95":
        return lambda values: percentile(values, 0.95)
    if name == "min":
        return lambda values: float(min(values))
    if name == "max":
        return lambda values: float(max(values))
    raise ValueError(
        "statistic must be one of mean, median, p95, min, max, or a callable"
    )


def bootstrap_samples(
    size: int, n_resamples: int, seed: int
) -> Iterable[List[int]]:
    """Yield deterministic bootstrap index samples with replacement."""
    if size < 0:
        raise ValueError("size must be non-negative")
    if n_resamples < 0:
        raise ValueError("n_resamples must be non-negative")
    rng = random.Random(seed)
    for _ in range(n_resamples):
        yield [rng.randrange(size) for _ in range(size)]


def bootstrap_ci(
    values: Sequence[float],
    *,
    statistic: str | Callable[[Sequence[float]], float] = "mean",
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Percentile bootstrap confidence interval for one statistic."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if n_resamples < 0:
        raise ValueError("n_resamples must be non-negative")
    samples = [float(value) for value in values]
    if not samples:
        return {
            "estimate": None,
            "lower": None,
            "upper": None,
            "confidence": confidence,
            "n_resamples": n_resamples,
            "seed": seed,
            "method": CI_METHOD,
            "reason": "no observations",
        }

    function = _statistic(statistic) if isinstance(statistic, str) else statistic
    estimate = float(function(samples))
    if n_resamples < 1 or len(samples) < 2:
        return {
            "estimate": estimate,
            "lower": None,
            "upper": None,
            "confidence": confidence,
            "n_resamples": max(n_resamples, 0),
            "seed": seed,
            "method": CI_METHOD,
            "reason": (
                "at least two observations and one resample are required"
            ),
        }

    estimates = [
        float(function([samples[index] for index in sample]))
        for sample in bootstrap_samples(len(samples), n_resamples, seed)
    ]
    alpha = (1.0 - confidence) / 2.0
    return {
        "estimate": estimate,
        "lower": percentile(estimates, alpha),
        "upper": percentile(estimates, 1.0 - alpha),
        "confidence": confidence,
        "n_resamples": n_resamples,
        "seed": seed,
        "method": CI_METHOD,
    }


def bootstrap_estimates(
    values: Sequence[float],
    *,
    statistic: str | Callable[[Sequence[float]], float] = "mean",
    n_resamples: int = 1000,
    seed: int = 42,
) -> List[float]:
    """Return the bootstrap distribution itself (useful for diagnostics)."""
    samples = [float(value) for value in values]
    function = _statistic(statistic) if isinstance(statistic, str) else statistic
    return [
        float(function([samples[index] for index in sample]))
        for sample in bootstrap_samples(len(samples), n_resamples, seed)
    ]


def ci_from_estimates(
    estimates: Sequence[float],
    *,
    estimate: float,
    confidence: float = 0.95,
    n_resamples: int | None = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Summarise a precomputed bootstrap distribution.

    ``run.py`` uses this for metrics whose point estimate comes from the full
    sample and whose resampled values require re-running the evaluator.  Pass
    the distribution rather than a list of per-image values.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if not estimates:
        return {
            "estimate": float(estimate),
            "lower": None,
            "upper": None,
            "confidence": confidence,
            "n_resamples": 0,
            "seed": seed,
            "method": CI_METHOD,
            "reason": "no bootstrap estimates",
        }
    alpha = (1.0 - confidence) / 2.0
    return {
        "estimate": float(estimate),
        "lower": percentile(estimates, alpha),
        "upper": percentile(estimates, 1.0 - alpha),
        "confidence": confidence,
        "n_resamples": (
            len(estimates) if n_resamples is None else n_resamples
        ),
        "seed": seed,
        "method": CI_METHOD,
    }


def paired_bootstrap_delta(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    statistic: str | Callable[[Sequence[float]], float] = "mean",
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Bootstrap the paired difference ``a - b``.

    The two sequences must be aligned by image.  This is the right interval for
    a comparative claim, because it removes between-image variance shared by
    both methods.
    """
    if len(values_a) != len(values_b):
        raise ValueError("paired samples must have the same length")
    return bootstrap_ci(
        [float(a) - float(b) for a, b in zip(values_a, values_b)],
        statistic=statistic,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )


def interval_overlaps(first: Dict[str, Any], second: Dict[str, Any]) -> bool | None:
    """Whether two CI dictionaries overlap; ``None`` when either is missing."""
    first_lower = first.get("lower")
    first_upper = first.get("upper")
    second_lower = second.get("lower")
    second_upper = second.get("upper")
    if None in (first_lower, first_upper, second_lower, second_upper):
        return None
    return not (first_upper < second_lower or second_upper < first_lower)
