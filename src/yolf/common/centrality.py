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

"""Canonical centrality-kernel names.

The kernels describe *what the score measures*, not a version number:

- ``gaussian``       -- 2D Gaussian coverage integral (default)
- ``corridor``       -- scale-weighted corridor occupancy
- ``projection``     -- scale-weighted projection-effective score
- ``corridor_raw``   -- corridor occupancy without scale weighting
- ``projection_raw`` -- projection-effective score without scale weighting
- ``projection_soft``-- soft inner-edge sigmoid projection
- ``distance``       -- plain normalized distance from the tile center

The short family names ``centrality``, ``co``, and ``pe`` are accepted as
friendly aliases. Legacy research version spellings are accepted so frozen
benchmark protocols and external configurations remain runnable.
"""

from typing import Tuple

from yolf.errors import ConfigurationError

CENTRALITY_MODES: Tuple[str, ...] = (
    "gaussian",
    "corridor",
    "projection",
    "corridor_raw",
    "projection_raw",
    "projection_soft",
    "distance",
)

CENTRALITY_ALIASES = {
    "centrality": "gaussian",
    "co": "corridor",
    "pe": "projection",
    # Descriptive historical names for the plain distance kernel.
    "original": "distance",
    "base": "distance",
    # Legacy research version spellings used by frozen protocols and configs.
    "co_v1": "corridor_raw",
    "co_v2": "corridor",
    "co_v4": "gaussian",
    "pe_v1": "projection_raw",
    "pe_v2": "projection",
    "pe_v4": "projection_soft",
}


def canonical_centrality_mode(value: str) -> str:
    """Return the canonical kernel name, or raise an actionable error."""
    mode = str(value).strip().lower().replace("-", "_")
    mode = CENTRALITY_ALIASES.get(mode, mode)
    if mode not in CENTRALITY_MODES:
        raise ConfigurationError(
            f"Unknown centrality kernel {value!r}.",
            code="INVALID_GNMS_MODE",
            details={"gnms_mode": value, "valid": list(CENTRALITY_MODES)},
            remediation=(
                "Choose one of: gaussian (default), corridor, projection, "
                "corridor_raw, projection_raw, projection_soft, or distance."
            ),
        )
    return mode


__all__ = ["CENTRALITY_MODES", "CENTRALITY_ALIASES", "canonical_centrality_mode"]
