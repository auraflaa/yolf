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

"""Compare two ledger runs without hiding incompatibilities.

This is deliberately a *comparability* check, not a significance test.  It
refuses to compare different datasets, splits, evaluation protocols, or image
samples unless the caller explicitly overrides the check, and it reports
whether confidence intervals overlap.  Overlapping intervals are not evidence
of no difference, and non-overlapping intervals are not a formal paired test.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from .ledger import find_entry, ledger_path
from .stats import interval_overlaps

REPO_ROOT = Path(__file__).resolve().parent.parent
METRICS_BY_MODE = {
    "map": ("mAP", "mAP50", "mAP75"),
    "ap": ("AP", "precision", "recall", "f1"),
}


class CompareError(ValueError):
    """Raised when a run cannot be loaded or compared."""


def _run_dir(entry: Mapping[str, Any]) -> Path:
    value = entry.get("run_dir")
    if not value:
        raise CompareError(f"run {entry.get('run_id')!r} has no run_dir")
    path = Path(str(value))
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def load_run(
    run_id: str, ledger: str | Path | None = None
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Load a ledger entry and its ``run.json`` document."""
    entry = find_entry(run_id, ledger_path(ledger))
    if entry is None:
        raise CompareError(f"run_id not found: {run_id}")
    run_dir = _run_dir(entry)
    document_path = run_dir / "run.json"
    document: Dict[str, Any] = {}
    if document_path.is_file():
        try:
            with document_path.open("r", encoding="utf-8") as handle:
                parsed = json.load(handle)
        except json.JSONDecodeError as exc:
            raise CompareError(f"{document_path}: invalid JSON ({exc})") from exc
        if isinstance(parsed, dict):
            document = parsed
    return entry, document


def _protocol(entry: Mapping[str, Any], document: Mapping[str, Any]) -> Mapping[str, Any]:
    value = entry.get("protocol") or document.get("protocol")
    return value if isinstance(value, Mapping) else {}


def _evaluation(entry: Mapping[str, Any]) -> Mapping[str, Any]:
    value = entry.get("evaluation")
    return value if isinstance(value, Mapping) else {}


def _metric_value(entry: Mapping[str, Any], name: str) -> float | None:
    value = (entry.get("metrics") or {}).get(name)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _interval(entry: Mapping[str, Any], name: str) -> Mapping[str, Any] | None:
    uncertainty = (entry.get("metrics") or {}).get("uncertainty") or {}
    metrics = uncertainty.get("metrics") or {}
    value = metrics.get(name)
    return value if isinstance(value, Mapping) else None


def _compute_mean(entry: Mapping[str, Any]) -> float | None:
    compute = (entry.get("metrics") or {}).get("compute") or {}
    if not compute.get("available"):
        return None
    value = (compute.get("detector_patches_per_image") or {}).get("mean")
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def compare_entries(
    first: Mapping[str, Any],
    second: Mapping[str, Any],
    *,
    allow_different_samples: bool = False,
    allow_different_protocols: bool = False,
) -> Dict[str, Any]:
    """Compare two loaded ledger entries and report every mismatch."""
    errors: List[str] = []
    warnings: List[str] = []

    first_dataset = first.get("dataset") or {}
    second_dataset = second.get("dataset") or {}
    for field in ("name", "split", "manifest_sha256"):
        left = first_dataset.get(field)
        right = second_dataset.get(field)
        if left != right:
            message = f"dataset {field} differs: {left!r} vs {right!r}"
            if field == "manifest_sha256" and allow_different_samples:
                warnings.append(message + " (allowed: samples are not paired)")
            else:
                errors.append(message)

    first_eval = _evaluation(first)
    second_eval = _evaluation(second)
    for field in ("mode", "eval_iou", "label_namespace"):
        left = first_eval.get(field)
        right = second_eval.get(field)
        if left != right:
            errors.append(
                f"evaluation {field} differs: {left!r} vs {right!r}"
            )

    first_protocol = _protocol(first, {})
    second_protocol = _protocol(second, {})
    if first_protocol and second_protocol:
        if first_protocol.get("sha256") != second_protocol.get("sha256"):
            message = (
                "protocol differs: "
                f"{first_protocol.get('name')!r} vs "
                f"{second_protocol.get('name')!r}"
            )
            if allow_different_protocols:
                warnings.append(message)
            else:
                errors.append(message)
    elif not allow_different_protocols:
        errors.append("at least one run has no frozen protocol")
    else:
        warnings.append("at least one run has no frozen protocol")

    for label, entry in (("first", first), ("second", second)):
        if entry.get("status") != "current":
            warnings.append(
                f"{label} run status is {entry.get('status')!r}, not 'current'"
            )

    mode = str(first_eval.get("mode") or "map")
    metric_names = METRICS_BY_MODE.get(mode, METRICS_BY_MODE["map"])
    comparisons: Dict[str, Any] = {}
    for name in metric_names:
        left = _metric_value(first, name)
        right = _metric_value(second, name)
        if left is None or right is None:
            comparisons[name] = {
                "first": left,
                "second": right,
                "delta": None,
                "relative": None,
                "ci_overlap": None,
            }
            continue
        delta = left - right
        comparisons[name] = {
            "first": left,
            "second": right,
            "delta": delta,
            "relative": (delta / right) if right else None,
            "ci_overlap": interval_overlaps(
                _interval(first, name) or {}, _interval(second, name) or {}
            ),
        }

    first_compute = _compute_mean(first)
    second_compute = _compute_mean(second)
    compute_ratio = None
    if first_compute is not None and second_compute is not None:
        if second_compute > 0:
            compute_ratio = first_compute / second_compute
        if compute_ratio is not None and not 0.8 <= compute_ratio <= 1.25:
            warnings.append(
                "compute is not matched: mean detector patches per image "
                f"ratio is {compute_ratio:.2f} (first/second)"
            )
    elif first_compute is None or second_compute is None:
        warnings.append(
            "compute counters are missing for at least one run; no efficiency "
            "claim is supported"
        )

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "first": {
            "run_id": first.get("run_id"),
            "status": first.get("status"),
            "method": (first.get("method") or {}).get("name"),
            "dataset": first_dataset.get("name"),
            "split": first_dataset.get("split"),
            "images": first_dataset.get("images"),
            "protocol": first_protocol.get("name"),
            "protocol_sha256": first_protocol.get("sha256"),
        },
        "second": {
            "run_id": second.get("run_id"),
            "status": second.get("status"),
            "method": (second.get("method") or {}).get("name"),
            "dataset": second_dataset.get("name"),
            "split": second_dataset.get("split"),
            "images": second_dataset.get("images"),
            "protocol": second_protocol.get("name"),
            "protocol_sha256": second_protocol.get("sha256"),
        },
        "metrics": comparisons,
        "compute": {
            "first_patches_per_image": first_compute,
            "second_patches_per_image": second_compute,
            "ratio": compute_ratio,
        },
        "caveat": (
            "Interval overlap is descriptive, not a hypothesis test. For a "
            "paired claim, evaluate both methods on the same manifest and use "
            "an image-level paired bootstrap."
        ),
    }


def format_comparison(result: Mapping[str, Any]) -> str:
    """Render a human-readable comparison."""
    first = result["first"]
    second = result["second"]
    state = "COMPARABLE" if result["ok"] else "INCOMPARABLE"
    lines = [
        f"Comparison: {first['run_id']} vs {second['run_id']}",
        f"Status    : {state}",
        f"Dataset   : {first['dataset']} / {first['split']}",
        f"Images    : {first['images']} vs {second['images']}",
        f"Protocol  : {first['protocol']} vs {second['protocol']}",
        "",
        f"{'metric':<12} {'first':>9} {'second':>9} {'delta':>9} {'relative':>10}  CI overlap",
        "-" * 68,
    ]
    for name, values in result["metrics"].items():
        if values["first"] is None or values["second"] is None:
            lines.append(f"{name:<12} {'-':>9} {'-':>9} {'-':>9} {'-':>10}  -")
            continue
        overlap = values["ci_overlap"]
        overlap_text = "-" if overlap is None else ("yes" if overlap else "no")
        relative_text = (
            "-"
            if values["relative"] is None
            else f"{values['relative']:+.3%}"
        )
        lines.append(
            f"{name:<12} {values['first']:>9.4f} {values['second']:>9.4f} "
            f"{values['delta']:>+9.4f} {relative_text:>10}  {overlap_text}"
        )
    compute = result["compute"]
    lines.extend(
        [
            "",
            "Compute   : "
            f"{compute['first_patches_per_image']} vs "
            f"{compute['second_patches_per_image']} mean patches/image; "
            f"ratio {compute['ratio'] if compute['ratio'] is not None else '-'}",
        ]
    )
    if result["warnings"]:
        lines.append("")
        lines.append("Warnings:")
        lines.extend(f"  - {warning}" for warning in result["warnings"])
    if result["errors"]:
        lines.append("")
        lines.append("Incompatibilities:")
        lines.extend(f"  - {error}" for error in result["errors"])
    lines.extend(["", f"Caveat: {result['caveat']}"])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks compare",
        description=(
            "Check whether two ledger runs are comparable and report metric "
            "differences and confidence-interval overlap."
        ),
    )
    parser.add_argument("run_a", help="First run id")
    parser.add_argument("run_b", help="Second run id")
    parser.add_argument("--ledger", default=None, help="Ledger path")
    parser.add_argument("--json", action="store_true", help="Emit JSON")
    parser.add_argument(
        "--allow-different-samples",
        action="store_true",
        help="Report a different manifest as a warning instead of an error",
    )
    parser.add_argument(
        "--allow-different-protocols",
        action="store_true",
        help="Report a different protocol as a warning instead of an error",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        first, first_document = load_run(args.run_a, args.ledger)
        second, second_document = load_run(args.run_b, args.ledger)
    except CompareError as exc:
        print(f"comparison failed: {exc}", file=sys.stderr)
        return 1

    # Older ledger entries may predate protocol metadata; the run document is
    # the fallback source when it is available.
    if not first.get("protocol") and first_document.get("protocol"):
        first = dict(first, protocol=first_document["protocol"])
    if not second.get("protocol") and second_document.get("protocol"):
        second = dict(second, protocol=second_document["protocol"])

    result = compare_entries(
        first,
        second,
        allow_different_samples=args.allow_different_samples,
        allow_different_protocols=args.allow_different_protocols,
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(format_comparison(result))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
