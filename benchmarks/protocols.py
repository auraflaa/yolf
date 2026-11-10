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

"""Frozen benchmark protocols.

A protocol is the declaration that makes a run citable: dataset split, sample
size and seed, inference parameters, evaluator settings, uncertainty settings,
and compute limits.  It deliberately contains **no results**.  A run marked
``current`` must match one protocol exactly; the ledger records the protocol's
SHA-256 so a reader can tell whether two runs were compared under the same
rules.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping

from .provenance import sha256_json

PROTOCOL_SCHEMA_VERSION = "1.0"
PROTOCOL_DIR = Path(__file__).resolve().parent / "protocols"

# argparse destination -> protocol field.  ``fusion_iou`` is the public CLI
# spelling for the protocol's ``global_nms_threshold``.
DEFAULT_FIELDS = {
    "dataset": "dataset",
    "split": "split",
    "sample_size": "sample_size",
    "seed": "seed",
    "method": "method",
    "variant": "variant",
    "preset": "preset",
    "model": "model",
    "device": "device",
    "confidence": "confidence",
    "iou_threshold": "iou_threshold",
    "base_pass_iou": "base_pass_iou",
    "fusion_iou": "global_nms_threshold",
    "gnms_mode": "gnms_mode",
    "mode": "mode",
    "eval_iou": "eval_iou",
    "size_metrics": "size_metrics",
    "bootstrap": "bootstrap",
    "bootstrap_seed": "bootstrap_seed",
    "confidence_level": "confidence_level",
    "warmup": "warmup",
}

REQUIRED_FIELDS = (
    "schema_version",
    "name",
    "description",
    "dataset",
    "split",
    "official_split",
    "sample_size",
    "seed",
    "min_images",
    "variant",
    "preset",
    "model",
    "device",
    "confidence",
    "iou_threshold",
    "base_pass_iou",
    "global_nms_threshold",
    "gnms_mode",
    "mode",
    "eval_iou",
    "size_metrics",
    "bootstrap",
    "bootstrap_seed",
    "confidence_level",
    "warmup",
)


class ProtocolError(ValueError):
    """Raised when a protocol is missing, malformed, or contradicted."""


def resolve_protocol_path(value: str | Path) -> Path:
    """Resolve a protocol name or path.

    Search order: the literal path, the current working directory, then the
    packaged ``benchmarks/protocols`` directory.  A ``.json`` suffix is added
    when the caller omits it.
    """
    raw = Path(value)
    candidates: List[Path] = []
    if raw.is_absolute() or raw.exists():
        candidates.append(raw)
    else:
        candidates.append(Path.cwd() / raw)
        candidates.append(PROTOCOL_DIR / raw)
    for candidate in list(candidates):
        if candidate.suffix.lower() != ".json":
            candidates.append(candidate.with_suffix(".json"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise ProtocolError(
        f"protocol not found: {value!r} (searched {candidates[0].parent} "
        f"and {PROTOCOL_DIR})"
    )


def load_protocol(value: str | Path) -> Dict[str, Any]:
    """Load and validate a protocol document."""
    path = resolve_protocol_path(value)
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            protocol = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"{path}: invalid JSON ({exc})") from exc
    if not isinstance(protocol, dict):
        raise ProtocolError(f"{path}: protocol must be a JSON object")
    validate_protocol(protocol, source=str(path))
    return protocol


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require(condition: bool, message: str, source: str | None = None) -> None:
    if not condition:
        prefix = f"{source}: " if source else ""
        raise ProtocolError(prefix + message)


def validate_protocol(
    protocol: Mapping[str, Any], *, source: str | None = None
) -> None:
    """Validate a protocol document and its value ranges."""
    _require(isinstance(protocol, Mapping), "protocol must be an object", source)
    for field in REQUIRED_FIELDS:
        _require(field in protocol, f"missing required field {field!r}", source)

    _require(
        protocol["schema_version"] == PROTOCOL_SCHEMA_VERSION,
        f"schema_version must be {PROTOCOL_SCHEMA_VERSION!r}",
        source,
    )
    for field in ("name", "description", "dataset", "split"):
        _require(
            isinstance(protocol[field], str) and bool(protocol[field].strip()),
            f"{field} must be a non-empty string",
            source,
        )
    _require(
        isinstance(protocol["official_split"], bool),
        "official_split must be a boolean",
        source,
    )
    for field in ("sample_size", "seed", "min_images", "bootstrap", "bootstrap_seed", "warmup"):
        _require(
            isinstance(protocol[field], int) and not isinstance(protocol[field], bool),
            f"{field} must be an integer",
            source,
        )
    _require(protocol["sample_size"] >= 1, "sample_size must be >= 1", source)
    _require(protocol["min_images"] >= 1, "min_images must be >= 1", source)
    _require(
        protocol["min_images"] <= protocol["sample_size"],
        "min_images cannot exceed sample_size",
        source,
    )
    _require(protocol["bootstrap"] >= 0, "bootstrap must be >= 0", source)
    _require(protocol["warmup"] >= 0, "warmup must be >= 0", source)

    method = protocol.get("method", "yolf")
    _require(
        isinstance(method, str) and bool(method.strip()),
        "method must be a non-empty string",
        source,
    )
    if method in ("yolf", "server"):
        _require(
            protocol["variant"] in {"base", "a", "s"},
            "variant must be one of base, a, s for YOLF runs",
            source,
        )
    else:
        _require(
            protocol["variant"] is None
            or protocol["variant"] in {"base", "a", "s"},
            "variant must be null, base, a, or s for plugin methods",
            source,
        )
    for field in ("preset", "model", "device"):
        _require(
            protocol[field] is None or isinstance(protocol[field], str),
            f"{field} must be a string or null",
            source,
        )

    for field in (
        "confidence",
        "iou_threshold",
        "base_pass_iou",
        "global_nms_threshold",
        "eval_iou",
    ):
        _require(
            _is_number(protocol[field]),
            f"{field} must be a number",
            source,
        )
    _require(
        0.0 <= float(protocol["confidence"]) <= 1.0,
        "confidence must be between 0 and 1",
        source,
    )
    for field in (
        "iou_threshold",
        "base_pass_iou",
        "global_nms_threshold",
        "eval_iou",
    ):
        _require(
            0.0 < float(protocol[field]) <= 1.0,
            f"{field} must be in (0, 1]",
            source,
        )
    _require(
        protocol["mode"] in {"map", "ap"},
        "mode must be map or ap",
        source,
    )
    _require(
        isinstance(protocol["size_metrics"], bool),
        "size_metrics must be a boolean",
        source,
    )
    _require(
        _is_number(protocol["confidence_level"])
        and 0.0 < float(protocol["confidence_level"]) < 1.0,
        "confidence_level must be between 0 and 1",
        source,
    )
    _require(
        protocol["gnms_mode"] is None or isinstance(protocol["gnms_mode"], str),
        "gnms_mode must be a string or null",
        source,
    )

    params = protocol.get("params", {})
    _require(isinstance(params, dict), "params must be an object", source)
    compute = protocol.get("compute", {})
    _require(isinstance(compute, dict), "compute must be an object", source)
    for field in ("max_patches_per_image", "max_pixel_amplification"):
        value = compute.get(field)
        _require(
            value is None or (_is_number(value) and float(value) > 0),
            f"compute.{field} must be a positive number or null",
            source,
        )
    caveats = protocol.get("caveats", [])
    _require(
        isinstance(caveats, list) and all(isinstance(item, str) for item in caveats),
        "caveats must be a list of strings",
        source,
    )


def protocol_defaults(protocol: Mapping[str, Any]) -> Dict[str, Any]:
    """Map protocol fields onto ``argparse`` destination names."""
    defaults: Dict[str, Any] = {}
    for destination, field in DEFAULT_FIELDS.items():
        value = protocol.get(field)
        if value is not None:
            defaults[destination] = value
    defaults.setdefault("method", protocol.get("method", "yolf"))
    return defaults


def protocol_params(protocol: Mapping[str, Any]) -> Dict[str, Any]:
    """Return extra detector parameters declared by the protocol."""
    return dict(protocol.get("params") or {})


def protocol_metadata(
    protocol: Mapping[str, Any], path: str | Path | None = None
) -> Dict[str, Any]:
    """Return the provenance/ledger view of a protocol."""
    metadata: Dict[str, Any] = {
        "name": protocol.get("name"),
        "schema_version": protocol.get("schema_version"),
        "sha256": sha256_json(dict(protocol)),
        "method": protocol.get("method", "yolf"),
        "official_split": bool(protocol.get("official_split")),
        "sample_size": protocol.get("sample_size"),
        "seed": protocol.get("seed"),
        "min_images": protocol.get("min_images"),
        "compute": protocol.get("compute") or {},
        "caveats": list(protocol.get("caveats") or []),
        "params": protocol_params(protocol),
    }
    if path is not None:
        metadata["path"] = str(Path(path).resolve())
    return metadata
