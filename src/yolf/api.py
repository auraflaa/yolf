# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for the full license text.

"""YOLF high-level Python API.

The public classes (:class:`YOLF`, :class:`YOLFA`, :class:`YOLFS`) and helpers
(:func:`detect`, :func:`predict`) make YOLF usable directly from Python on file
paths, NumPy arrays, PIL images, URLs, and base64 payloads.

Public parameter names are canonical and versioned:

* ``iou_threshold`` -- detector NMS IoU (per-patch candidate suppression).
* ``global_nms_threshold`` (alias ``fusion_iou_threshold``) -- fusion IoU.
* ``base_pass_iou`` -- NMS IoU for the global discovery/base pass.
* ``target_tile_size`` (alias ``zoom_size``) -- Layer-2 zoom crop size.
* ``overlap`` (alias ``overlap_ratio``) -- coverage-grid overlap fraction.
* ``gnms_mode`` (alias ``centrality_mode``) -- GNMS kernel formula.

The ``co_v1`` spelling is accepted as an alias for ``corridor``. When both an
alias and its canonical name are supplied, the canonical name wins. Named presets such as
``fast`` provide defaults only; explicit values always override them.
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch

from yolf.common.backends import resolve_backend_plan
from yolf.common.centrality import (
    CENTRALITY_MODES as VALID_GNMS_MODES,
)
from yolf.common.centrality import (
    canonical_centrality_mode,
)
from yolf.common.device import select_device
from yolf.common.image_loader import load_image
from yolf.common.logger import get_logger
from yolf.common.models import BaseDetectionModel, create_model_adapter
from yolf.common.weights import (
    download_model_weights,
    get_weights_dir,
    resolve_model_weights,
)
from yolf.errors import (
    ConfigurationError,
    HardwareDeviceError,
    InferenceError,
    InvalidImageError,
    MissingDependencyError,
    ModelLoadError,
    ModelNotFoundError,
    YOLFError,
)
from yolf.params import PARAM_TYPES, canonical_target_select, normalize_params
from yolf.presets import resolve_preset

logger = get_logger("yolf.api")

#: Version of the public detection dictionary schema.
SCHEMA_VERSION = "1.0"


class _RequiredModel:
    """Sentinel that makes a missing model produce an actionable error."""

    def __repr__(self) -> str:
        return "<required>"


_REQUIRED_MODEL = _RequiredModel()


# Default configurations use canonical public names.  The pipelines receive a
# synchronized payload that also contains their internal names (for example
# ``threshold`` for detector NMS and ``zoom_size`` for older backends).
DEFAULT_BASE_CONFIG: Dict[str, Any] = {
    "variant": "base",
    "grid_size": 640,
    "target_tile_size": 320,
    "enable_zoom": True,
    "grid": True,
    "overlap": 0.2,
    "confidence": 0.25,
    "iou_threshold": 0.4,
    "base_pass_iou": 0.25,
    "base_pass_conf": 0.05,
    "global_nms_threshold": 0.4,
    "ocl": "image",
    "target_select": "uncertain",
    "max_targets": 6,
    "target_min_count": 2,
    "uncertain_max_score": 0.5,
    "uncertain_max_size": 64,
    "zoom_skip_large": 0.0,
    "zoom_skip_score": 0.25,
    "zoom_filter": True,
    "zoom_max_box": 160.0,
    "edge_px": 2,
    "alpha_c": 1.0,
    "gnms_mode": "centrality",
    "grid_placement": "edge_clipped",
    "sigma_scale": 0.25,
    "tau_scale": 0.3333,
    "tau_sg": 0.85,
    "beta": 0.5,
    "s_min": 0.05,
    "lambda_pe": 1.0,
    "fusion": "centrality_nms",
    "fusion_centrality_weight": 0.5,
    "sort_by_centrality": False,
    "grid_edge_drop": True,
    "base_trust_px": 160,
    "base_centrality_scale": 0.5,
    "fragment_contain": 0.8,
    "frs": True,
    "frs_dynamic": True,
}

DEFAULT_A_CONFIG: Dict[str, Any] = {
    "variant": "a",
    "grid_size": 640,
    "target_tile_size": 320,
    "enable_zoom": True,
    "grid": True,
    "overlap": 0.0,
    "confidence": 0.25,
    "iou_threshold": 0.4,
    "base_pass_iou": 0.25,
    "base_pass_conf": 0.05,
    "global_nms_threshold": 0.4,
    "ocl": "image",
    "target_select": "uncertain",
    "max_targets": 6,
    "target_min_count": 2,
    "uncertain_max_score": 0.5,
    "uncertain_max_size": 64,
    "zoom_skip_large": 0.0,
    "zoom_skip_score": 0.25,
    "zoom_filter": True,
    "zoom_max_box": 160.0,
    "edge_px": 2,
    "refinement_first": True,
    "residual_coverage": True,
    "alpha_c": 1.0,
    "gnms_mode": "centrality",
    "grid_placement": "edge_clipped",
    "grid_edge_drop": False,
    "sigma_scale": 0.25,
    "tau_scale": 0.3333,
    "tau_sg": 0.85,
    "beta": 0.5,
    "s_min": 0.05,
    "lambda_pe": 1.0,
    "fusion": "centrality_nms",
    "fusion_centrality_weight": 0.5,
    "sort_by_centrality": False,
    "base_trust_px": 160,
    "base_centrality_scale": 0.5,
    "frs": True,
    "frs_dynamic": True,
}

DEFAULT_S_CONFIG: Dict[str, Any] = {
    "variant": "s",
    "skip_base_pass": True,
    "static_grid": True,
    "tile_size": 640,
    "grid_size": 640,
    "target_tile_size": 320,
    "overlap": 0.0,
    "ocl": "tile",
    "routing": True,
    "route_conf": 0.05,
    "enable_zoom": True,
    "dynamic": True,
    "dynamic_select": "uncertain",
    "class_aware": True,
    "confidence": 0.25,
    "iou_threshold": 0.4,
    "base_pass_iou": 0.25,
    "base_pass_conf": 0.05,
    "global_nms_threshold": 0.4,
    "zoom_filter": True,
    "zoom_max_box": 160.0,
    "edge_px": 2,
    "alpha_c": 1.0,
    "gnms_mode": "centrality",
    "grid_placement": "edge_clipped",
    "grid_edge_drop": False,
    "sigma_scale": 0.25,
    "tau_scale": 0.3333,
    "tau_sg": 0.85,
    "beta": 0.5,
    "s_min": 0.05,
    "lambda_pe": 1.0,
    "fusion_centrality_weight": 0.5,
    "diagnostics": False,
    "frs": True,
    "frs_dynamic": True,
}

_VARIANT_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "base": DEFAULT_BASE_CONFIG,
    "a": DEFAULT_A_CONFIG,
    "s": DEFAULT_S_CONFIG,
}

_BOOL_KEYS = (
    "enable_zoom",
    "grid",
    "grid_edge_drop",
    "zoom_filter",
    "frs",
    "frs_dynamic",
    "routing",
    "dynamic",
    "class_aware",
    "sort_by_centrality",
    "diagnostics",
    "skip_base_pass",
    "static_grid",
    "refinement_first",
    "residual_coverage",
)

_INT_KEYS = (
    "grid_size",
    "target_tile_size",
    "max_targets",
    "max_det",
    "target_min_count",
    "uncertain_max_size",
    "edge_px",
)

_FLOAT_KEYS = (
    "confidence",
    "iou_threshold",
    "global_nms_threshold",
    "base_pass_iou",
    "base_pass_conf",
    "overlap",
    "alpha_c",
    "alpha",
    "radius",
    "fusion_centrality_weight",
    "sigma_scale",
    "tau_scale",
    "tau_sg",
    "beta",
    "s_min",
    "lambda_pe",
    "zoom_skip_large",
    "zoom_skip_score",
    "route_conf",
    "zoom_max_box",
    "base_trust_px",
    "base_centrality_scale",
    "fragment_contain",
)


def canonical_gnms_mode(value: Any) -> str:
    """Return the canonical centrality-kernel spelling.

    The canonical values are ``centrality``, ``projection``, ``corridor``,
    ``gaussian``, ``inner_edge_cdf``, and ``super_gaussian``. Legacy ``co_v1`` is accepted as an alias for
    ``corridor``.
    """
    return canonical_centrality_mode(str(value))


def _as_bool(value: Any, key: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return bool(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigurationError(
                f"Parameter {key!r} expects a boolean, got {value!r}.",
                code="INVALID_BOOLEAN",
                details={key: value},
                remediation="Use one of: true/false, 1/0, yes/no, on/off.",
            )
        return bool(value)
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on", "enable", "enabled"):
        return True
    if text in ("0", "false", "no", "off", "disable", "disabled", "none", "null"):
        return False
    raise ConfigurationError(
        f"Parameter {key!r} expects a boolean, got {value!r}.",
        code="INVALID_BOOLEAN",
        details={key: value},
        remediation="Use one of: true/false, 1/0, yes/no, on/off.",
    )


def _coerce_int(
    value: Any,
    key: str,
    *,
    allow_special: Optional[str] = None,
    remediation: Optional[str] = None,
) -> Union[int, str]:
    """Coerce an integer parameter, rejecting booleans, non-finite values, and fractions."""
    if allow_special is not None and isinstance(value, str) and value.strip().lower() == allow_special:
        return allow_special
    expected = f"an integer or '{allow_special}'" if allow_special else "an integer"
    rem = remediation or f"Pass an integer value for {key!r} (for example 640)."
    if isinstance(value, bool):
        raise ConfigurationError(
            f"Parameter {key!r} expects {expected}, got {value!r}.",
            code="INVALID_INTEGER_PARAMETER",
            details={key: value},
            remediation=rem,
        )
    if isinstance(value, int):
        return value
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConfigurationError(
            f"Parameter {key!r} expects {expected}, got {value!r}.",
            code="INVALID_INTEGER_PARAMETER",
            details={key: value},
            remediation=rem,
        ) from exc
    if not math.isfinite(numeric) or not numeric.is_integer():
        raise ConfigurationError(
            f"Parameter {key!r} expects {expected}, got {value!r}.",
            code="INVALID_INTEGER_PARAMETER",
            details={key: value},
            remediation=rem,
        )
    return int(numeric)


def _coerce_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Coerce known values to their canonical Python types in-place."""
    for key in _FLOAT_KEYS:
        value = config.get(key)
        if value is None:
            continue
        if isinstance(value, str) and value.strip().lower() in ("auto", "none", "null", ""):
            config[key] = None
            continue
        if isinstance(value, bool):
            raise ConfigurationError(
                f"Parameter {key!r} expects a number, got {value!r}.",
                code="INVALID_NUMERIC_PARAMETER",
                details={key: value},
                remediation=f"Pass a numeric value for {key!r} (for example 0.25).",
            )
        try:
            parsed = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ConfigurationError(
                f"Parameter {key!r} expects a number, got {value!r}.",
                code="INVALID_NUMERIC_PARAMETER",
                details={key: value},
                remediation=f"Pass a numeric value for {key!r} (for example 0.25).",
            ) from exc
        if not math.isfinite(parsed):
            raise ConfigurationError(
                f"Parameter {key!r} must be a finite number, got {value!r}.",
                code="INVALID_NUMERIC_PARAMETER",
                details={key: value},
                remediation=f"Pass a finite numeric value for {key!r} (for example 0.25).",
            )
        config[key] = parsed
    for key in _INT_KEYS:
        value = config.get(key)
        if value is not None:
            config[key] = _coerce_int(value, key)
    tile_size = config.get("tile_size")
    if tile_size is not None:
        config["tile_size"] = _coerce_int(
            tile_size,
            "tile_size",
            allow_special="cell",
            remediation="Pass a pixel size such as 640, or 'cell' for grid-cell tiles.",
        )

    max_patch = config.get("max_patch")
    if max_patch is not None:
        config["max_patch"] = _coerce_int(
            max_patch,
            "max_patch",
            allow_special="grid",
            remediation="Pass a total patch budget, or 'grid' for coverage-grid only.",
        )

    for key in _BOOL_KEYS:
        if key in config and config[key] is not None:
            config[key] = _as_bool(config[key], key)
    if "gnms_mode" in config and config["gnms_mode"] is not None:
        config["gnms_mode"] = canonical_gnms_mode(config["gnms_mode"])
    if "grid_placement" in config and config["grid_placement"] is not None:
        from yolf.common.spatial import resolve_grid_placement

        placement, _ = resolve_grid_placement({"grid_placement": config["grid_placement"]})
        config["grid_placement"] = placement
    for key, code in (
        ("target_select", "INVALID_TARGET_SELECT"),
        ("dynamic_select", "INVALID_DYNAMIC_SELECT"),
    ):
        if key in config and config[key] is not None:
            try:
                config[key] = canonical_target_select(config[key])
            except ValueError as exc:
                raise ConfigurationError(
                    str(exc),
                    code=code,
                    details={key: config[key]},
                    remediation="Choose 'uncertain' (uncertainty-guided) or 'effective_radius' (confidence-sorted placed-tile exclusion), or legacy 'score'.",
                ) from exc
    return config


_ALLOWED_API_KEYS = frozenset(PARAM_TYPES.keys()) | frozenset({"collect_raw_candidates"})


def _normalize_api_params(
    params: Optional[Dict[str, Any]], *, strict: bool = False
) -> Dict[str, Any]:
    """Canonicalize public aliases and collapse ``threshold`` to ``iou_threshold``."""
    normalized = normalize_params(params or {})
    # ``threshold`` is the pipeline's historical name for detector NMS.  At
    # the public API boundary the canonical name is ``iou_threshold``.
    if "threshold" in normalized and "iou_threshold" not in normalized:
        normalized["iou_threshold"] = normalized.pop("threshold")
    else:
        normalized.pop("threshold", None)
    if strict and normalized:
        unknown = sorted(k for k in normalized if k not in _ALLOWED_API_KEYS)
        if unknown:
            raise ConfigurationError(
                f"Unknown parameter(s): {', '.join(unknown)}.",
                code="UNKNOWN_PARAMETER",
                details={"unknown_parameters": unknown},
                remediation=(
                    "Check parameter spelling with `yolf.validate_config` or in the docs: "
                    "https://auraflaa.github.io/yolf/hyperparameters/"
                ),
            )
    return normalized


def _preset_config(name: str) -> Dict[str, Any]:
    """Return a preset mapped onto canonical public names."""
    preset = dict(resolve_preset(name))
    if "threshold" in preset:
        preset.setdefault("iou_threshold", preset.pop("threshold"))
    return _normalize_api_params(preset)


def _validate_config(config: Dict[str, Any]) -> None:
    """Validate ranges and cross-parameter constraints."""
    confidence = config.get("confidence", 0.25)
    if not (0.0 < confidence <= 1.0):
        raise ConfigurationError(
            f"confidence must be in the range (0.0, 1.0], got {confidence}.",
            code="INVALID_CONFIDENCE",
            details={"confidence": confidence},
            remediation="Set confidence to a value between 0.0 and 1.0 (e.g. 0.25).",
        )
    base_pass_conf = config.get("base_pass_conf")
    if base_pass_conf is not None and not (0.0 < base_pass_conf <= 1.0):
        raise ConfigurationError(
            f"base_pass_conf must be in the range (0.0, 1.0], got {base_pass_conf}.",
            code="INVALID_BASE_PASS_CONF",
            details={"base_pass_conf": base_pass_conf},
            remediation=(
                "Set base_pass_conf between 0.0 and 1.0, or omit it to use the "
                "0.05 discovery default."
            ),
        )
    for key in ("iou_threshold", "global_nms_threshold", "base_pass_iou"):
        value = config.get(key)
        if value is None:
            continue
        if not (0.0 <= value <= 1.0):
            raise ConfigurationError(
                f"{key} must be in the range [0.0, 1.0], got {value}.",
                code="INVALID_IOU",
                details={key: value},
                remediation=f"Set {key} to a value between 0.0 and 1.0 (e.g. 0.4).",
            )
    overlap = config.get("overlap")
    if overlap is not None and not (0.0 <= overlap < 1.0):
        raise ConfigurationError(
            f"overlap must be in the range [0.0, 1.0), got {overlap}.",
            code="INVALID_OVERLAP",
            details={"overlap": overlap},
            remediation="Set overlap to a value between 0.0 and 0.9.",
        )
    for key in ("grid_size", "target_tile_size", "tile_size"):
        value = config.get(key)
        if isinstance(value, str) and value.strip().lower() == "cell":
            continue
        if value is not None and value <= 0:
            raise ConfigurationError(
                f"{key} must be a positive integer, got {value}.",
                code="INVALID_GRID_SIZE",
                details={key: value},
                remediation=f"Set {key} to a positive integer (e.g. 640).",
            )
    max_targets = config.get("max_targets")
    if max_targets is not None and max_targets < 0:
        raise ConfigurationError(
            f"max_targets must be non-negative, got {max_targets}.",
            code="INVALID_MAX_TARGETS",
            details={"max_targets": max_targets},
            remediation="Set max_targets to 0 (disable zoom) or a positive integer.",
        )
    max_det = config.get("max_det")
    if max_det is not None and not (1 <= max_det <= 10000):
        raise ConfigurationError(
            f"max_det must be between 1 and 10000, got {max_det}.",
            code="INVALID_MAX_DET",
            details={"max_det": max_det},
            remediation="Set max_det to a positive detector cap (e.g. 300 or 500).",
        )
    radius = config.get("radius")
    if radius is not None and not (0.0 <= radius <= 1.0):
        raise ConfigurationError(
            f"radius must be in the range [0.0, 1.0], got {radius}.",
            code="INVALID_RADIUS",
            details={"radius": radius},
            remediation="Set radius to a fraction in [0.0, 1.0] (e.g. 0.5 or 0.85), or None for adaptive Effective Radius.",
        )
    alpha_c = config.get("alpha_c")
    if alpha_c is not None and alpha_c < 0.0:
        raise ConfigurationError(
            f"alpha_c must be non-negative, got {alpha_c}.",
            code="INVALID_ALPHA_C",
            details={"alpha_c": alpha_c},
            remediation="Set alpha_c to a non-negative number (e.g. 1.0).",
        )


def validate_config(
    params: Optional[Dict[str, Any]] = None,
    *,
    variant: str = "base",
    preset: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate public hyperparameters without loading a model or image.

    This is the cheap pre-flight used by the CLI and by integrations that want
    actionable errors before allocating a checkpoint.  It applies the same
    defaults, preset overlays, alias precedence, coercion, and range checks as
    :class:`YOLF`.

    Args:
        params: Canonical names or historical aliases; ``None`` values ignored.
        variant: ``'base'``, ``'a'``, or ``'s'``.
        preset: Optional named preset (e.g. ``fast`` or ``campaign_v3``).

    Returns:
        The fully resolved canonical configuration dictionary.

    Raises:
        ConfigurationError: If the variant, preset, or any parameter is invalid.
    """
    variant_key = str(variant).strip().lower()
    if variant_key not in _VARIANT_DEFAULTS:
        raise ConfigurationError(
            f"Unknown YOLF variant {variant!r}. Expected one of: 'base', 'a', 's'.",
            code="INVALID_VARIANT",
            details={"variant": variant},
            remediation="Choose 'base' (balanced), 'a' (aggressive), or 's' (small-object aerial).",
        )
    overrides = _normalize_api_params(dict(params or {}), strict=True)
    params_preset = overrides.pop("preset", None)
    overrides.pop("variant", None)
    if variant_key == "s" and overrides.get("target_select") is not None and "dynamic_select" not in overrides:
        overrides["dynamic_select"] = overrides["target_select"]
    config: Dict[str, Any] = dict(_VARIANT_DEFAULTS[variant_key])
    effective_preset = preset or params_preset
    if effective_preset:
        config.update(_preset_config(str(effective_preset)))
    config.update({k: v for k, v in overrides.items() if v is not None})
    _coerce_config(config)
    _validate_config(config)
    return config


class DetectionResult:
    """Detections, timings, tile-allocation telemetry, and numeric analytics.

    Attributes:
        boxes: NumPy array of shape ``(N, 4)`` in ``[x1, y1, x2, y2]`` pixel
            coordinates.
        scores: NumPy array of shape ``(N,)`` with confidence scores.
        labels: List of ``N`` string class labels.
        class_ids: NumPy array of shape ``(N,)`` with integer class IDs.
        orig_shape: ``(height, width)`` of the input image.
        timings: Stage execution latencies in milliseconds.
        stats: Tile-allocation and suppression counts.
        metadata: Variant, device, model, preset, and per-run configuration.

    The object also exposes pure-numeric analytics such as ``count``,
    ``small_objects``, ``density_per_mp``, ``latency_ms``, and ``fps``.
    """

    def __init__(
        self,
        boxes: Union[np.ndarray, List[List[float]]],
        scores: Union[np.ndarray, List[float]],
        labels: List[str],
        class_ids: Optional[Union[np.ndarray, List[int]]] = None,
        orig_shape: Optional[Tuple[int, int]] = None,
        timings: Optional[Dict[str, float]] = None,
        stats: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        source_image: Optional[np.ndarray] = None,
    ):
        self.boxes = (
            np.asarray(boxes, dtype=np.float32)
            if len(boxes) > 0
            else np.zeros((0, 4), dtype=np.float32)
        )
        if self.boxes.ndim != 2 or self.boxes.shape[1] != 4:
            raise InferenceError(
                f"Detections must have shape (N, 4); received {self.boxes.shape}.",
                code="INVALID_DETECTION_SCHEMA",
                details={"shape": list(self.boxes.shape)},
            )
        self.scores = (
            np.asarray(scores, dtype=np.float32)
            if len(scores) > 0
            else np.zeros((0,), dtype=np.float32)
        )
        self.labels = list(labels)
        if class_ids is not None and len(class_ids) > 0:
            self.class_ids = np.asarray(class_ids, dtype=np.int32)
        else:
            self.class_ids = np.zeros(len(self.labels), dtype=np.int32)
        self.orig_shape = orig_shape
        self.timings = timings or {}
        self.stats = stats or {}
        self.metadata = metadata or {}
        self._source_image = source_image

        # --- Post-run numeric analysis -------------------------------------
        self.count: int = len(self.boxes)
        self.num_detections: int = self.count

        counts: Dict[str, int] = {}
        for label in self.labels:
            counts[label] = counts.get(label, 0) + 1
        self.class_counts: Dict[str, int] = counts

        if self.count > 0 and len(self.scores) == self.count:
            self.mean_confidence: float = round(float(np.mean(self.scores)), 4)
            self.std_confidence: float = round(float(np.std(self.scores)), 4)
            self.min_confidence: float = round(float(np.min(self.scores)), 4)
            self.max_confidence: float = round(float(np.max(self.scores)), 4)
        else:
            self.mean_confidence = 0.0
            self.std_confidence = 0.0
            self.min_confidence = 0.0
            self.max_confidence = 0.0

        if self.count > 0:
            widths = np.maximum(0.0, self.boxes[:, 2] - self.boxes[:, 0])
            heights = np.maximum(0.0, self.boxes[:, 3] - self.boxes[:, 1])
            self.box_areas: np.ndarray = (widths * heights).astype(np.float32)
            self.mean_box_area: float = round(float(np.mean(self.box_areas)), 2)
            self.median_box_area: float = round(float(np.median(self.box_areas)), 2)
            self.min_box_area: float = round(float(np.min(self.box_areas)), 2)
            self.max_box_area: float = round(float(np.max(self.box_areas)), 2)

            # COCO scale brackets (<32^2 px, 32^2..96^2 px, >96^2 px).
            self.small_objects: int = int(np.sum(self.box_areas < 1024.0))
            self.medium_objects: int = int(
                np.sum((self.box_areas >= 1024.0) & (self.box_areas <= 9216.0))
            )
            self.large_objects: int = int(np.sum(self.box_areas > 9216.0))
            self.small_object_ratio: float = round(
                float(self.small_objects / max(self.count, 1)), 4
            )
        else:
            self.box_areas = np.zeros((0,), dtype=np.float32)
            self.mean_box_area = 0.0
            self.median_box_area = 0.0
            self.min_box_area = 0.0
            self.max_box_area = 0.0
            self.small_objects = 0
            self.medium_objects = 0
            self.large_objects = 0
            self.small_object_ratio = 0.0

        if self.orig_shape and len(self.orig_shape) >= 2:
            h, w = self.orig_shape[0], self.orig_shape[1]
            img_pixels = float(h * w)
            self.image_pixels: int = int(img_pixels)
            self.density_per_mp: float = (
                round(float(self.count / (img_pixels / 1e6)), 2)
                if img_pixels > 0
                else 0.0
            )
            # Sum of kept detection box areas divided by total image pixels.
            # Overlapping boxes are summed without pixel-union deduplication
            # (preserved for backwards-compatible research telemetry).
            total_box_area = float(np.sum(self.box_areas)) if self.count > 0 else 0.0
            self.coverage_ratio: float = (
                round(float(total_box_area / img_pixels), 4)
                if img_pixels > 0
                else 0.0
            )
        else:
            self.image_pixels = 0
            self.density_per_mp = 0.0
            self.coverage_ratio = 0.0

        self.latency_ms: float = round(
            float(
                self.timings.get(
                    "total_latency_ms", self.timings.get("total_time_ms", 0.0)
                )
            ),
            2,
        )
        self.fps: float = (
            round(1000.0 / max(self.latency_ms, 1e-3), 2)
            if self.latency_ms > 0
            else 0.0
        )

        self.tiles_evaluated: int = int(
            self.stats.get("num_tiles", self.stats.get("tiles_evaluated", 0))
        )
        self.zoom_crops: int = int(
            self.stats.get("num_zoom_windows", self.stats.get("zoom_crops", 0))
        )
        default_patches = (
            self.tiles_evaluated
            + self.zoom_crops
            + (1 if self.metadata.get("variant") != "s" else 0)
        )
        self.total_patches: int = int(
            self.stats.get("total_patches", default_patches)
        )
        self.pixels_processed: int = int(
            self.stats.get(
                "total_pixels_processed", self.total_patches * 640 * 640
            )
        )
        self.pixel_amplification: float = (
            round(float(self.pixels_processed / max(self.image_pixels, 1)), 2)
            if self.image_pixels > 0
            else 0.0
        )

        self.analytics: Dict[str, Any] = {
            "count": self.count,
            "class_counts": self.class_counts,
            "mean_confidence": self.mean_confidence,
            "std_confidence": self.std_confidence,
            "min_confidence": self.min_confidence,
            "max_confidence": self.max_confidence,
            "mean_box_area": self.mean_box_area,
            "median_box_area": self.median_box_area,
            "min_box_area": self.min_box_area,
            "max_box_area": self.max_box_area,
            "small_objects": self.small_objects,
            "medium_objects": self.medium_objects,
            "large_objects": self.large_objects,
            "small_object_ratio": self.small_object_ratio,
            "density_per_mp": self.density_per_mp,
            "coverage_ratio": self.coverage_ratio,
            "latency_ms": self.latency_ms,
            "fps": self.fps,
            "tiles_evaluated": self.tiles_evaluated,
            "zoom_crops": self.zoom_crops,
            "total_patches": self.total_patches,
            "pixels_processed": self.pixels_processed,
            "pixel_amplification": self.pixel_amplification,
        }
        self.validate()

    @property
    def variant(self) -> Optional[str]:
        """Pipeline variant that produced this result."""
        return self.metadata.get("variant")

    @property
    def model(self) -> Optional[str]:
        """Model identifier recorded for this run."""
        return self.metadata.get("model")

    @property
    def device(self) -> Optional[str]:
        """Execution device recorded for this run."""
        return self.metadata.get("device")

    @property
    def backend(self) -> Optional[str]:
        """Inference backend recorded for this run."""
        return self.metadata.get("backend")

    @property
    def provider(self) -> Optional[str]:
        """ONNX Runtime provider recorded for this run, when applicable."""
        return self.metadata.get("provider")

    @property
    def image_id(self) -> Optional[str]:
        """Image identifier recorded for this run."""
        return self.metadata.get("image_id")

    @property
    def schema_version(self) -> Optional[str]:
        """Detection dictionary schema version."""
        return self.metadata.get("schema_version")

    @property
    def diagnostics(self) -> Any:
        """Per-run candidate/fusion diagnostics, when enabled."""
        return self.metadata.get("diagnostics")

    @property
    def class_names(self) -> List[str]:
        """Class-name list recorded for this run."""
        return list(self.metadata.get("class_names") or [])

    @property
    def config(self) -> Dict[str, Any]:
        """Resolved configuration used for this run."""
        return dict(self.metadata.get("config") or {})

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        b = self.boxes[idx]
        box = b.tolist()
        width = float(box[2] - box[0])
        height = float(box[3] - box[1])
        return {
            "box": box,
            "bbox": [float(box[0]), float(box[1]), width, height],
            "score": round(float(self.scores[idx]), 4),
            "label": self.labels[idx],
            "class_id": int(self.class_ids[idx]),
            "area": (
                round(float(self.box_areas[idx]), 2)
                if idx < len(self.box_areas)
                else 0.0
            ),
        }

    def __repr__(self) -> str:
        var = self.metadata.get("variant", "YOLF")
        return (
            f"<DetectionResult ({var}): {self.count} detections, "
            f"small: {self.small_objects} ({self.small_object_ratio * 100:.1f}%), "
            f"latency: {self.latency_ms:.1f}ms, fps: {self.fps:.1f}>"
        )

    def validate(self) -> DetectionResult:
        """Validate array shapes and finite coordinates.

        Returns ``self`` so the method can be used inline.  Raises
        :class:`~yolf.errors.InferenceError` when the detection schema is
        inconsistent.
        """
        if self.boxes.shape != (self.count, 4):
            raise InferenceError(
                f"box array shape {self.boxes.shape} does not match count {self.count}.",
                code="INVALID_DETECTION_SCHEMA",
                details={"boxes_shape": list(self.boxes.shape), "count": self.count},
            )
        if len(self.scores) != self.count:
            raise InferenceError(
                f"score array length {len(self.scores)} does not match count {self.count}.",
                code="INVALID_DETECTION_SCHEMA",
                details={"scores": len(self.scores), "count": self.count},
            )
        if len(self.labels) != self.count or len(self.class_ids) != self.count:
            raise InferenceError(
                "label/class_id lengths do not match the number of boxes.",
                code="INVALID_DETECTION_SCHEMA",
                details={
                    "labels": len(self.labels),
                    "class_ids": len(self.class_ids),
                    "count": self.count,
                },
            )
        if self.count and not np.isfinite(self.boxes).all():
            raise InferenceError(
                "Detection boxes contain NaN or infinite coordinates.",
                code="NON_FINITE_DETECTIONS",
            )
        if self.count and not np.isfinite(self.scores).all():
            raise InferenceError(
                "Detection scores contain NaN or infinite values.",
                code="NON_FINITE_DETECTIONS",
            )
        return self

    def to_dict(self) -> List[Dict[str, Any]]:
        """Return detections as a list of schema-stable dictionaries.

        Each record contains both ``box`` (``[x1, y1, x2, y2]``, historical) and
        ``bbox`` (``[x, y, width, height]``, COCO-compatible).
        """
        results: List[Dict[str, Any]] = []
        boxes = self.boxes
        scores = self.scores
        labels = self.labels
        class_ids = self.class_ids
        box_areas = self.box_areas
        for i in range(self.count):
            b = boxes[i]
            area = (
                round(float(box_areas[i]), 2)
                if i < len(box_areas)
                else 0.0
            )
            results.append(
                {
                    "box": [round(float(coord), 2) for coord in b],
                    "bbox": [
                        round(float(b[0]), 2),
                        round(float(b[1]), 2),
                        round(float(b[2] - b[0]), 2),
                        round(float(b[3] - b[1]), 2),
                    ],
                    "score": round(float(scores[i]), 4),
                    "label": labels[i],
                    "class_id": int(class_ids[i]),
                    "area": area,
                }
            )
        return results

    def to_evaluation(self, image_id: Optional[str] = None) -> Dict[str, Any]:
        """Return predictions in the format expected by :mod:`yolf.evaluation`.

        The evaluation matcher consumes ``{image_id: {"bounding_boxes": [...]}}``
        with ``bbox`` in ``[x1, y1, x2, y2]`` coordinates and this method emits
        exactly that structure.
        """
        key = (
            image_id
            or self.metadata.get("image_id")
            or self.metadata.get("source")
            or "image"
        )
        boxes = []
        for i in range(self.count):
            b = self.boxes[i]
            boxes.append(
                {
                    "label": self.labels[i],
                    "bbox": [float(b[0]), float(b[1]), float(b[2]), float(b[3])],
                    "score": float(self.scores[i]),
                }
            )
        return {str(key): {"bounding_boxes": boxes}}

    def to_pandas(self):
        """Export detections to a pandas DataFrame."""
        try:
            import pandas as pd
        except ImportError as exc:
            raise MissingDependencyError(
                "pandas is required for DetectionResult.to_pandas().",
                details={"error": str(exc)},
                remediation=(
                    "Install pandas with 'pip install pandas', or use "
                    "result.to_dict(), result.to_coco(), or result.to_evaluation() "
                    "to export without pandas."
                ),
            ) from exc
        records = []
        for i in range(self.count):
            b = self.boxes[i]
            records.append(
                {
                    "xmin": float(b[0]),
                    "ymin": float(b[1]),
                    "xmax": float(b[2]),
                    "ymax": float(b[3]),
                    "score": float(self.scores[i]),
                    "label": self.labels[i],
                    "class_id": int(self.class_ids[i]),
                    "area": (
                        float(self.box_areas[i]) if i < len(self.box_areas) else 0.0
                    ),
                }
            )
        return pd.DataFrame(records)

    def to_coco(self) -> List[Dict[str, Any]]:
        """Export detections in COCO-compatible prediction format."""
        coco_preds = []
        for i in range(self.count):
            b = self.boxes[i]
            w = float(b[2] - b[0])
            h = float(b[3] - b[1])
            coco_preds.append(
                {
                    "bbox": [float(b[0]), float(b[1]), w, h],
                    "score": float(self.scores[i]),
                    "category_id": int(self.class_ids[i]),
                    "category_name": self.labels[i],
                    "area": float(w * h),
                }
            )
        return coco_preds

    def summary(self) -> str:
        """Return a formatted summary of detections and numeric telemetry."""
        img_info = (
            f"{self.orig_shape} [{self.image_pixels / 1e6:.2f} MP]"
            if self.orig_shape
            else "Unknown"
        )
        lines = [
            "=" * 60,
            f" YOLF Detection & Telemetry Summary [{self.metadata.get('variant', 'base').upper()}]",
            "=" * 60,
            f"  Image Shape:        {img_info}",
            f"  Detections Kept:    {self.count}",
            f"  Mean Confidence:    {self.mean_confidence:.4f} (std: {self.std_confidence:.4f}, min: {self.min_confidence:.4f}, max: {self.max_confidence:.4f})",
            f"  Scale Breakdown:    Small (<32px): {self.small_objects} ({self.small_object_ratio * 100:.1f}%) | Med: {self.medium_objects} | Large: {self.large_objects}",
            f"  Mean Box Area:      {self.mean_box_area:.1f} px² (median: {self.median_box_area:.1f} px²)",
            f"  Density / MP:       {self.density_per_mp:.2f} objects/MP (coverage: {self.coverage_ratio * 100:.2f}%)",
            f"  Device:             {self.metadata.get('device', 'cpu')}",
            f"  Total Latency:      {self.latency_ms:.2f} ms ({self.fps:.2f} FPS)",
            f"  Tiles Evaluated:    {self.tiles_evaluated}",
            f"  Zoom Crops:         {self.zoom_crops}",
            f"  Total Patches:      {self.total_patches}",
            f"  Pixel Amplification:{self.pixel_amplification:.2f}x",
            "=" * 60,
        ]
        return "\n".join(lines)

    def plot(self, image: Optional[np.ndarray] = None) -> np.ndarray:
        """Draw bounding boxes and labels onto the image (BGR)."""
        img = image if image is not None else self._source_image
        if img is None:
            raise InvalidImageError(
                "No image provided to plot onto.",
                code="NO_IMAGE_FOR_PLOT",
                remediation="Pass the source image explicitly or call predict() before plot().",
            )
        annotated = img.copy()
        for box, score, label in zip(self.boxes, self.scores, self.labels):
            x1, y1, x2, y2 = map(int, box)
            color = (0, 255, 128)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            caption = f"{label} {score:.2f}"
            t_size, _ = cv2.getTextSize(
                caption, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(
                annotated, (x1, y1 - t_size[1] - 4), (x1 + t_size[0], y1), color, -1
            )
            cv2.putText(
                annotated,
                caption,
                (x1, y1 - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )
        return annotated

    def save(
        self, output_path: Union[str, Path], image: Optional[np.ndarray] = None
    ) -> None:
        """Save an annotated detection image to disk."""
        annotated = self.plot(image)
        output_path = str(output_path)
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        if not cv2.imwrite(output_path, annotated):
            raise InferenceError(
                f"Failed to write annotated image to {output_path!r}.",
                code="IMAGE_WRITE_FAILED",
                details={"path": output_path},
                remediation="Check that the output directory exists and is writable.",
            )


class ModelDatasetBridge:
    """Adapt a :class:`BaseDetectionModel` to the pipeline Dataset interface."""

    def __init__(
        self,
        model_adapter: BaseDetectionModel,
        device: str = "cpu",
        class_names: Optional[Union[Dict[int, str], List[str]]] = None,
    ):
        self.model = model_adapter
        self.device = str(device)
        self.torch_device = torch.device("cpu")
        self.dname = "model"
        names_dict = (
            class_names
            if class_names is not None
            else (
                getattr(model_adapter, "names", None)
                or getattr(model_adapter, "class_names", None)
                or getattr(model_adapter, "id2label", None)
            )
        )
        if not names_dict:
            inner_model = getattr(model_adapter, "model", None)
            names_dict = getattr(inner_model, "names", None) or getattr(
                getattr(inner_model, "config", None), "id2label", None
            )
        self._explicit_names = bool(names_dict)
        self._dynamic_names: Dict[int, str] = {}
        if isinstance(names_dict, dict):
            normalized_names: Dict[int, str] = {}
            for key, value in names_dict.items():
                try:
                    normalized_names[int(key)] = str(value)
                except (TypeError, ValueError):
                    continue
            size = max(max(normalized_names, default=-1) + 1, 80)
            self.names = [
                normalized_names.get(i, str(i)) for i in range(size)
            ]
        elif isinstance(names_dict, (list, tuple)):
            self.names = [str(name) for name in names_dict]
        else:
            self.names = [str(i) for i in range(80)]
        self._seen_labels = set(self.names)

    @property
    def include(self) -> List[str]:
        return list(self._seen_labels)

    def label(self, class_id: int) -> str:
        if class_id in self._dynamic_names:
            lbl = self._dynamic_names[class_id]
        elif 0 <= class_id < len(self.names):
            lbl = self.names[class_id]
        else:
            lbl = str(class_id)
        self._seen_labels.add(lbl)
        return lbl

    def predict(
        self,
        image: np.ndarray,
        conf: float = 0.25,
        iou: float = 0.45,
        patch_no: Any = None,
        max_det: Optional[int] = None,
    ):
        dets_list, ratios, dwdhs = self.predict_batch(
            [image], conf=conf, iou=iou, max_det=max_det
        )
        return dets_list, ratios[0], dwdhs[0]

    def predict_batch(
        self,
        images: List[np.ndarray],
        conf: float = 0.25,
        iou: float = 0.45,
        max_det: Optional[int] = None,
    ):
        if not images:
            return [], [], []
        detector_kwargs = {"max_det": int(max_det)} if max_det is not None else {}
        raw_batch = self.model.predict_batch(
            images, conf=conf, iou=iou, **detector_kwargs
        )
        dets_list = []
        for det_records in raw_batch:
            if not det_records:
                dets_list.append(
                    torch.empty((0, 6), dtype=torch.float32, device=self.torch_device)
                )
            else:
                rows = []
                for det in det_records:
                    b = det["box"]
                    score = float(det.get("score", 0.0))
                    cls_idx = int(det.get("class_id", 0))
                    cls_id = float(cls_idx)
                    lbl = str(det.get("label", str(cls_idx)))
                    if lbl and (
                        not self._explicit_names
                        or cls_idx >= len(self.names)
                        or self.names[cls_idx] == str(cls_idx)
                    ):
                        if lbl != str(cls_idx):
                            self._dynamic_names[cls_idx] = lbl
                    self._seen_labels.add(lbl)
                    rows.append(
                        [
                            float(b[0]),
                            float(b[1]),
                            float(b[2]),
                            float(b[3]),
                            score,
                            cls_id,
                        ]
                    )
                dets_list.append(
                    torch.tensor(
                        rows, dtype=torch.float32, device=self.torch_device
                    )
                )
        ratios = [1.0] * len(images)
        dwdhs = [(0.0, 0.0)] * len(images)
        return dets_list, ratios, dwdhs


def _load_image_source(source: Any) -> Tuple[np.ndarray, Optional[str]]:
    """Convert a source into a BGR NumPy array and optional local path."""
    path_str = None
    if isinstance(source, (str, os.PathLike)):
        candidate = os.fsdecode(os.fspath(source))
        if len(candidate) <= 4096 and os.path.exists(candidate):
            path_str = candidate
    bgr_img, _, _ = load_image(source)
    return bgr_img, path_str


def _raw_detection_box_xyxy(det: Dict[str, Any]) -> Optional[List[float]]:
    """Return a raw pipeline detection box as ``[x1, y1, x2, y2]``.

    The variant pipelines emit COCO-style ``bbox`` records
    (``[x, y, width, height]``), while adapters and historical callers may
    provide a ``box`` that is already in ``[x1, y1, x2, y2]`` coordinates.
    Normalizing here keeps :class:`DetectionResult` consistent for every
    backend.
    """
    box = det.get("box")
    if box is None:
        bbox = det.get("bbox")
        if bbox is None or len(bbox) != 4:
            return None
        x, y, width, height = [float(v) for v in bbox]
        return [x, y, x + width, y + height]
    if len(box) != 4:
        return None
    return [float(v) for v in box]


class YOLF:
    """YOLF: You Only Look Focused.

    High-level adaptive small-object detector.

    Args:
        model: Ultralytics checkpoint/name, Torchvision identifier, Hugging Face
            ID, ``BaseDetectionModel``, ``torch.nn.Module``, or callable.
            Required; YOLF does not choose a checkpoint for you.
        variant: ``'base'`` (balanced), ``'a'`` (aggressive), or ``'s'``
            (static-first small-object domain preset).
        preset: Optional named preset (e.g. ``fast``).  Explicit values
            override preset values.
        confidence: Candidate confidence threshold. Default: 0.25.
        iou_threshold: Detector NMS IoU. Default: 0.4.
        base_pass_iou: NMS IoU for the global discovery pass. Default: 0.25.
        global_nms_threshold: Fusion IoU threshold (alias
            ``fusion_iou_threshold``). Default: 0.4.
        grid_size: Coverage tile size in pixels. Default: 640.
        target_tile_size: Layer-2 zoom crop size (alias ``zoom_size``).
        overlap: Coverage-grid overlap fraction (alias ``overlap_ratio``).
        gnms_mode: GNMS kernel (alias ``centrality_mode``). Default:
            ``centrality``; ``projection``, ``corridor``, ``gaussian``,
            ``inner_edge_cdf``, and ``super_gaussian`` are also available.
        device: ``'cuda'``, ``'rocm'``/``'hip'``, ``'mps'``, ``'xpu'``,
            ``'openvino'``, ``'intel:gpu'``, ``'intel:cpu'``,
            ``'dml'``/``'qualcomm'``, ``'cpu'``, or ``None`` for
            auto-detection. For ONNX Runtime this is a provider hint.
        backend: ``'auto'`` (default), ``'ultralytics'``, ``'onnxruntime'``,
            ``'tensorrt'``, ``'openvino'``, or ``'rknn'``. ``auto`` selects
            ONNX Runtime for ``.onnx`` when installed, TensorRT for
            ``.engine``/``.plan``, OpenVINO for IR directories, and RKNN for
            ``.rknn``.
        provider: ONNX Runtime execution provider (``cpu``, ``cuda``,
            ``tensorrt``, ``openvino``, ``dml``, ``coreml``, ``qnn``, or
            ``rocm``).
        backend_options: Runtime-specific keyword arguments such as
            ``provider_options``, ``session_options``, ``class_names``, or
            ``max_det``.
        max_history: Maximum number of run-telemetry entries retained for
            :meth:`get_analytics`. Default: ``1000``. Use ``None`` for an
            unbounded list or ``0`` to disable history.
        retain_source_image: Keep the decoded source image on the result so
            ``result.plot()`` works without an explicit image. Default: ``True``.

    Additional keyword arguments (``max_targets``, ``fusion``, ``frs``,
    ``routing``, ...) are validated where known and forwarded to the selected
    pipeline.
    """

    def __init__(
        self,
        model: Union[str, Any] = _REQUIRED_MODEL,
        variant: str = "base",
        confidence: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        grid_size: Optional[int] = None,
        target_tile_size: Optional[int] = None,
        enable_zoom: Optional[bool] = None,
        overlap: Optional[float] = None,
        alpha_c: Optional[float] = None,
        gnms_mode: Optional[str] = None,
        base_trust_px: Optional[float] = None,
        fragment_contain: Optional[float] = None,
        frs: Optional[bool] = None,
        frs_dynamic: Optional[bool] = None,
        routing: Optional[bool] = None,
        device: Optional[str] = None,
        backend: Optional[str] = None,
        *,
        provider: Optional[str] = None,
        backend_options: Optional[Dict[str, Any]] = None,
        preset: Optional[str] = None,
        base_pass_iou: Optional[float] = None,
        base_pass_conf: Optional[float] = None,
        global_nms_threshold: Optional[float] = None,
        target_select: Optional[str] = None,
        dynamic_select: Optional[str] = None,
        radius: Optional[float] = None,
        max_history: Optional[int] = 1000,
        retain_source_image: bool = True,
        class_names: Optional[Union[Dict[int, str], List[str]]] = None,
        **kwargs,
    ):
        if model is _REQUIRED_MODEL or model is None or (
            isinstance(model, str) and not model.strip()
        ):
            raise ConfigurationError(
                "YOLF needs a detector model, but none was provided.",
                code="MODEL_REQUIRED",
                details={"model": model},
                remediation=(
                    "Pass model= with one of:\n"
                    "  - a local checkpoint: "
                    "YOLF(model='weights/yolo26s.pt')\n"
                    "  - an Ultralytics name: YOLF(model='yolo26s.pt')  "
                    "(downloaded on first use)\n"
                    "  - a Torchvision model: "
                    "YOLF(model='torchvision:fasterrcnn_resnet50_fpn')\n"
                    "  - a Hugging Face ID: "
                    "YOLF(model='facebook/detr-resnet-50')\n"
                    "  - an already-loaded detector instance.\n"
                    "No checkpoint is bundled or chosen by default.\n"
                    "Docs: https://auraflaa.github.io/yolf/guide/custom-models/"
                ),
            )
        self.variant = str(variant).lower().strip()
        if self.variant not in _VARIANT_DEFAULTS:
            raise ConfigurationError(
                f"Unknown YOLF variant {variant!r}. Expected one of: 'base', 'a', 's'.",
                code="INVALID_VARIANT",
                details={"variant": variant},
                remediation=(
                    "Choose 'base' (balanced), 'a' (aggressive), or "
                    "'s' (small-object aerial)."
                ),
            )

        explicit = _normalize_api_params(
            {
                "confidence": confidence,
                "iou_threshold": iou_threshold,
                "grid_size": grid_size,
                "target_tile_size": target_tile_size,
                "enable_zoom": enable_zoom,
                "overlap": overlap,
                "alpha_c": alpha_c,
                "gnms_mode": gnms_mode,
                "base_trust_px": base_trust_px,
                "fragment_contain": fragment_contain,
                "frs": frs,
                "frs_dynamic": frs_dynamic,
                "routing": routing,
                "base_pass_iou": base_pass_iou,
                "base_pass_conf": base_pass_conf,
                "global_nms_threshold": global_nms_threshold,
                "target_select": target_select,
                "dynamic_select": dynamic_select,
                "radius": radius,
            }
        )
        explicit = {k: v for k, v in explicit.items() if v is not None}
        extra = _normalize_api_params(kwargs, strict=True)
        if (
            self.variant == "s"
            and explicit.get("target_select") is not None
            and "dynamic_select" not in explicit
            and extra.get("dynamic_select") is None
        ):
            explicit["dynamic_select"] = explicit["target_select"]

        config: Dict[str, Any] = dict(_VARIANT_DEFAULTS[self.variant])
        if preset:
            config.update(_preset_config(preset))
        config.update({k: v for k, v in extra.items() if v is not None})
        # Explicit named arguments always win over aliases in **kwargs.
        config.update(explicit)
        config.pop("variant", None)
        _coerce_config(config)
        _validate_config(config)
        self._config = config
        self.preset = str(preset) if preset else None
        # Track only user-supplied values (plus preset values), so a per-call
        # variant switch can start from that variant's own defaults instead of
        # inheriting unrelated defaults from the instance variant.
        self._instance_overrides: Dict[str, Any] = {}
        if preset:
            self._instance_overrides.update(_preset_config(preset))
        self._instance_overrides.update(
            {k: v for k, v in extra.items() if v is not None}
        )
        self._instance_overrides.update(explicit)

        self.raw_model = model
        plan = resolve_backend_plan(
            model, backend=backend, provider=provider, device=device
        )
        self.backend = plan.backend
        self.provider = plan.provider
        self.backend_options = dict(backend_options or {})
        if self.backend in ("onnxruntime", "rknn"):
            # ONNX Runtime providers and RKNN's NPU runtime are not PyTorch
            # devices; selecting a torch device here would be misleading.
            self.device = plan.device or "cpu"
        else:
            self.device = select_device(plan.device)

        model_hint = (
            str(model).lower()
            if isinstance(model, (str, os.PathLike))
            else ""
        )
        if (
            self.backend == "ultralytics"
            and model_hint.endswith((".onnx", ".ort"))
            and str(self.device).startswith("intel:")
        ):
            if device not in (None, "auto", "default"):
                raise ConfigurationError(
                    "Ultralytics ONNX execution does not accept an Intel "
                    "OpenVINO device string.",
                    code="BACKEND_DEVICE_MISMATCH",
                    details={"device": str(device), "model": model_hint},
                    remediation=(
                        "Use backend='onnxruntime' with provider='openvino' "
                        "for an ONNX model, or use backend='openvino' with a "
                        "PyTorch checkpoint or OpenVINO IR."
                    ),
                )
            logger.warning(
                "Ultralytics cannot run an ONNX model on %s; using CPU. "
                "Install onnxruntime for ONNX acceleration.",
                self.device,
            )
            self.device = "cpu"

        # Commonly accessed attributes (canonical plus compatibility aliases).
        self.confidence = float(config["confidence"])
        self.iou_threshold = float(config["iou_threshold"])
        self.base_pass_iou = float(config.get("base_pass_iou", 0.25))
        self.base_pass_conf = float(config.get("base_pass_conf", 0.05))
        self.global_nms_threshold = float(
            config.get("global_nms_threshold", 0.4)
        )
        self.grid_size = int(config["grid_size"])
        self.target_tile_size = int(config["target_tile_size"])
        self.zoom_size = self.target_tile_size  # historical alias
        self.enable_zoom = bool(config["enable_zoom"])
        self.overlap = float(config.get("overlap", 0.0))
        self.overlap_ratio = self.overlap  # historical alias
        self.alpha_c = float(config.get("alpha_c", 1.0))
        self.gnms_mode = canonical_gnms_mode(config.get("gnms_mode", "centrality"))
        self.centrality_mode = self.gnms_mode  # historical alias
        self.base_trust_px = float(config.get("base_trust_px", 160))
        self.fragment_contain = float(config.get("fragment_contain", 0.8))
        self.frs = bool(config.get("frs", True))
        self.frs_dynamic = bool(config.get("frs_dynamic", True))
        self.routing = bool(config.get("routing", True))
        self.target_select = str(
            config.get("dynamic_select" if self.variant == "s" else "target_select", "uncertain")
        )
        self.radius = config.get("radius")

        adapter_kwargs: Dict[str, Any] = {}
        if class_names is not None:
            adapter_kwargs["class_names"] = class_names
        try:
            self.model_adapter = create_model_adapter(
                model,
                device=self.device,
                backend=self.backend,
                provider=self.provider,
                backend_options=self.backend_options,
                **adapter_kwargs,
            )
        except YOLFError:
            raise
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to initialize the detection model {model!r}: {exc}",
                details={
                    "model": str(model),
                    "device": self.device,
                    "backend": self.backend,
                    "provider": self.provider,
                },
                remediation=(
                    f"Could not load {model!r} with backend="
                    f"{self.backend!r} on device={self.device!r}. Check that "
                    "the path exists and is a complete checkpoint for that "
                    "backend (.pt PyTorch, .onnx ONNX Runtime, .engine/.plan "
                    "TensorRT, OpenVINO IR directory, or .rknn Rockchip). Run "
                    "'yolf env' to verify the installed runtime, and retry with "
                    "--device cpu if the accelerator is the problem. For a "
                    "recognized Ultralytics name, allow the first download or "
                    "pre-download the weights. Docs: "
                    "https://auraflaa.github.io/yolf/guide/custom-models/"
                ),
            ) from exc

        self.backend = getattr(self.model_adapter, "backend_name", self.backend)
        self.provider = getattr(self.model_adapter, "provider", self.provider)
        if device in (None, "", "auto", "default"):
            self.device = getattr(self.model_adapter, "device", self.device)
        self._dataset_bridge = ModelDatasetBridge(
            self.model_adapter, device=self.device, class_names=class_names
        )

        self.last_result: Optional[DetectionResult] = None
        self.last_run_stats: Optional[Dict[str, Any]] = None
        if max_history is None:
            self.max_history: Optional[int] = None
        else:
            try:
                self.max_history = max(0, int(max_history))
            except (TypeError, ValueError) as exc:
                raise ConfigurationError(
                    f"max_history must be a non-negative integer or None, got {max_history!r}.",
                    code="INVALID_HISTORY_LIMIT",
                    details={"max_history": max_history},
                ) from exc
        self._retain_source_image = _as_bool(
            retain_source_image, "retain_source_image"
        )
        self.history: List[Dict[str, Any]] = []
        self._analytics_total_images = 0
        self._analytics_total_detections = 0
        self._analytics_total_small_objects = 0
        self._analytics_latency_sum_ms = 0.0

    def get_config(self) -> Dict[str, Any]:
        """Return the active canonical hyperparameters."""
        cfg = dict(self._config)
        cfg.update(
            {
                "variant": self.variant,
                "device": self.device,
                "backend": self.backend,
                "provider": self.provider,
                "gnms_mode": self.gnms_mode,
            }
        )
        if self.preset:
            cfg["preset"] = self.preset
        return cfg

    @property
    def class_names(self) -> List[str]:
        """Return the detector's resolved class-name list."""
        return list(self._dataset_bridge.names)

    @property
    def metadata(self) -> Dict[str, Any]:
        """Return a JSON-friendly snapshot of the detector and its configuration.

        The result exposes the same information as direct attributes and in
        ``DetectionResult.metadata`` for every individual run.
        """
        model_path = getattr(self.model_adapter, "model_path", None)
        return {
            "schema_version": SCHEMA_VERSION,
            "model": str(self.raw_model),
            "model_path": str(model_path) if model_path is not None else None,
            "variant": self.variant,
            "device": self.device,
            "backend": self.backend,
            "provider": self.provider,
            "preset": self.preset,
            "class_names": self.class_names,
            "config": self.get_config(),
        }

    def _resolve_run_config(self, overrides: Dict[str, Any]) -> Dict[str, Any]:
        """Merge per-call overrides over the correct variant defaults.

        ``variant`` is kept in the resolved mapping because it selects the
        pipeline per request.  When a call switches variants, the target
        variant's defaults are the baseline and only user-supplied instance
        values (plus any preset) are carried across.
        """
        if not overrides:
            cfg = dict(self._config)
            cfg["variant"] = self.variant
            return cfg
        normalized = _normalize_api_params(overrides, strict=True)
        preset_name = normalized.pop("preset", None)
        variant = str(normalized.get("variant", self.variant)).lower().strip()
        if variant not in _VARIANT_DEFAULTS:
            raise ConfigurationError(
                f"Unknown YOLF variant {variant!r}.",
                code="INVALID_VARIANT",
                details={"variant": variant},
                remediation="Choose one of: base, a, s.",
            )

        config = dict(_VARIANT_DEFAULTS[variant])
        config.update(self._instance_overrides)
        if preset_name:
            config.update(_preset_config(str(preset_name)))
        if (
            variant == "s"
            and normalized.get("target_select") is not None
            and "dynamic_select" not in normalized
        ):
            normalized["dynamic_select"] = normalized["target_select"]
        config.update({k: v for k, v in normalized.items() if v is not None})
        config["variant"] = variant

        _coerce_config(config)
        _validate_config(config)
        return config

    def _build_payload(
        self, config: Dict[str, Any], image: np.ndarray, path_str: Optional[str]
    ) -> Dict[str, Any]:
        """Build a pipeline payload with synchronized canonical/internal keys."""
        payload: Dict[str, Any] = {
            "image": image,
            "image_path": path_str,
            "confidence": config["confidence"],
            # ``threshold`` is the detector-NMS name used by the pipelines.
            "threshold": config["iou_threshold"],
            "iou_threshold": config["iou_threshold"],
            "base_pass_iou": config.get("base_pass_iou", 0.25),
            "global_nms_threshold": config.get(
                "global_nms_threshold", 0.4
            ),
            "grid_size": config["grid_size"],
            "tile_size": config.get("tile_size", config["grid_size"]),
            "target_tile_size": config["target_tile_size"],
            "zoom_size": config["target_tile_size"],
            "enable_zoom": config["enable_zoom"],
            "overlap": config.get("overlap", 0.0),
            "overlap_ratio": config.get("overlap", 0.0),
            "alpha_c": config.get("alpha_c", 1.0),
            "gnms_mode": config.get("gnms_mode", "centrality"),
            "centrality_mode": config.get("gnms_mode", "centrality"),
            "device": self.device,
        }
        # Forward every extra parameter (max_targets, fusion, frs, ...).
        for key, value in config.items():
            if key not in payload and value is not None:
                payload[key] = value
        if self.preset:
            payload.setdefault("preset", self.preset)
        payload.setdefault("variant", self.variant)
        return payload

    def _run_variant_pipeline(
        self, variant: str, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        variant = str(variant).lower().strip()
        module_name = {
            "s": "yolf_s.pipeline",
            "a": "yolf_a.pipeline",
        }.get(variant, "yolf.pipeline")
        try:
            module = __import__(module_name, fromlist=["run_pipeline"])
        except ImportError as exc:
            raise MissingDependencyError(
                f"The {variant!r} pipeline requires optional detection dependencies ({exc}).",
                details={"variant": variant, "module": module_name},
                remediation='Install them with: pip install "yolf[detect]"',
            ) from exc
        return module.run_pipeline(
            json_data=payload,
            dataset="default",
            dataset_instance=self._dataset_bridge,
            server_config={"DEVICE": self.device},
        )

    def predict(self, source: Any, **overrides) -> DetectionResult:
        """Run adaptive inference on an image source.

        Args:
            source: Local path, URL, base64 string, BGR NumPy array, or PIL Image.
            **overrides: Per-call parameter overrides.  Canonical names and
                historical aliases are both accepted; explicit values win over
                the instance configuration and any preset.

        Returns:
            A validated :class:`DetectionResult`.
        """
        start_time = time.perf_counter()
        img, path_str = _load_image_source(source)
        h, w = img.shape[:2]

        run_overrides = dict(overrides)
        retain_override = run_overrides.pop("retain_source_image", None)
        config = self._resolve_run_config(run_overrides)
        run_preset = overrides.get("preset", self.preset)
        run_preset = str(run_preset) if run_preset else None
        variant = str(config.pop("variant", self.variant)).lower().strip()
        if variant not in _VARIANT_DEFAULTS:
            raise ConfigurationError(
                f"Unknown YOLF variant {variant!r}.",
                code="INVALID_VARIANT",
                details={"variant": variant},
                remediation="Choose one of: base, a, s.",
            )
        payload = self._build_payload(config, img, path_str)
        # The endpoint alias (or a direct ``variant=`` override) wins over the
        # detector instance's default pipeline.
        payload["variant"] = variant
        if run_preset:
            payload["preset"] = run_preset

        try:
            raw_output = self._run_variant_pipeline(variant, payload)
        except YOLFError:
            raise
        except Exception as exc:
            raise InferenceError(
                f"YOLF pipeline execution failed on image shape ({h}x{w}): {exc}",
                code="PIPELINE_INFERENCE_FAILED",
                details={
                    "image_shape": [h, w],
                    "variant": variant,
                    "device": self.device,
                    "error": str(exc),
                },
                remediation=(
                    "If CUDA ran out of memory, reduce grid_size or run on CPU "
                    "with device='cpu'."
                ),
            ) from exc

        total_time_ms = (time.perf_counter() - start_time) * 1000.0

        if not isinstance(raw_output, dict):
            raise InferenceError(
                f"Pipeline returned {type(raw_output).__name__}, expected a mapping.",
                code="INVALID_PIPELINE_OUTPUT",
                details={"variant": variant},
            )
        if raw_output.get("status") == "error":
            raise InferenceError(
                raw_output.get("message", "Pipeline reported an unspecified error."),
                code=str(raw_output.get("predict_error", "PIPELINE_ERROR")).upper(),
                details={"variant": variant, "response": raw_output},
            )

        raw_dets = raw_output.get("bounding_boxes")
        if raw_dets is None:
            raw_dets = raw_output.get("detections")
        if raw_dets is None:
            raw_dets = []
        stage_metrics = raw_output.get("stage_metrics", {}) or {}

        boxes: List[List[float]] = []
        scores: List[float] = []
        labels: List[str] = []
        class_ids: List[int] = []
        for det in raw_dets:
            if not isinstance(det, dict):
                continue
            box = _raw_detection_box_xyxy(det)
            if box is None:
                continue
            boxes.append(box)
            raw_score = det.get("score")
            if raw_score is None:
                raw_score = det.get("confidence")
            scores.append(0.0 if raw_score is None else float(raw_score))
            raw_label = det.get("label")
            if raw_label is None:
                raw_label = det.get("class_name")
            labels.append("object" if raw_label is None else str(raw_label))
            raw_cid = det.get("class_id")
            if raw_cid is None:
                raw_cid = det.get("class")
            class_ids.append(0 if raw_cid is None else int(raw_cid))

        if variant == "s":
            inference_seconds = float(stage_metrics.get("static_inference", 0.0)) + float(
                stage_metrics.get("dynamic_inference", 0.0)
            )
            fusion_seconds = float(stage_metrics.get("global_nms", 0.0))
            num_tiles = int(stage_metrics.get("static_tiles", 0))
            num_zoom = int(stage_metrics.get("dynamic_crops", 0))
        else:
            inference_seconds = float(stage_metrics.get("base_pass", 0.0)) + float(
                stage_metrics.get("patch_inference", 0.0)
            )
            fusion_seconds = float(stage_metrics.get("patch_merging", 0.0))
            targeted = int(stage_metrics.get("targeted_tiles", 0))
            num_tiles = int(
                stage_metrics.get(
                    "grid_tiles",
                    max(0, int(stage_metrics.get("tiles_count", 0)) - targeted),
                )
            )
            num_zoom = targeted

        timings = {
            "total_latency_ms": total_time_ms,
            "inference_latency_ms": inference_seconds * 1000.0,
            "fusion_latency_ms": fusion_seconds * 1000.0,
        }
        stats = {
            "num_tiles": num_tiles,
            "num_zoom_windows": num_zoom,
            "total_pixels_processed": int(
                stage_metrics.get("crop_pixels", 0)
            )
            + int(stage_metrics.get("base_pass_pixels", 0)),
            "final_detections": len(boxes),
        }

        image_id = (
            os.path.basename(path_str) if path_str else "memory_image"
        )
        result = DetectionResult(
            boxes=boxes,
            scores=scores,
            labels=labels,
            class_ids=class_ids,
            orig_shape=(h, w),
            timings=timings,
            stats=stats,
            metadata={
                "variant": variant,
                "device": self.device,
                "backend": self.backend,
                "provider": self.provider,
                "model": str(self.raw_model),
                "image_id": image_id,
                "preset": run_preset,
                "gnms_mode": payload["gnms_mode"],
                "iou_threshold": payload["iou_threshold"],
                "global_nms_threshold": payload["global_nms_threshold"],
                "base_pass_iou": payload["base_pass_iou"],
                "base_pass_conf": payload.get("base_pass_conf"),
                "class_names": list(self._dataset_bridge.names),
                "config": dict(config),
                "schema_version": SCHEMA_VERSION,
            },
            source_image=img
            if (
                self._retain_source_image
                if retain_override is None
                else _as_bool(
                    retain_override,
                    "retain_source_image",
                )
            )
            else None,
        )
        diagnostics = raw_output.get("diagnostics")
        if diagnostics is not None:
            result.metadata["diagnostics"] = diagnostics

        self.last_result = result
        self.last_run_stats = result.analytics
        self._analytics_total_images += 1
        self._analytics_total_detections += result.count
        self._analytics_total_small_objects += result.small_objects
        self._analytics_latency_sum_ms += result.latency_ms
        if self.max_history != 0:
            self.history.append(result.analytics)
            if self.max_history is not None and len(self.history) > self.max_history:
                del self.history[0 : len(self.history) - self.max_history]
        return result

    def get_analytics(self) -> Dict[str, Any]:
        """Compute aggregate post-run statistics across processed images."""
        total_runs = self._analytics_total_images
        if total_runs == 0:
            return {
                "total_images": 0,
                "total_detections": 0,
                "total_small_objects": 0,
                "overall_small_object_ratio": 0.0,
                "average_latency_ms": 0.0,
                "average_fps": 0.0,
                "average_detections_per_image": 0.0,
            }

        total_dets = self._analytics_total_detections
        total_small = self._analytics_total_small_objects
        avg_lat = round(self._analytics_latency_sum_ms / total_runs, 2)
        avg_fps = (
            round(1000.0 / max(avg_lat, 1e-3), 2) if avg_lat > 0 else 0.0
        )
        return {
            "total_images": total_runs,
            "total_detections": total_dets,
            "total_small_objects": total_small,
            "overall_small_object_ratio": round(
                total_small / max(total_dets, 1), 4
            ),
            "average_latency_ms": avg_lat,
            "average_fps": avg_fps,
            "average_detections_per_image": round(total_dets / total_runs, 2),
        }

    def reset_analytics(self) -> None:
        """Reset the historical run-telemetry buffer and aggregate counters."""
        self.history.clear()
        self._analytics_total_images = 0
        self._analytics_total_detections = 0
        self._analytics_total_small_objects = 0
        self._analytics_latency_sum_ms = 0.0
        self.last_result = None
        self.last_run_stats = None

    def __call__(self, source: Any, **overrides) -> DetectionResult:
        return self.predict(source, **overrides)


class YOLFA(YOLF):
    """YOLF-A: aggressive refinement-first processing for dense scenes."""

    def __init__(
        self,
        model: Union[str, Any] = _REQUIRED_MODEL,
        *,
        preset: Optional[str] = None,
        **kwargs,
    ):
        kwargs.pop("variant", None)
        super().__init__(
            model=model, variant="a", preset=preset, **kwargs
        )


class YOLFS(YOLF):
    """YOLF-S: static-first small-object aerial/satellite domain variant.

    YOLF-S is a domain variant, not a successor to base YOLF.
    """

    def __init__(
        self,
        model: Union[str, Any] = _REQUIRED_MODEL,
        *,
        preset: Optional[str] = None,
        **kwargs,
    ):
        kwargs.pop("variant", None)
        super().__init__(
            model=model, variant="s", preset=preset, **kwargs
        )


def detect(
    source: Any,
    model: Union[str, Any] = _REQUIRED_MODEL,
    variant: str = "base",
    device: Optional[str] = None,
    preset: Optional[str] = None,
    backend: Optional[str] = None,
    provider: Optional[str] = None,
    backend_options: Optional[Dict[str, Any]] = None,
    **kwargs,
) -> DetectionResult:
    """Run YOLF detection with a one-line functional interface.

    Example::

        >>> result = yolf.detect("aerial.jpg", model="yolo26s.pt", variant="s")

        >>> result = yolf.detect(
        ...     "aerial.jpg",
        ...     model="yolo26s.onnx",
        ...     backend="onnxruntime",
        ...     provider="cuda",
        ... )
    """
    detector = YOLF(
        model=model,
        variant=variant,
        device=device,
        preset=preset,
        backend=backend,
        provider=provider,
        backend_options=backend_options,
        **kwargs,
    )
    return detector.predict(source)


predict = detect


__all__ = [
    "SCHEMA_VERSION",
    "YOLF",
    "YOLFA",
    "YOLFS",
    "DetectionResult",
    "detect",
    "predict",
    "DEFAULT_BASE_CONFIG",
    "DEFAULT_A_CONFIG",
    "DEFAULT_S_CONFIG",
    "VALID_GNMS_MODES",
    "canonical_gnms_mode",
    "validate_config",
    "get_weights_dir",
    "resolve_model_weights",
    "download_model_weights",
    "load_image",
    "YOLFError",
    "InvalidImageError",
    "ConfigurationError",
    "ModelNotFoundError",
    "ModelLoadError",
    "InferenceError",
    "HardwareDeviceError",
    "MissingDependencyError",
]
