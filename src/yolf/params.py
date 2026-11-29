# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

"""Canonical hyperparameter names, aliases, and CLI argument definitions.

Keeping this module free of torch/OpenCV/Flask is what makes ``yolf --help``,
``yolf --version``, and ``yolf docs`` work in a core-only installation.
"""

import argparse
import math
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

TARGET_SELECT_MODES: Tuple[str, ...] = ("uncertain", "effective_radius", "score")
DYNAMIC_SELECT_MODES: Tuple[str, ...] = (
    "uncertain",
    "effective_radius",
    "score",
    "cover",
    "density",
    "frs",
)

_TARGET_SELECT_ALIASES: Dict[str, str] = {
    "uncertain": "uncertain",
    "uncertainty": "uncertain",
    "uncertainty_guided": "uncertain",
    "uncertaintyguided": "uncertain",
    "cover": "uncertain",
    "coverage": "uncertain",
    "density": "uncertain",
    "effective_radius": "effective_radius",
    "effectiveradius": "effective_radius",
    "effective": "effective_radius",
    "radius": "effective_radius",
    "frs": "effective_radius",
    "score": "score",
}

_AUTO_SENTINELS = ("auto", "none", "null", "")


def canonical_target_select(value: Any) -> str:
    """Return the canonical zoom selection policy (``uncertain``, ``effective_radius``, or ``score``)."""
    clean = str(value or "uncertain").strip().lower().replace("-", "_").replace(" ", "_")
    if clean in _TARGET_SELECT_ALIASES:
        return _TARGET_SELECT_ALIASES[clean]
    raise ValueError(
        f"Unknown zoom selection policy {value!r}. Expected 'uncertain', 'effective_radius', or 'score'."
    )


def parse_optional_float(value: Any) -> Optional[float]:
    """Parse an optional float parameter, returning ``None`` for ``None``/``'auto'``/``'none'``/``''``."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"Expected a numeric value or None, got boolean {value!r}.")
    if isinstance(value, str) and value.strip().lower() in _AUTO_SENTINELS:
        return None
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"Expected a finite numeric value or None, got {value!r}.")
    return parsed

# Public (preferred) name -> historical/internal name.  The public API accepts
# both; payloads sent to the pipelines always use the canonical/internal name.
ALIASES: Dict[str, str] = {
    "zoom_size": "target_tile_size",
    "zoom_tile_size": "target_tile_size",
    "overlap_ratio": "overlap",
    "centrality_mode": "gnms_mode",
    "fusion_iou_threshold": "global_nms_threshold",
    "gnms_iou_threshold": "global_nms_threshold",
    "conf": "confidence",
    "iou": "threshold",
    "max_patches": "max_patch",
    "patches": "max_patch",
    "base_pass_iou_threshold": "base_pass_iou",
    "base_pass_confidence": "base_pass_conf",
    "static_tile_size": "tile_size",
    "static_overlap": "overlap",
    "route_ocl": "ocl",
}

# Values used by the request parser for type coercion.
PARAM_TYPES: Dict[str, type] = {
    "confidence": float,
    "threshold": float,
    "iou_threshold": float,
    "base_pass_iou": float,
    "base_pass_conf": float,
    "global_nms_threshold": float,
    "grid_size": int,
    "tile_size": int,
    "target_tile_size": int,
    "enable_zoom": bool,
    "grid": bool,
    "overlap": float,
    "alpha_c": float,
    "alpha": float,
    "radius": float,
    "ocl": str,
    "gnms_mode": str,
    "fusion": str,
    "fusion_centrality_weight": float,
    "sigma_scale": float,
    "tau_scale": float,
    "tau_sg": float,
    "beta": float,
    "s_min": float,
    "lambda_pe": float,
    "grid_placement": str,
    "boundary_shift_grid": bool,
    "max_targets": int,
    "max_patch": int,
    "max_det": int,
    "target_select": str,
    "target_min_count": int,
    "uncertain_max_score": float,
    "uncertain_max_size": int,
    "zoom_skip_large": float,
    "zoom_skip_score": float,
    "routing": bool,
    "route_conf": float,
    "zoom_filter": bool,
    "zoom_max_box": float,
    "edge_px": int,
    "base_trust_px": float,
    "base_centrality_scale": float,
    "fragment_contain": float,
    "grid_edge_drop": bool,
    "frs": bool,
    "frs_dynamic": bool,
    "class_aware": bool,
    "sort_by_centrality": bool,
    "diagnostics": bool,
    "dynamic": bool,
    "dynamic_select": str,
    "preset": str,
    "variant": str,
    "device": str,
}

# Backwards-compatible name used by server.py and older user code.
KNOWN_HYPERPARAM_KEYS = PARAM_TYPES


def canonical_name(key: str) -> str:
    """Return the canonical payload name for a user-facing parameter key."""
    clean = str(key).strip().lower().lstrip("-").replace("-", "_")
    return ALIASES.get(clean, clean)


def parse_param_value(key: str, value: Any) -> Any:
    """Coerce a string/raw value to the declared type, leaving bad values alone.

    Validation is intentionally deferred to the detector/configuration layer so
    callers get an actionable :class:`~yolf.errors.ConfigurationError` rather
    than a generic ``ValueError`` from an HTTP parser.
    """
    if value is None:
        return None
    canon = canonical_name(key)
    target = PARAM_TYPES.get(canon)
    if target is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            return bool(value)
        if isinstance(value, float):
            if math.isfinite(value):
                return bool(value)
            return value
        text = str(value).strip().lower()
        if text in ("1", "true", "yes", "on", "enable", "enabled"):
            return True
        if text in ("0", "false", "no", "off", "disable", "disabled", "none", "null"):
            return False
        return value
    if target is int:
        if isinstance(value, bool) or isinstance(value, int):
            return value
        if isinstance(value, str):
            text = value.strip().lower()
            if (canon == "tile_size" and text == "cell") or (
                canon == "max_patch" and text == "grid"
            ):
                return text
        try:
            f = float(value)
            if math.isfinite(f) and f.is_integer():
                return int(f)
        except (TypeError, ValueError, OverflowError):
            pass
        return value
    if target is float:
        if isinstance(value, bool):
            return value
        try:
            f = float(value)
            if math.isfinite(f):
                return f
        except (TypeError, ValueError, OverflowError):
            pass
        return value
    if target is str:
        return str(value).strip()
    return value


def extract_params_from_dict(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract and type-coerce known parameters from an HTTP/CLI mapping.

    Canonical spellings win over historical aliases regardless of mapping
    order, matching :func:`normalize_params`.  Unknown keys are ignored so a
    request body may carry unrelated fields (for example ``image_base64``).
    """
    parsed: Dict[str, Any] = {}
    for key, value in normalize_params(raw).items():
        if key in PARAM_TYPES:
            parsed[key] = parse_param_value(key, value)
    return parsed


def normalize_params(
    params: Optional[Mapping[str, Any]],
    *,
    keep_aliases: bool = False,
) -> Dict[str, Any]:
    """Return a new mapping with public aliases rewritten to canonical names.

    When both an alias and its canonical name are present, the canonical value
    wins (it is the more explicit modern spelling).  ``keep_aliases`` preserves
    the original alias keys for diagnostics/backwards compatibility.
    """
    if not params:
        return {}
    supplied = {
        str(k).strip().lower().lstrip("-").replace("-", "_"): v
        for k, v in params.items()
    }
    normalized: Dict[str, Any] = {}
    if keep_aliases:
        normalized.update(supplied)
    for key, value in supplied.items():
        canonical = ALIASES.get(key, key)
        # If the canonical spelling is also supplied, it wins regardless of
        # insertion order.  This makes alias precedence deterministic.
        if key != canonical and canonical in supplied:
            continue
        normalized[canonical] = value
    return normalized


def known_keys() -> Iterable[str]:
    """Return the canonical parser keys (useful for documentation/tests)."""
    return tuple(PARAM_TYPES.keys())


def to_bool(value: Any, default: bool = False) -> bool:
    """Coerce CLI/YAML/HTTP values to a boolean."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return bool(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return default
        return bool(value)
    return str(value).strip().lower() in ("1", "true", "yes", "on", "enable", "enabled")


def coalesce(
    params: Mapping[str, Any],
    merged: Optional[Mapping[str, Any]] = None,
    *names: str,
    default: Any = None,
    explicit: Optional[Iterable[str]] = None,
) -> Any:
    """Return the first non-``None`` value for ``names``.

    Resolution order is designed for the pipeline's three configuration layers:

    1. An explicitly supplied request value (when ``explicit`` is given).
    2. Any value already present in ``params``.
    3. The merged server/YAML configuration.
    4. ``default``.

    This lets a canonical request key (``iou_threshold``) win over a default
    internal key (``threshold``) that the config layer injects later.
    """
    lookup_names: list[str] = []
    for name in names:
        for candidate in (name, canonical_name(name)):
            if candidate not in lookup_names:
                lookup_names.append(candidate)
    explicit_set = {
        candidate
        for name in (explicit or ())
        for candidate in (name, canonical_name(name))
    }
    if explicit_set:
        for name in lookup_names:
            if name in explicit_set and params.get(name) is not None:
                return params[name]
    for name in lookup_names:
        if params.get(name) is not None:
            return params[name]
    if merged:
        for name in lookup_names:
            if merged.get(name) is not None:
                return merged[name]
    return default


# ---------------------------------------------------------------------------
# CLI argument registration
# ---------------------------------------------------------------------------
def _cli_target_select(value: str) -> str:
    clean = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if clean in ("uncertain", "uncertainty", "uncertainty_guided", "uncertaintyguided"):
        return "uncertain"
    if clean in ("effective_radius", "effectiveradius", "effective", "radius"):
        return "effective_radius"
    return clean


def add_hyperparameter_args(parser, *, extended: bool = False):
    """Register the shared detector/fusion hyperparameter CLI flags."""
    def _ext(text: str) -> Any:
        return text if extended else argparse.SUPPRESS

    parser.add_argument("--confidence", "--conf", "-c", type=float, default=None,
                        help="Candidate detection confidence threshold (default: 0.25)")
    parser.add_argument("--iou-threshold", "--iou", "--threshold", dest="iou_threshold",
                        type=float, default=None,
                        help="Detector NMS IoU threshold passed to the backend (default: 0.4)")
    parser.add_argument("--base-pass-iou", type=float, default=None,
                        help=_ext("NMS IoU for the global base pass (default: 0.25)"))
    parser.add_argument("--base-pass-conf", "--base-pass-confidence", dest="base_pass_conf",
                        type=float, default=None,
                        help=_ext("Discovery confidence for the base pass (default: 0.05)"))
    parser.add_argument("--global-nms-threshold", "--fusion-iou-threshold",
                        dest="global_nms_threshold", type=float, default=None,
                        help=_ext("IoU threshold for global fusion (default: 0.4)"))
    parser.add_argument("--fusion", choices=["centrality_nms", "legacy_gnms"], default=None,
                        help="Fusion algorithm (default: centrality_nms)")
    parser.add_argument("--fusion-centrality-weight", type=float, default=None,
                        help=_ext("Weight w in rank = score * ((1-w) + w*centrality) (default: 0.5)"))
    parser.add_argument("--centrality-mode", "--gnms-mode", dest="gnms_mode",
                        default=None,
                        help=(
                            "GNMS kernel (default: centrality). Accepted: "
                            "centrality, projection, corridor, gaussian, "
                            "inner_edge_cdf, super_gaussian"
                        ))
    parser.add_argument("--sigma-scale", type=float, default=None,
                        help=_ext("Gaussian sigma scale for the gaussian kernel (default: 0.25)"))
    parser.add_argument("--tau-scale", type=float, default=None,
                        help=_ext("Sigmoid temperature scale for the inner_edge_cdf kernel (default: 0.3333)"))
    parser.add_argument("--tau-sg", type=float, default=None,
                        help=_ext("Flat-top scale for the super_gaussian kernel (default: 0.85)"))
    parser.add_argument("--beta", type=float, default=None,
                        help=_ext("Scale exponent for projection (default: 0.5)"))
    parser.add_argument("--s-min", type=float, default=None,
                        help=_ext("Scale floor for projection (default: 0.05)"))
    parser.add_argument("--lambda-pe", type=float, default=None,
                        help=_ext("Projection penalty scaling for projection kernels (default: 1.0)"))
    parser.add_argument("--grid-placement", choices=["edge_clipped", "boundary_shifted"],
                        default=None,
                        help=_ext("Coverage grid border handling: 'edge_clipped' (default) or 'boundary_shifted'"))
    parser.add_argument("--preset", default=None,
                        help="Named operating point: 'default', 'fast', 'effective_radius', or benchmark presets ('paper_campaign', 'paper', 'campaign_v3'). Explicit flags override the preset.")

    parser.add_argument("--grid-size", "--tile-size", dest="grid_size", type=int, default=None,
                        help="Coverage grid slice size in pixels (default: 640)")
    parser.add_argument("--static-tile-size", dest="tile_size", type=str, default=None,
                        help=_ext("YOLF-S static tile size in pixels, or 'cell' (default: 640)"))
    parser.add_argument("--zoom-size", "--target-tile-size", dest="target_tile_size",
                        type=int, default=None, help="Layer-2 zoom crop size (default: 320)")
    parser.add_argument("--overlap-ratio", "--overlap", "--static-overlap", dest="overlap",
                        type=float, default=None,
                        help=_ext("Overlap ratio between adjacent coverage/static tiles (default: 0.2 base, 0.0 a/s)"))
    parser.add_argument("--grid", dest="grid", action="store_true", default=None,
                        help=_ext("Enable the native-resolution coverage grid (default: enabled)"))
    parser.add_argument("--no-grid", dest="grid", action="store_false", default=None,
                        help=_ext("Disable the coverage grid; use only targeted refinement tiles"))
    parser.add_argument("--enable-zoom", dest="enable_zoom", action="store_true", default=None,
                        help="Enable Layer 2 zoom refinement (default: enabled)")
    parser.add_argument("--no-zoom", dest="enable_zoom", action="store_false", default=None,
                        help="Disable Layer 2 zoom refinement")
    parser.add_argument("--max-targets", type=int, default=None,
                        help=_ext("Maximum dynamic zoom crop budget (default: 6)"))
    parser.add_argument("--max-patch", type=str, default=None,
                        help=_ext("Total patch ceiling budget, or 'grid' for coverage grid only"))
    parser.add_argument("--max-det", type=int, default=None,
                        help=_ext("Detector cap per crop (default: Ultralytics 300; use 500 to match baseline runs)"))

    parser.add_argument("--target-select", type=_cli_target_select,
                        choices=["uncertain", "effective_radius", "score"], default=None,
                        help=_ext("Zoom allocation policy: 'uncertain' (uncertainty-guided) or 'effective_radius' (confidence-sorted placed-tile exclusion); 'score' for legacy scaling (default: uncertain)"))
    parser.add_argument("--target-min-count", type=int, default=None,
                        help=_ext("Minimum priors to anchor a zoom window (default: 2)"))
    parser.add_argument("--uncertain-max-score", type=float, default=None,
                        help=_ext("Upper confidence for uncertain priors (default: 0.5)"))
    parser.add_argument("--uncertain-max-size", type=int, default=None,
                        help=_ext("Max box side px for uncertain priors (default: 64)"))
    parser.add_argument("--zoom-skip-large", type=float, default=None,
                        help=_ext("Skip zoom windows over confident objects above this size px (0 = off)"))
    parser.add_argument("--zoom-skip-score", type=float, default=None,
                        help=_ext("Confidence threshold for --zoom-skip-large (default: 0.25)"))

    parser.add_argument("--routing", dest="routing", action="store_true", default=None,
                        help=_ext("Enable tile-level Effective Radius routing (default: enabled for YOLF-S)"))
    parser.add_argument("--no-routing", dest="routing", action="store_false", default=None,
                        help=_ext("Disable tile-level Effective Radius routing"))
    parser.add_argument("--route-conf", type=float, default=None,
                        help=_ext("Min confidence evaluated for routing radius (default: 0.05)"))
    parser.add_argument("--alpha-c", type=float, default=None,
                        help="Density scaling factor alpha_c (default: 1.0)")
    parser.add_argument("--alpha", type=float, default=None,
                        help=_ext("Manual override for density alpha"))
    parser.add_argument("--radius", type=float, default=None,
                        help=_ext("Manual override for foveal radius"))
    parser.add_argument("--ocl", "--route-ocl", dest="ocl", choices=["image", "tile"], default=None,
                        help=_ext("Operation calculation level (default: image base/A, tile S)"))
    parser.add_argument("--dynamic", dest="dynamic", action="store_true", default=None,
                        help=_ext("Enable YOLF-S dynamic refinement (default: enabled)"))
    parser.add_argument("--no-dynamic", dest="dynamic", action="store_false", default=None,
                        help=_ext("Disable YOLF-S dynamic refinement"))
    parser.add_argument("--dynamic-select",
                        type=_cli_target_select,
                        choices=["uncertain", "effective_radius", "cover", "density", "score", "frs"],
                        default=None,
                        help=_ext("YOLF-S dynamic window policy: 'uncertain' (uncertainty-guided) or 'effective_radius' (confidence-sorted exclusion) (default: uncertain)"))
    parser.add_argument("--class-aware", dest="class_aware", action="store_true", default=None,
                        help=_ext("Run YOLF-S fusion per class (default: enabled)"))
    parser.add_argument("--class-agnostic", dest="class_aware", action="store_false", default=None,
                        help=_ext("Merge classes during YOLF-S fusion"))
    parser.add_argument("--sort-by-centrality", dest="sort_by_centrality",
                        action="store_true", default=None,
                        help=_ext("Sort legacy GNMS candidates by centrality instead of score"))
    parser.add_argument("--diagnostics", dest="diagnostics", action="store_true", default=None,
                        help=_ext("Include per-detection YOLF-S routing provenance"))

    parser.add_argument("--zoom-filter", dest="zoom_filter", action="store_true", default=None,
                        help=_ext("Enable zoom scale-aware filter (default: enabled)"))
    parser.add_argument("--no-zoom-filter", dest="zoom_filter", action="store_false", default=None,
                        help=_ext("Disable zoom scale-aware filter"))
    parser.add_argument("--zoom-max-box", type=float, default=None,
                        help=_ext("Max box px allowed from zoom crops (default: 160)"))
    parser.add_argument("--edge-px", type=int, default=None,
                        help=_ext("Margin px to reject boundary edge boxes (default: 2)"))
    parser.add_argument("--base-trust-px", type=float, default=None,
                        help=_ext("Size px above which base boxes receive C=1.1 (default: 160)"))
    parser.add_argument("--base-centrality-scale", type=float, default=None,
                        help=_ext("Centrality multiplier for smaller base boxes (default: 0.5)"))
    parser.add_argument("--fragment-contain", type=float, default=None,
                        help=_ext("Containment threshold for dropping interior fragments (base only; default: 0.8)"))
    parser.add_argument("--grid-edge-drop", dest="grid_edge_drop", action="store_true", default=None,
                        help=_ext("Drop boxes cut by inner grid seams (base only; default: enabled)"))
    parser.add_argument("--no-grid-edge-drop", dest="grid_edge_drop", action="store_false", default=None,
                        help=_ext("Keep boxes cut by grid seams"))
    parser.add_argument("--frs", dest="frs", action="store_true", default=None,
                        help=_ext("Enable Foveated Redundancy Suppression (default: enabled; active with score/FRS selection)"))
    parser.add_argument("--no-frs", dest="frs", action="store_false", default=None,
                        help=_ext("Disable Foveated Redundancy Suppression"))
    parser.add_argument("--frs-dynamic", dest="frs_dynamic", action="store_true", default=None,
                        help=_ext("Enable dynamic rho sizing for FRS (default: enabled)"))
    parser.add_argument("--no-frs-dynamic", dest="frs_dynamic", action="store_false", default=None,
                        help=_ext("Disable dynamic rho sizing for FRS"))
    return parser


def extract_hyperparameters(args) -> Dict[str, Any]:
    """Extract non-None hyperparameters from an argparse namespace."""
    hyperparams: Dict[str, Any] = {}
    for key in PARAM_TYPES:
        if key in ("variant", "device", "model"):
            continue
        value = getattr(args, key, None)
        if value is not None:
            hyperparams[key] = value
    return hyperparams


__all__ = [
    "ALIASES",
    "PARAM_TYPES",
    "KNOWN_HYPERPARAM_KEYS",
    "TARGET_SELECT_MODES",
    "DYNAMIC_SELECT_MODES",
    "canonical_name",
    "canonical_target_select",
    "parse_optional_float",
    "parse_param_value",
    "extract_params_from_dict",
    "normalize_params",
    "known_keys",
    "to_bool",
    "coalesce",
    "add_hyperparameter_args",
    "extract_hyperparameters",
]
