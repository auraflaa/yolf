# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

"""Named, reproducible configuration presets.

Presets are *defaults*, not magic: explicit request/API values always win.  The
``campaign_v3`` preset captures the settings used by the reported v3 benchmark
campaign so a reader can reproduce that operating point without hand-editing
YAML.  Scientific caveats for that campaign are documented in
``docs-src/hyperparameters.md``.
"""

from typing import Any, Dict, Mapping

from yolf.errors import ConfigurationError

PRESETS: Dict[str, Dict[str, Any]] = {
    "default": {},
    # Operating point used by the 2026-10 v3 campaign: low candidate
    # confidence, fusion IoU 0.65, base-pass IoU 0.25, projection kernel.
    "campaign_v3": {
        "confidence": 0.01,
        "threshold": 0.65,
        "base_pass_iou": 0.25,
        "gnms_mode": "projection",
    },
    # Explicit aliases make the intent discoverable.
    "campaign": {
        "confidence": 0.01,
        "threshold": 0.65,
        "base_pass_iou": 0.25,
        "gnms_mode": "projection",
    },
    # A deliberately smaller/faster configuration for interactive use.  It is
    # not a benchmark preset and must not be used for benchmark numbers.
    "fast": {
        "max_targets": 2,
        "target_select": "score",
    },
    # Confidence-sorted zoom placement with Effective Radius placed-tile suppression.
    "effective_radius": {
        "target_select": "effective_radius",
        "dynamic_select": "effective_radius",
    },
    # Locked paper benchmark protocol: Super-Gaussian GNMS, boundary-shifted
    # coverage tiling, Stage 4 interior-border filtering, Base Trust, K=8 zooms,
    # fragment containment disabled, and low-confidence AP@500 scoring.
    "paper_campaign": {
        "gnms_mode": "super_gaussian",
        "grid_placement": "boundary_shifted",
        "grid_edge_drop": True,
        "fragment_contain": 0.0,
        "target_tile_size": 320,
        "max_targets": 8,
        "overlap": 0.20,
        "confidence": 0.01,
        "threshold": 0.65,
        "global_nms_threshold": 0.4,
        "base_trust_px": 160,
        "base_centrality_scale": 0.5,
        "fusion_centrality_weight": 0.5,
        "zoom_filter": True,
        "zoom_max_box": 160,
        "edge_px": 2,
        "max_det": 500,
    },
}
PRESETS["paper"] = dict(PRESETS["paper_campaign"])
PRESETS["benchmark"] = dict(PRESETS["campaign_v3"])
PRESETS["reproduce_v3"] = dict(PRESETS["campaign_v3"])


def list_presets():
    """Return the available preset names."""
    return sorted(PRESETS)


def resolve_preset(name: str) -> Dict[str, Any]:
    """Return a copy of the named preset, raising an actionable error if unknown."""
    if name is None:
        return {}
    clean = str(name).strip().lower().replace("-", "_")
    if clean not in PRESETS:
        raise ConfigurationError(
            f"Unknown configuration preset {name!r}.",
            code="UNKNOWN_PRESET",
            details={"preset": name, "available": list_presets()},
            remediation=f"Choose one of: {', '.join(list_presets())}.",
        )
    return dict(PRESETS[clean])


def apply_preset(config: Mapping[str, Any], name: str) -> Dict[str, Any]:
    """Overlay ``name`` underneath an explicit configuration mapping."""
    merged = resolve_preset(name)
    merged.update(dict(config or {}))
    if name:
        merged.setdefault("preset", str(name))
    return merged


__all__ = ["PRESETS", "list_presets", "resolve_preset", "apply_preset"]
