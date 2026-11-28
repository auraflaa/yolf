# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

"""Configuration manager for the aggressive YOLF-A variant.

The layer-merging and alias-normalisation logic lives in :mod:`yolf.config`;
YOLF-A only declares which uppercase server keys map to its YAML keys.
"""

from __future__ import annotations

from typing import Dict

from yolf.config import Config as _BaseConfig


class Config(_BaseConfig):
    """Manage YOLF-A hyperparameters with layered overrides."""

    SERVER_MAPPING: Dict[str, str] = {
        'host': 'HOST',
        'port': 'PORT',
        'model': 'MODEL',
        'target_select': 'TARGET_SELECT',
        'target_tile_size': 'TARGET_TILE_SIZE',
        'max_targets': 'MAX_TARGETS',
        'max_patch': 'MAX_PATCH',
        'max_det': 'MAX_DET',
        'grid_size': 'GRID_SIZE',
        'grid': 'GRID',
        'zoom_filter': 'ZOOM_FILTER',
        'zoom_max_box': 'ZOOM_MAX_BOX',
        'edge_px': 'EDGE_PX',
        'zoom_skip_large': 'ZOOM_SKIP_LARGE',
        'zoom_skip_score': 'ZOOM_SKIP_SCORE',
        'base_trust_px': 'BASE_TRUST_PX',
        'base_centrality_scale': 'BASE_CENTRALITY_SCALE',
        'fusion': 'FUSION',
        'fusion_centrality_weight': 'FUSION_CENTRALITY_WEIGHT',
        'global_nms_threshold': 'GLOBAL_NMS_THRESHOLD',
        'gnms_mode': 'GNMS_MODE',
        'grid_placement': 'GRID_PLACEMENT',
        'grid_edge_drop': 'GRID_EDGE_DROP',
        'sigma_scale': 'GNMS_SIGMA_SCALE',
        'tau_scale': 'GNMS_TAU_SCALE',
        'tau_sg': 'GNMS_TAU_SG',
        'beta': 'GNMS_BETA',
        's_min': 'GNMS_S_MIN',
        'lambda_pe': 'GNMS_LAMBDA',
        'confidence': 'CONFIDENCE',
        'threshold': 'THRESHOLD',
        'ocl': 'DEFAULT_OCL',
        'alpha_c': 'ALPHA_C',
        'alpha': 'ALPHA',
        'radius': 'RADIUS',
        'sort_by_centrality': 'SORT_BY_CENTRALITY',
        'diagnostics': 'DIAGNOSTICS',
    }


__all__ = ['Config']
