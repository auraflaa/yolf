# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

"""Configuration manager for the static-first YOLF-S variant."""

from __future__ import annotations

from typing import Dict

from yolf.config import Config as _BaseConfig


class Config(_BaseConfig):
    """Manage YOLF-S hyperparameters with layered overrides."""

    SERVER_MAPPING: Dict[str, str] = {
        'host': 'HOST',
        'port': 'PORT',
        'tile_size': 'TILE_SIZE',
        'target_tile_size': 'TARGET_TILE_SIZE',
        'overlap': 'OVERLAP',
        'grid_size': 'GRID_SIZE',
        'max_targets': 'MAX_TARGETS',
        'max_det': 'MAX_DET',
        'routing': 'ROUTING',
        'route_conf': 'ROUTE_CONF',
        'alpha_c': 'ALPHA_C',
        'alpha': 'ALPHA',
        'radius': 'RADIUS',
        'ocl': 'OCL',
        'dynamic': 'DYNAMIC',
        'dynamic_select': 'DYNAMIC_SELECT',
        'zoom_filter': 'ZOOM_FILTER',
        'zoom_max_box': 'ZOOM_MAX_BOX',
        'edge_px': 'EDGE_PX',
        'fusion_centrality_weight': 'FUSION_CENTRALITY_WEIGHT',
        'global_nms_threshold': 'GLOBAL_NMS_THRESHOLD',
        'gnms_mode': 'GNMS_MODE',
        'grid_placement': 'GRID_PLACEMENT',
        'grid_edge_drop': 'GRID_EDGE_DROP',
        'class_aware': 'CLASS_AWARE',
        'sigma_scale': 'SIGMA_SCALE',
        'tau_scale': 'GNMS_TAU_SCALE',
        'tau_sg': 'GNMS_TAU_SG',
        'beta': 'BETA',
        's_min': 'S_MIN',
        'lambda_pe': 'LAMBDA_PE',
        'confidence': 'CONFIDENCE',
        'threshold': 'THRESHOLD',
        'model': 'MODEL',
        'diagnostics': 'DIAGNOSTICS',
    }

    # YOLF-S historically accepted arbitrary extra server keys.
    EXTRA_SERVER_KEYS = 'all'


__all__ = ['Config']
