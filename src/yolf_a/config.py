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

"""Configuration manager for the aggressive YOLF-A variant.

The layer-merging and alias-normalisation logic lives in :mod:`yolf.config`;
YOLF-A only declares which uppercase server keys map to its YAML keys.
"""

from __future__ import annotations

from typing import Dict

from yolf.config import Config as _BaseConfig

DEBUG_OUTPUT = False
TEST_RUNNER = False
queueHandler = None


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
        'sigma_scale': 'GNMS_SIGMA_SCALE',
        'tau_scale': 'GNMS_TAU_SCALE',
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


__all__ = ['Config', 'DEBUG_OUTPUT', 'TEST_RUNNER']
