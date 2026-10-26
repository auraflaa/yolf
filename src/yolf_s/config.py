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

"""Configuration manager for the static-first YOLF-S variant."""

from __future__ import annotations

from typing import Dict

from yolf.config import Config as _BaseConfig

DEBUG_OUTPUT = False
TEST_RUNNER = False
queueHandler = None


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
        'class_aware': 'CLASS_AWARE',
        'sigma_scale': 'SIGMA_SCALE',
        'tau_scale': 'TAU_SCALE',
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


__all__ = ['Config', 'DEBUG_OUTPUT', 'TEST_RUNNER']
