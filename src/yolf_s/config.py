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

"""
YOLF-S Configuration Manager
============================
Loads default hyperparameters from config.yaml, manages runtime overrides
from CLI flags and per-request JSON payloads.
"""

import os
import yaml
from copy import deepcopy
from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
DEBUG_OUTPUT = False
TEST_RUNNER = False

queueHandler = None


class Config:
    """Manages YOLF-S hyperparameters with layered overrides:
    1. config.yaml defaults
    2. Server CLI arguments (via app.config)
    3. Per-request JSON payload overrides
    """

    def __init__(self, config_path=None):
        if config_path is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            config_path = os.path.join(base_dir, 'config.yaml')
        self.config_path = config_path
        self._defaults = self._load_defaults()

    def _load_defaults(self):
        if os.path.exists(self.config_path):
            with open(self.config_path, 'r') as f:
                return yaml.safe_load(f) or {}
        return {}

    @property
    def defaults(self):
        return deepcopy(self._defaults)

    def merge_params(self, server_config=None, request_payload=None):
        """Merge configuration layers in precedence order:
        Defaults -> Server Config (CLI) -> Request Payload.
        """
        merged = deepcopy(self._defaults)
        
        # Apply server CLI overrides
        if server_config:
            mapping = {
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
                'diagnostics': 'DIAGNOSTICS'
            }
            for yaml_key, srv_key in mapping.items():
                val = server_config.get(srv_key)
                if val is None:
                    val = server_config.get(yaml_key)
                if val is not None:
                    merged[yaml_key] = val

            for srv_k, srv_v in server_config.items():
                if srv_v is not None:
                    low_k = srv_k.lower()
                    if low_k not in mapping:
                        merged[low_k] = srv_v

        # Apply per-request JSON payload overrides
        if request_payload and isinstance(request_payload, dict):
            for k, v in request_payload.items():
                if v is not None:
                    merged[k] = v

        return merged
