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

import os
import yaml
from copy import deepcopy
from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
DEBUG_OUTPUT = False
TEST_RUNNER = False

queueHandler = None


class Config:
    """Manages YOLF-A hyperparameters with layered precedence:
    config.yaml defaults -> Server CLI arguments -> Request JSON payload.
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
        """Merge configuration layers in precedence order."""
        merged = deepcopy(self._defaults)

        if server_config:
            mapping = {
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
            for yaml_key, srv_key in mapping.items():
                val = server_config.get(srv_key)
                if val is None:
                    val = server_config.get(yaml_key)
                if val is not None:
                    merged[yaml_key] = val

            for k, v in server_config.items():
                k_lower = k.lower()
                if v is not None and k_lower in merged and k_lower not in mapping:
                    merged[k_lower] = v

        if request_payload and isinstance(request_payload, dict):
            for k, v in request_payload.items():
                if v is not None:
                    merged[k] = v

        return merged
