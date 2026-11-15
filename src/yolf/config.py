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

"""Layered configuration management for the YOLF variants.

Precedence (lowest to highest)::

    config.yaml defaults < named preset < server CLI values < request payload

Public aliases (``zoom_size``, ``overlap_ratio``, ``centrality_mode``,
``fusion_iou_threshold``, ...) are canonicalised at every layer, so a caller may
use either spelling.  Explicit values always override a preset.

The module only imports the standard library at import time; PyYAML is imported
inside :meth:`Config._load_defaults` because ``yolf.config`` is also used by
lightweight tooling.
"""

from __future__ import annotations

import os
import sys
from copy import deepcopy
from typing import Any, Dict, Mapping, Optional

from yolf.errors import MissingDependencyError
from yolf.params import canonical_name, normalize_params
from yolf.presets import resolve_preset


class Config:
    """Manage hyperparameters for the standard YOLF pipeline."""

    #: Internal canonical key -> historical uppercase server key.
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

    #: ``"existing"`` only lets extra server keys update keys already present in
    #: the defaults; ``"all"`` also adds new ones.
    EXTRA_SERVER_KEYS = 'existing'

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            # Resolve relative to the concrete package (yolf, yolf_a, yolf_s)
            # so subclasses automatically read their own config.yaml.
            module = sys.modules.get(type(self).__module__)
            module_file = getattr(module, '__file__', __file__) or __file__
            base_dir = os.path.dirname(os.path.abspath(module_file))
            config_path = os.path.join(base_dir, 'config.yaml')
        self.config_path = config_path
        self._defaults = self._load_defaults()

    def _load_defaults(self) -> Dict[str, Any]:
        if not os.path.exists(self.config_path):
            return {}
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - core dependency normally present
            raise MissingDependencyError(
                "Reading YOLF configuration requires PyYAML.",
                details={"path": self.config_path, "error": str(exc)},
                remediation=(
                    "Install it with 'pip install pyyaml', or reinstall the "
                    "package from the repository root with 'pip install .'. "
                    "Docs: https://auraflaa.github.io/yolf/installation/"
                ),
            ) from exc
        with open(self.config_path, encoding='utf-8') as handle:
            return yaml.safe_load(handle) or {}

    @property
    def defaults(self) -> Dict[str, Any]:
        """Return a defensive copy of the YAML defaults."""
        return deepcopy(self._defaults)

    def merge_params(
        self,
        server_config: Optional[Mapping[str, Any]] = None,
        request_payload: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Merge configuration layers in precedence order."""
        merged = deepcopy(self._defaults)
        # Named presets are a low-precedence layer: apply any preset supplied by
        # either layer before the explicit server/request values so that server
        # CLI values and explicit request values keep precedence over presets.
        for layer in (server_config, request_payload):
            if not layer:
                continue
            normalized = normalize_params(layer)
            preset_name = normalized.get("preset")
            if preset_name:
                for key, value in resolve_preset(str(preset_name)).items():
                    merged[canonical_name(key)] = value
        merged = self._apply_layer(
            merged, server_config, server_layer=True, apply_preset=False
        )
        merged = self._apply_layer(
            merged, request_payload, server_layer=False, apply_preset=False
        )
        return merged

    def _apply_layer(
        self,
        base: Dict[str, Any],
        layer: Optional[Mapping[str, Any]],
        *,
        server_layer: bool,
        apply_preset: bool = True,
    ) -> Dict[str, Any]:
        if not layer:
            return base

        normalized = normalize_params(layer)

        if apply_preset:
            preset_name = normalized.get('preset')
            if preset_name:
                for key, value in resolve_preset(str(preset_name)).items():
                    base[canonical_name(key)] = value

        if not server_layer:
            for key, value in normalized.items():
                if value is not None:
                    base[canonical_name(key)] = value
            return base

        consumed = set()
        for canonical_key, server_key in self.SERVER_MAPPING.items():
            for candidate in (server_key, canonical_key):
                normalized_key = candidate.strip().lower()
                if normalized_key in normalized:
                    value = normalized[normalized_key]
                    consumed.add(normalized_key)
                    if value is not None:
                        base[canonical_name(canonical_key)] = value
                    break

        for key, value in normalized.items():
            if value is None or key in consumed:
                continue
            target = canonical_name(key)
            if self.EXTRA_SERVER_KEYS == 'all' or target in base:
                base[target] = value

        return base


__all__ = ['Config']
