# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

"""
YOLF-S: Static-First Adaptive Inference for Small-Object Detection
"""

import importlib

from yolf_s import utils
from yolf_s.config import Config

__all__ = ['Config', 'Predictor', 'Dataset', 'pipeline', 'utils']


def __getattr__(name: str):
    if name == 'pipeline':
        return importlib.import_module('yolf_s.pipeline')
    if name in ('Predictor', 'Dataset'):
        mod = importlib.import_module('yolf_s.predictor')
        return getattr(mod, name)
    raise AttributeError(f"module 'yolf_s' has no attribute {name!r}")
