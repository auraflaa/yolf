# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

"""Backwards-compatible alias for :mod:`yolf.errors`.

New code should import from ``yolf.errors`` directly.  This module exists so
existing integrations using ``yolf.common.exceptions`` keep working.
"""

from yolf.errors import (
    ConfigurationError,
    HardwareDeviceError,
    InferenceError,
    InvalidImageError,
    MissingDependencyError,
    ModelLoadError,
    ModelNotFoundError,
    ServerRuntimeError,
    YOLFError,
)

__all__ = [
    "YOLFError",
    "InvalidImageError",
    "ConfigurationError",
    "ModelNotFoundError",
    "ModelLoadError",
    "InferenceError",
    "HardwareDeviceError",
    "ServerRuntimeError",
    "MissingDependencyError",
]
