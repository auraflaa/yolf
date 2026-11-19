# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

"""Shared utilities for the YOLF packages.

The namespace is lazy on purpose: importing ``yolf.common`` (or a submodule such
as ``yolf.common.exceptions``) must not drag in torch, OpenCV, Pillow, or
network clients.  Each name is resolved on first access instead.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict

from yolf.errors import MissingDependencyError

_LAZY: Dict[str, str] = {
    "Logger": "yolf.common.logger",
    "log_exception": "yolf.common.logger",
    "DEFAULT_DEVICE": "yolf.common.device",
    "get_default_device": "yolf.common.device",
    "select_device": "yolf.common.device",
    "get_device_info": "yolf.common.device",
    "print_env_info": "yolf.common.device",
    "WEIGHTS_DIR": "yolf.common.weights",
    "get_weights_dir": "yolf.common.weights",
    "is_yolo_model_name": "yolf.common.weights",
    "resolve_model_weights": "yolf.common.weights",
    "download_model_weights": "yolf.common.weights",
    "download_weight_file": "yolf.common.weights",
    "compute_file_sha256": "yolf.common.weights",
    "verify_checkpoint_checksum": "yolf.common.weights",
    "KNOWN_CHECKPOINT_SHA256": "yolf.common.weights",
    "get_openvino_export_path": "yolf.common.weights",
    "load_image": "yolf.common.image_loader",
    "YOLFError": "yolf.errors",
    "InvalidImageError": "yolf.errors",
    "ConfigurationError": "yolf.errors",
    "ModelNotFoundError": "yolf.errors",
    "ModelLoadError": "yolf.errors",
    "InferenceError": "yolf.errors",
    "HardwareDeviceError": "yolf.errors",
    "ServerRuntimeError": "yolf.errors",
    "MissingDependencyError": "yolf.errors",
}


def __getattr__(name: str) -> Any:
    if name not in _LAZY:
        raise AttributeError(f"module 'yolf.common' has no attribute {name!r}")
    module_name = _LAZY[name]
    try:
        module = importlib.import_module(module_name)
    except MissingDependencyError:
        raise
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise MissingDependencyError(
            f"'{name}' requires an optional YOLF dependency ({exc}).",
            code="MISSING_OPTIONAL_DEPENDENCY",
            details={"attribute": name, "module": module_name, "error": str(exc)},
            remediation='Install the detection stack with: pip install "yolf[detect]".',
        ) from exc
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY))


__all__ = sorted(_LAZY)
