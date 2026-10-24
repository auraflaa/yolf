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
Common Shared Module for YOLF Framework
======================================
Contains shared logging, hardware device auto-detection, weight management,
and image loading utilities across yolo, yolf, yolf_a, and yolt packages.
"""

try:
    from common.logger import Logger, log_exception
    from common.device import DEFAULT_DEVICE, get_default_device
    from common.weights import (
        WEIGHTS_DIR,
        get_weights_dir,
        is_yolo_model_name,
        resolve_model_weights,
        download_model_weights,
        download_weight_file,
        get_openvino_export_path,
    )
    from common.image_loader import load_image
    from common.exceptions import (
        YOLFError,
        InvalidImageError,
        ConfigurationError,
        ModelNotFoundError,
        ModelLoadError,
        InferenceError,
        HardwareDeviceError,
        ServerRuntimeError,
    )
except ImportError:
    from src.common.logger import Logger, log_exception
    from src.common.device import DEFAULT_DEVICE, get_default_device
    from src.common.weights import (
        WEIGHTS_DIR,
        get_weights_dir,
        is_yolo_model_name,
        resolve_model_weights,
        download_model_weights,
        download_weight_file,
        get_openvino_export_path,
    )
    from src.common.image_loader import load_image
    from src.common.exceptions import (
        YOLFError,
        InvalidImageError,
        ConfigurationError,
        ModelNotFoundError,
        ModelLoadError,
        InferenceError,
        HardwareDeviceError,
        ServerRuntimeError,
    )

__all__ = [
    "Logger",
    "log_exception",
    "DEFAULT_DEVICE",
    "get_default_device",
    "WEIGHTS_DIR",
    "get_weights_dir",
    "is_yolo_model_name",
    "resolve_model_weights",
    "download_model_weights",
    "download_weight_file",
    "get_openvino_export_path",
    "load_image",
    "YOLFError",
    "InvalidImageError",
    "ConfigurationError",
    "ModelNotFoundError",
    "ModelLoadError",
    "InferenceError",
    "HardwareDeviceError",
    "ServerRuntimeError",
]


