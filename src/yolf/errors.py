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

"""Dependency-free YOLF error hierarchy.

This module is the canonical import location for every public exception.  It
deliberately imports nothing outside the standard library, which lets callers
use ``yolf.errors`` (and ``import yolf``) without the optional detection stack.

``yolf.common.exceptions`` remains as a backwards-compatible re-export.
"""

from typing import Any, Dict, Optional


class YOLFError(Exception):
    """Base exception for all YOLF framework errors.

    Attributes:
        message: Human-readable error description.
        code: Machine-readable error code (e.g. ``IMAGE_NOT_FOUND``).
        details: Dictionary of contextual parameters.
        remediation: Guidance on how to resolve the issue.
        status_code: Recommended HTTP status code for REST API responses.
    """

    def __init__(
        self,
        message: str,
        code: str = "YOLF_GENERAL_ERROR",
        details: Optional[Dict[str, Any]] = None,
        remediation: Optional[str] = None,
        status_code: int = 500,
    ):
        super().__init__(message)
        self.message = message
        self.code = code
        self.details = details or {}
        self.remediation = remediation or (
            "Consult documentation at https://auraflaa.github.io/yolf/ for guidance."
        )
        self.status_code = status_code

    def to_dict(self) -> Dict[str, Any]:
        """Convert the exception to the public structured error schema."""
        return {
            "error": {
                "type": self.__class__.__name__,
                "code": self.code,
                "message": self.message,
                "details": self.details,
                "remediation": self.remediation,
            },
            "status": "error",
            "success": False,
        }

    def __str__(self) -> str:
        base = f"[{self.code}] {self.message}"
        if self.remediation:
            base += f"\nRemediation: {self.remediation}"
        return base


class InvalidImageError(YOLFError, ValueError):
    """Raised when an input image cannot be located, decoded, or is invalid."""

    def __init__(
        self,
        message: str,
        code: str = "INVALID_IMAGE",
        details: Optional[Dict[str, Any]] = None,
        remediation: Optional[str] = None,
        status_code: int = 400,
    ):
        super().__init__(
            message=message,
            code=code,
            details=details,
            remediation=remediation
            or (
                "Pass an existing file path, an http(s) URL (when remote images "
                "are enabled), or a base64/data URI. Supported formats are JPEG, "
                "PNG, BMP, TIFF, and WebP. CLI example: "
                "yolf predict image.jpg --model yolo26s.pt. "
                "Docs: https://auraflaa.github.io/yolf/troubleshooting/"
            ),
            status_code=status_code,
        )


class ConfigurationError(YOLFError, ValueError):
    """Raised when algorithmic parameters, thresholds, or variants are invalid."""

    def __init__(
        self,
        message: str,
        code: str = "CONFIG_ERROR",
        details: Optional[Dict[str, Any]] = None,
        remediation: Optional[str] = None,
    ):
        super().__init__(
            message=message,
            code=code,
            details=details,
            remediation=remediation
            or (
                "Check the named value against the documented ranges: "
                "confidence and detector IoU must be in [0, 1], grid_size and "
                "tile sizes must be positive. Run the command with --debug for "
                "the full traceback. Docs: "
                "https://auraflaa.github.io/yolf/hyperparameters/"
            ),
            status_code=400,
        )


class ModelNotFoundError(YOLFError, FileNotFoundError):
    """Raised when model weights cannot be found locally."""

    def __init__(
        self,
        message: str,
        code: str = "MODEL_NOT_FOUND",
        details: Optional[Dict[str, Any]] = None,
        remediation: Optional[str] = None,
    ):
        super().__init__(
            message=message,
            code=code,
            details=details,
            remediation=remediation
            or (
                "Place the checkpoint in ./weights/, set YOLF_WEIGHTS_DIR, or "
                "pass an absolute path. A recognized Ultralytics model name "
                "(for example yolo26s.pt) is downloaded on first use when "
                "auto-download is enabled. Run 'yolf env' to inspect paths and "
                "runtimes. Docs: "
                "https://auraflaa.github.io/yolf/troubleshooting/"
            ),
            status_code=404,
        )


class ModelLoadError(YOLFError, RuntimeError):
    """Raised when a checkpoint exists but cannot be loaded."""

    def __init__(
        self,
        message: str,
        code: str = "MODEL_LOAD_FAILED",
        details: Optional[Dict[str, Any]] = None,
        remediation: Optional[str] = None,
    ):
        super().__init__(
            message=message,
            code=code,
            details=details,
            remediation=remediation
            or (
                "Confirm the file is a complete checkpoint for the selected "
                "backend: PyTorch .pt, ONNX .onnx, TensorRT .engine/.plan, an "
                "OpenVINO IR directory, or RKNN .rknn. Run 'yolf env' to check "
                "runtime versions, or retry with --device cpu to isolate a "
                "device problem. Docs: "
                "https://auraflaa.github.io/yolf/troubleshooting/"
            ),
            status_code=500,
        )


class InferenceError(YOLFError, RuntimeError):
    """Raised when model execution fails during tiling, forwarding, or fusion."""

    def __init__(
        self,
        message: str,
        code: str = "INFERENCE_FAILED",
        details: Optional[Dict[str, Any]] = None,
        remediation: Optional[str] = None,
    ):
        super().__init__(
            message=message,
            code=code,
            details=details,
            remediation=remediation
            or (
                "If memory is exhausted, reduce --grid-size, lower --max-patch, "
                "or add --no-zoom; retry with --device cpu to rule out the "
                "accelerator. Re-run with --debug for the full traceback. Docs: "
                "https://auraflaa.github.io/yolf/troubleshooting/"
            ),
            status_code=500,
        )


class HardwareDeviceError(YOLFError, RuntimeError):
    """Raised when a requested compute device cannot be initialized."""

    def __init__(
        self,
        message: str,
        code: str = "DEVICE_UNAVAILABLE",
        details: Optional[Dict[str, Any]] = None,
        remediation: Optional[str] = None,
    ):
        super().__init__(
            message=message,
            code=code,
            details=details,
            remediation=remediation
            or (
                "Run 'yolf env' to see which devices this machine actually "
                "supports. Retry with --device cpu to continue, or install the "
                "matching runtime extra. Supported today: cpu and intel:cpu "
                "(OpenVINO). Docs: "
                "https://auraflaa.github.io/yolf/guide/backend-validation/"
            ),
            status_code=500,
        )


class ServerRuntimeError(YOLFError, RuntimeError):
    """Raised when an HTTP REST endpoint operation fails."""

    def __init__(
        self,
        message: str,
        code: str = "SERVER_ERROR",
        details: Optional[Dict[str, Any]] = None,
        remediation: Optional[str] = None,
        status_code: int = 500,
    ):
        super().__init__(
            message=message,
            code=code,
            details=details,
            remediation=remediation or "Verify REST payload format and server configuration.",
            status_code=status_code,
        )


class MissingDependencyError(YOLFError, ImportError):
    """Raised when an optional extra is required for the requested feature."""

    def __init__(
        self,
        message: str,
        code: str = "MISSING_OPTIONAL_DEPENDENCY",
        details: Optional[Dict[str, Any]] = None,
        remediation: Optional[str] = None,
    ):
        super().__init__(
            message=message,
            code=code,
            details=details,
            remediation=remediation
            or (
                "From a source checkout install the matching extra, for example "
                'pip install ".[detect]"; after the first PyPI release use '
                'pip install "yolf[detect]". Run \'yolf env\' to see what is '
                "already installed. Docs: "
                "https://auraflaa.github.io/yolf/installation/"
            ),
            status_code=500,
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
