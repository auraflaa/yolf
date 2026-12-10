# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for the full license text.

"""Inference backend selection and diagnostics.

The module is deliberately import-light.  Torch, Ultralytics, ONNX Runtime,
TensorRT, OpenVINO, and RKNN are probed only when they are requested, so
``import yolf`` and ``yolf env`` remain usable in core-only installations.

YOLF keeps tiling, coordinate mapping, and GNMS independent of the runtime.
A backend only has to translate an image batch into normalized detections:

    [{"box": [x1, y1, x2, y2], "score": 0.9, "label": "car", "class_id": 2}, ...]

Supported runtime families
--------------------------
``ultralytics``
    PyTorch checkpoints plus Ultralytics-managed ONNX/OpenVINO exports.
``onnxruntime``
    Portable execution through ONNX Runtime execution providers, including
    CUDA, TensorRT, OpenVINO, DirectML, CoreML, QNN, ROCm, and CPU.
``tensorrt``
    A serialized TensorRT ``.engine``/``.plan`` through the TensorRT runtime.
``openvino``
    Intel OpenVINO IR through the Ultralytics OpenVINO backend.
``rknn``
    Rockchip RK3588/RK3588S NPU through ``rknn-toolkit-lite2``.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
from typing import Any, Dict, List, NamedTuple, Optional

from yolf.errors import ConfigurationError

#: User-facing backend aliases.  ``auto`` is resolved from the model path.
BACKEND_ALIASES: Dict[str, str] = {
    "": "auto",
    "auto": "auto",
    "default": "auto",
    "ultralytics": "ultralytics",
    "pytorch": "ultralytics",
    "torch": "ultralytics",
    "pt": "ultralytics",
    "onnx": "onnxruntime",
    "onnxruntime": "onnxruntime",
    "ort": "onnxruntime",
    "tensorrt": "tensorrt",
    "trt": "tensorrt",
    "engine": "tensorrt",
    "openvino": "openvino",
    "intel": "openvino",
    "rknn": "rknn",
    "rockchip": "rknn",
    "tflite": "tflite",
    "litert": "tflite",
    "edgetpu": "tflite",
    "coral": "tflite",
    "ncnn": "ncnn",
    "coreml": "onnxruntime",
    "directml": "onnxruntime",
    "dml": "onnxruntime",
    "qnn": "onnxruntime",
    "qualcomm": "onnxruntime",
}

#: Backend aliases that imply a default ONNX Runtime execution provider.
BACKEND_PROVIDER_DEFAULTS: Dict[str, str] = {
    "coreml": "coreml",
    "directml": "directml",
    "dml": "directml",
    "qnn": "qnn",
    "qualcomm": "qnn",
}

#: ONNX Runtime execution-provider aliases.
ORT_PROVIDER_ALIASES: Dict[str, str] = {
    "": "auto",
    "auto": "auto",
    "default": "auto",
    "cpu": "cpu",
    "cpp": "cpu",
    "cuda": "cuda",
    "nvidia": "cuda",
    "gpu": "cuda",
    "tensorrt": "tensorrt",
    "trt": "tensorrt",
    "openvino": "openvino",
    "intel": "openvino",
    "directml": "directml",
    "dml": "directml",
    "coreml": "coreml",
    "ane": "coreml",
    "qnn": "qnn",
    "qualcomm": "qnn",
    "hexagon": "qnn",
    "rocm": "rocm",
    "hip": "rocm",
    "amd": "rocm",
}

#: Provider keys to ONNX Runtime execution-provider names.
ORT_PROVIDER_NAMES: Dict[str, str] = {
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "tensorrt": "TensorrtExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
    "directml": "DmlExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "qnn": "QNNExecutionProvider",
    "rocm": "ROCMExecutionProvider",
}

#: Reverse map used after session creation.
ORT_PROVIDER_KEYS: Dict[str, str] = {
    value: key for key, value in ORT_PROVIDER_NAMES.items()
}

#: Auto-selection order.  Azure EP is intentionally excluded: it targets
#: remote Azure endpoints rather than local edge execution.
ORT_AUTO_PRIORITY = (
    "CUDAExecutionProvider",
    "TensorrtExecutionProvider",
    "ROCMExecutionProvider",
    "OpenVINOExecutionProvider",
    "DmlExecutionProvider",
    "CoreMLExecutionProvider",
    "QNNExecutionProvider",
    "CPUExecutionProvider",
)

#: Human-readable device label for a provider.
ORT_PROVIDER_DEVICES: Dict[str, str] = {
    "cpu": "cpu",
    "cuda": "cuda",
    "tensorrt": "cuda",
    "openvino": "openvino",
    "directml": "dml",
    "coreml": "mps",
    "qnn": "qualcomm",
    "rocm": "rocm",
}


class BackendPlan(NamedTuple):
    """Resolved backend, provider, and device hint."""

    backend: str
    provider: Optional[str]
    device: Optional[str]


def _module_available(name: str) -> bool:
    """Return whether an importable module exists without importing it."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _distribution_version(name: str) -> Optional[str]:
    """Return an installed distribution version, if available."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def infer_backend_from_model(model: Any) -> str:
    """Infer a backend from a checkpoint path or exported-model directory."""
    path: Optional[str] = None
    if isinstance(model, (str, os.PathLike)):
        path = os.fspath(model)

    if path:
        lower = path.lower()
        if lower.endswith((".engine", ".plan")):
            return "tensorrt"
        if lower.endswith((".onnx", ".ort")):
            # A user who installs ONNX Runtime wants the portable runtime,
            # not Ultralytics' OpenCV-DNN fallback.
            return "onnxruntime" if _module_available("onnxruntime") else "ultralytics"
        if lower.endswith(".rknn"):
            return "rknn"
        if lower.endswith(".tflite"):
            if (
                _module_available("ai_edge_litert")
                or _module_available("tflite_runtime")
                or _module_available("tensorflow.lite")
            ):
                return "tflite"
            return "ultralytics"
        if lower.endswith(".param"):
            return "ncnn" if _module_available("ncnn") else "ultralytics"
        if lower.endswith(".xml"):
            return "openvino"
        if os.path.isdir(path):
            try:
                names = os.listdir(path)
            except OSError:
                names = []
            lowered = [name.lower() for name in names]
            if any(name.endswith(".xml") for name in lowered):
                return "openvino"
            if any(name.endswith(".rknn") for name in lowered):
                return "rknn"
            if any(name.endswith(".param") for name in lowered) and any(name.endswith(".bin") for name in lowered):
                return "ncnn" if _module_available("ncnn") else "ultralytics"
        if lower.endswith((".pt", ".pth", ".mlpackage", ".pb")):
            return "ultralytics"

    return "ultralytics"


def normalize_backend(backend: Optional[str] = None, model: Any = None) -> str:
    """Resolve a backend alias, inferring ``auto`` from the model path."""
    raw = "auto" if backend is None else str(backend).strip().lower()
    if raw in ("", "auto", "default"):
        return infer_backend_from_model(model)
    if raw not in BACKEND_ALIASES:
        raise ConfigurationError(
            f"Unknown inference backend {backend!r}.",
            code="INVALID_BACKEND",
            details={
                "backend": str(backend),
                "supported": sorted(set(BACKEND_ALIASES.values()) - {"auto"}),
            },
            remediation=(
                "Use backend='auto', 'ultralytics', 'onnxruntime', 'tensorrt', "
                "'openvino', 'rknn', 'tflite', 'ncnn', 'coreml', 'directml', or 'qnn'."
            ),
        )
    return BACKEND_ALIASES[raw]


def normalize_provider(
    provider: Optional[str] = None, device: Optional[str] = None
) -> Optional[str]:
    """Resolve an ONNX Runtime provider alias from ``provider`` or ``device``."""
    raw = provider
    if raw is None:
        return infer_provider_from_device(device)
    text = str(raw).strip().lower()
    if text in ("", "auto", "default"):
        return infer_provider_from_device(device)
    # Accept full names such as ``CUDAExecutionProvider``.
    if text.endswith("executionprovider"):
        text = text[: -len("ExecutionProvider")].lower()  # normalized below
    if text in ORT_PROVIDER_ALIASES:
        resolved = ORT_PROVIDER_ALIASES[text]
        return None if resolved == "auto" else resolved
    raise ConfigurationError(
        f"Unknown ONNX Runtime provider {provider!r}.",
        code="INVALID_ONNX_PROVIDER",
        details={
            "provider": str(provider),
            "supported": sorted(key for key in ORT_PROVIDER_NAMES),
        },
        remediation=(
            "Use provider='cpu', 'cuda', 'tensorrt', 'openvino', 'dml', "
            "'coreml', 'qnn', or 'rocm'."
        ),
    )


def infer_provider_from_device(device: Optional[str]) -> Optional[str]:
    """Map a YOLF device string to an ONNX Runtime provider key."""
    if not device:
        return None
    text = str(device).strip().lower()
    if text in ("", "auto", "default"):
        return None
    if text.startswith(("cuda", "nvidia")):
        return "cuda"
    if text.startswith(("rocm", "hip", "amd")):
        return "rocm"
    if text.startswith(("openvino", "intel")):
        return "openvino"
    if text.startswith(("dml", "directml", "privateuseone")):
        return "directml"
    if text.startswith(("coreml", "mps", "apple")):
        return "coreml"
    if text.startswith(("qnn", "qualcomm", "hexagon", "adreno", "npu")):
        return "qnn"
    if text.startswith("xpu"):
        # ONNX Runtime does not ship an XPU EP; OpenVINO is the supported
        # Intel accelerator path for ONNX models.
        return "openvino"
    return "cpu"


def provider_device_label(provider: Optional[str]) -> str:
    """Return the device label recorded in YOLF result metadata."""
    if not provider:
        return "cpu"
    return ORT_PROVIDER_DEVICES.get(provider, provider)


def provider_key_from_execution_provider(name: str) -> Optional[str]:
    """Map a full ONNX Runtime EP name back to a stable provider key."""
    return ORT_PROVIDER_KEYS.get(name)


def resolve_backend_plan(
    model: Any,
    backend: Optional[str] = None,
    provider: Optional[str] = None,
    device: Optional[str] = None,
) -> BackendPlan:
    """Resolve backend, provider, and device before the model is loaded.

    The returned ``device`` is a hint for ``select_device`` or a provider
    label for ONNX Runtime, which does not use the PyTorch device layer.
    """
    raw_backend = "auto" if backend is None else str(backend).strip().lower()
    implied_provider = BACKEND_PROVIDER_DEFAULTS.get(raw_backend)
    if implied_provider and (provider is None or str(provider).strip() == ""):
        provider = implied_provider
    resolved = normalize_backend(backend, model)

    if resolved == "onnxruntime":
        resolved_provider = normalize_provider(provider, device)
        explicit_device = str(device).strip().lower() if device else ""
        if resolved_provider:
            if resolved_provider == "openvino" and explicit_device not in (
                "",
                "auto",
                "default",
            ):
                # Preserve the CPU/GPU hint for the OpenVINO execution provider.
                runtime_device = str(device)
            else:
                runtime_device = provider_device_label(resolved_provider)
        elif device:
            runtime_device = str(device)
        else:
            runtime_device = "auto"
        return BackendPlan(resolved, resolved_provider, runtime_device)

    if resolved == "openvino":
        text = None if device is None else str(device).strip().lower()
        if text in (None, "", "auto", "openvino", "openvino:auto"):
            device = "openvino"
        elif text not in (
            "intel:gpu",
            "intel:cpu",
            "intel:npu",
            "openvino:gpu",
            "openvino:cpu",
            "openvino:npu",
        ):
            raise ConfigurationError(
                f"backend='openvino' cannot run on device {device!r}.",
                code="BACKEND_DEVICE_MISMATCH",
                details={"backend": resolved, "device": str(device)},
                remediation=(
                    "Use device='openvino', 'intel:gpu', or 'intel:cpu' "
                    "with the OpenVINO backend."
                ),
            )
        return BackendPlan(resolved, None, device)

    if resolved == "tensorrt":
        if device is None or str(device).strip().lower() in ("", "auto", "default"):
            device = "cuda"
        if not str(device).strip().lower().startswith("cuda"):
            raise ConfigurationError(
                f"backend='tensorrt' requires a CUDA device, got {device!r}.",
                code="BACKEND_DEVICE_MISMATCH",
                details={"backend": resolved, "device": str(device)},
                remediation=(
                    "Use device='cuda' (or 'cuda:0') on NVIDIA Jetson or a "
                    "CUDA-capable GPU."
                ),
            )
        return BackendPlan(resolved, None, device)

    if resolved == "rknn":
        # The RKNN runtime owns the NPU.  The PyTorch device layer is not used.
        return BackendPlan(resolved, None, "rknn")

    if resolved == "tflite":
        dev_text = "" if device is None else str(device).strip().lower()
        if raw_backend in ("edgetpu", "coral") or dev_text in ("edgetpu", "coral", "tpu"):
            return BackendPlan(resolved, None, "edgetpu")
        return BackendPlan(resolved, None, "cpu")

    if resolved == "ncnn":
        dev_text = "" if device is None else str(device).strip().lower()
        if dev_text in ("vulkan", "gpu"):
            return BackendPlan(resolved, None, "vulkan")
        return BackendPlan(resolved, None, "cpu")

    # Ultralytics does not use an ONNX Runtime execution provider; reporting
    # one in metadata would be misleading.
    return BackendPlan(resolved, None, device)


def backend_diagnostics() -> Dict[str, Any]:
    """Return JSON-serializable availability information for edge runtimes."""
    ort_available = _module_available("onnxruntime")
    providers: List[str] = []
    if ort_available:
        try:
            import onnxruntime as ort

            providers = list(ort.get_available_providers())
        except Exception:  # pragma: no cover - broken optional installation
            providers = []

    openvino_devices: List[str] = []
    if _module_available("openvino"):
        try:
            import openvino as ov

            openvino_devices = sorted(str(d) for d in ov.Core().available_devices)
        except Exception:  # pragma: no cover - broken optional installation
            openvino_devices = []

    rknn_available = _module_available("rknnlite") or _module_available("rknn")
    tflite_available = (
        _module_available("ai_edge_litert")
        or _module_available("tflite_runtime")
        or _module_available("tensorflow.lite")
    )
    ncnn_available = _module_available("ncnn")
    tensorrt_available = _module_available("tensorrt")
    ultralytics_available = _module_available("ultralytics")

    return {
        "ultralytics": {
            "available": ultralytics_available,
            "version": _distribution_version("ultralytics"),
        },
        "onnxruntime": {
            "available": ort_available,
            "version": _distribution_version("onnxruntime")
            or _distribution_version("onnxruntime-gpu"),
            "providers": providers,
        },
        "tensorrt": {
            "available": tensorrt_available,
            "version": _distribution_version("tensorrt"),
        },
        "openvino": {
            "available": bool(openvino_devices) or _module_available("openvino"),
            "version": _distribution_version("openvino"),
            "devices": openvino_devices,
        },
        "rknn": {
            "available": rknn_available,
            "version": _distribution_version("rknn-toolkit-lite2")
            or _distribution_version("rknn-toolkit2"),
        },
        "tflite": {
            "available": tflite_available,
            "version": _distribution_version("ai-edge-litert")
            or _distribution_version("tflite-runtime"),
        },
        "ncnn": {
            "available": ncnn_available,
            "version": _distribution_version("ncnn"),
        },
    }
