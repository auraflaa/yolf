# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

"""Hardware and device management.

torch is treated as an optional dependency here so that ``yolf env`` and the
package import path work in a core-only installation.  When torch is missing,
device selection deterministically falls back to CPU and the diagnostics report
``torch_installed: false`` instead of raising.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import sys
from typing import Any, Dict, List, Optional, Union

from yolf.errors import HardwareDeviceError

try:  # Optional: keep the package importable without the detection stack.
    import torch
except ImportError:  # pragma: no cover - exercised in core-only installs
    torch = None  # type: ignore[assignment]

logger = logging.getLogger("yolf.device")

#: Explicit requests that route through the Ultralytics OpenVINO backend.
OPENVINO_DEVICE_ALIASES = frozenset(
    {
        "openvino",
        "openvino:auto",
        "openvino:cpu",
        "openvino:gpu",
        "openvino:npu",
        "intel:cpu",
        "intel:gpu",
        "intel:npu",
    }
)

#: AMD ROCm builds expose the CUDA API, so these aliases normalize to ``cuda``.
ROCM_DEVICE_ALIASES = frozenset({"rocm", "hip", "amd", "amd:rocm"})

#: Qualcomm Adreno GPUs are exposed through Windows DirectML.
DIRECTML_DEVICE_ALIASES = frozenset(
    {
        "dml",
        "directml",
        "qualcomm",
        "qualcomm:gpu",
        "adreno",
        "snapdragon",
        "privateuseone",
        "privateuseone:0",
    }
)

_DIRECTML_MODULE: Any = None
_DIRECTML_LOADED = False

# Monkeypatch OpenVINO structure for backward compatibility if present.
try:
    import openvino as ov

    sys.modules["openvino.runtime"] = ov
    ov.runtime = ov
except Exception:
    pass


def torch_available() -> bool:
    """Return whether PyTorch is importable."""
    return torch is not None


def get_openvino_devices() -> List[str]:
    """Return the OpenVINO device plugins available on this host (empty if absent)."""
    try:
        import openvino as ov

        return sorted(str(device) for device in ov.Core().available_devices)
    except Exception:
        return []


def is_openvino_available() -> bool:
    """Return whether the OpenVINO runtime is importable."""
    try:
        import openvino  # noqa: F401
    except Exception:
        return False
    return True


def is_openvino_gpu_available() -> bool:
    """Check if the Intel OpenVINO GPU plugin is available."""
    return any(
        device == "GPU" or device.startswith("GPU.") for device in get_openvino_devices()
    )


def is_openvino_cpu_available() -> bool:
    """Check if the OpenVINO CPU plugin is available."""
    return "CPU" in get_openvino_devices()


def _openvino_error(
    message: str, code: str, requested: str, devices: Optional[List[str]] = None
) -> HardwareDeviceError:
    """Build a consistent, actionable OpenVINO device error."""
    available = get_openvino_devices() if devices is None else devices
    return HardwareDeviceError(
        message,
        code=code,
        details={"requested_device": requested, "openvino_devices": available},
        remediation=(
            "Install the OpenVINO extra with `pip install \"yolf[openvino]\"` and "
            "verify the runtime with `yolf env`. Use device='openvino' for "
            "automatic Intel GPU/CPU selection, 'intel:cpu' for OpenVINO CPU, or "
            "'cpu' for plain PyTorch CPU. See docs-src/api.md "
            "(Hardware Acceleration & Device Matrix) and "
            "docs-src/troubleshooting.md (OpenVINO export failed)."
        ),
    )


def _resolve_openvino_device(device_str: str) -> str:
    """Resolve an OpenVINO alias to the canonical ``intel:*`` device string.

    Explicit OpenVINO requests never fall back to PyTorch CPU. ``openvino``
    selects the Intel GPU when one is present and OpenVINO CPU otherwise;
    ``intel:gpu`` fails fast when no OpenVINO GPU plugin is available.
    """
    if not is_openvino_available():
        raise _openvino_error(
            f"OpenVINO execution was requested (device={device_str!r}), but the "
            "OpenVINO runtime is not installed.",
            "OPENVINO_NOT_INSTALLED",
            device_str,
            devices=[],
        )

    devices = get_openvino_devices()
    if device_str in ("openvino", "openvino:auto"):
        has_gpu = any(
            device == "GPU" or device.startswith("GPU.") for device in devices
        )
        return "intel:gpu" if has_gpu else "intel:cpu"

    if device_str in ("openvino:gpu", "intel:gpu"):
        has_gpu = any(
            device == "GPU" or device.startswith("GPU.") for device in devices
        )
        if not has_gpu:
            raise _openvino_error(
                "OpenVINO GPU execution was requested (device='intel:gpu'), but "
                "no OpenVINO GPU device is available.",
                "OPENVINO_GPU_UNAVAILABLE",
                device_str,
                devices=devices,
            )
        return "intel:gpu"

    if device_str in ("openvino:npu", "intel:npu"):
        has_npu = any(
            device == "NPU" or device.startswith("NPU.") for device in devices
        )
        if not has_npu:
            raise _openvino_error(
                "OpenVINO NPU execution was requested (device='intel:npu'), but "
                "no OpenVINO NPU device is available.",
                "OPENVINO_NPU_UNAVAILABLE",
                device_str,
                devices=devices,
            )
        return "intel:npu"

    return "intel:cpu"


def is_mps_available() -> bool:
    """Check if Apple Silicon Metal Performance Shaders (MPS) is available."""
    if torch is None:
        return False
    try:
        backend = getattr(getattr(torch, "backends", None), "mps", None)
        probe = getattr(backend, "is_available", None)
        return bool(probe and probe())
    except Exception:  # pragma: no cover - defensive against partial builds
        return False


def is_xpu_available() -> bool:
    """Check if Intel Arc / Data Center GPU (XPU) is available."""
    if torch is None:
        return False
    try:
        backend = getattr(torch, "xpu", None)
        probe = getattr(backend, "is_available", None)
        return bool(probe and probe())
    except Exception:  # pragma: no cover - defensive against partial builds
        return False


def is_rocm_available() -> bool:
    """Check whether PyTorch is a ROCm/HIP build with a visible AMD GPU."""
    if torch is None:
        return False
    hip_version = getattr(getattr(torch, "version", None), "hip", None)
    if not hip_version:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover - defensive
        return False


def _load_directml() -> Any:
    """Import ``torch_directml`` once; return ``None`` when unavailable."""
    global _DIRECTML_MODULE, _DIRECTML_LOADED
    if _DIRECTML_LOADED:
        return _DIRECTML_MODULE
    _DIRECTML_LOADED = True
    if platform.system() != "Windows":
        _DIRECTML_MODULE = None
        return None
    try:
        import torch_directml  # type: ignore[import-not-found]

        _DIRECTML_MODULE = torch_directml
    except Exception:
        _DIRECTML_MODULE = None
    return _DIRECTML_MODULE


def get_directml_devices() -> List[str]:
    """Return DirectML adapter names (empty when DirectML is unavailable)."""
    dml = _load_directml()
    if dml is None:
        return []
    try:
        count = int(dml.device_count())
    except Exception:
        return []
    names: List[str] = []
    for index in range(count):
        try:
            names.append(str(dml.device_name(index)))
        except Exception:  # pragma: no cover - vendor driver edge case
            names.append(f"DirectML device {index}")
    return names


def is_directml_available() -> bool:
    """Check whether a Windows DirectML GPU is available."""
    return bool(get_directml_devices())


def is_qualcomm_gpu_available() -> bool:
    """Check whether a DirectML adapter looks like a Qualcomm Adreno GPU."""
    markers = ("qualcomm", "adreno", "snapdragon")
    return any(
        any(marker in name.lower() for marker in markers)
        for name in get_directml_devices()
    )


def _directml_error(
    message: str, code: str, requested: str, devices: Optional[List[str]] = None
) -> HardwareDeviceError:
    """Build an actionable DirectML/Qualcomm device error."""
    available = get_directml_devices() if devices is None else devices
    return HardwareDeviceError(
        message,
        code=code,
        details={"requested_device": requested, "directml_devices": available},
        remediation=(
            'Windows DirectML is required for Qualcomm Adreno GPUs. Install it '
            'with `pip install "yolf[directml]"`, update the Adreno driver, '
            "and verify the adapter with `yolf env`. On Windows, "
            "device='qualcomm' selects the first Qualcomm DirectML adapter and "
            "device='dml' selects the first DirectML adapter. See "
            "docs-src/guide/hardware.md for the full accelerator matrix."
        ),
    )


def _resolve_directml_device(device_str: str) -> str:
    """Resolve ``dml``/``qualcomm`` aliases to a ``privateuseone`` torch device."""
    if torch is None:
        raise _directml_error(
            f"DirectML execution was requested (device={device_str!r}), but "
            "PyTorch is not installed.",
            "DIRECTML_NOT_INSTALLED",
            device_str,
            devices=[],
        )
    if _load_directml() is None:
        raise _directml_error(
            f"DirectML execution was requested (device={device_str!r}), but "
            "torch-directml is not installed or this is not Windows.",
            "DIRECTML_NOT_INSTALLED",
            device_str,
            devices=[],
        )
    devices = get_directml_devices()
    if not devices:
        raise _directml_error(
            f"DirectML execution was requested (device={device_str!r}), but no "
            "DirectML adapter is available.",
            "DIRECTML_UNAVAILABLE",
            device_str,
            devices=devices,
        )

    qualcomm_aliases = {"qualcomm", "qualcomm:gpu", "adreno", "snapdragon"}
    if device_str in qualcomm_aliases:
        for index, name in enumerate(devices):
            lowered = name.lower()
            if any(marker in lowered for marker in ("qualcomm", "adreno", "snapdragon")):
                return f"privateuseone:{index}"
        raise _directml_error(
            "A Qualcomm Adreno GPU was requested, but no Qualcomm DirectML "
            f"adapter is visible (found: {', '.join(devices)}).",
            "QUALCOMM_GPU_UNAVAILABLE",
            device_str,
            devices=devices,
        )

    if device_str.startswith("privateuseone"):
        try:
            index = int(device_str.split(":", 1)[1]) if ":" in device_str else 0
        except (TypeError, ValueError):
            index = 0
        if index < 0 or index >= len(devices):
            raise _directml_error(
                f"DirectML device index {index} is not available (found "
                f"{len(devices)} adapter(s)).",
                "DIRECTML_UNAVAILABLE",
                device_str,
                devices=devices,
            )
        return f"privateuseone:{index}"

    return "privateuseone:0"


def to_torch_device(device: str) -> Optional[torch.device]:
    """Convert a YOLF device string to a ``torch.device`` when possible.

    ``intel:*`` devices execute through OpenVINO rather than PyTorch, so they
    return ``None``.  PrivateUseOne (DirectML) and XPU devices are regular
    ``torch.device`` objects and are passed through to model adapters.
    """
    if torch is None or not device:
        return None
    text = str(device)
    if text.startswith("intel:") or text in OPENVINO_DEVICE_ALIASES:
        return None
    try:
        return torch.device(text)
    except (RuntimeError, ValueError):
        return None


def select_device(device: Optional[Union[str, Any]] = None) -> str:
    """Select an execution device with explicit fallbacks.

    Priority when ``device`` is None: CUDA/ROCm -> MPS -> XPU -> OpenVINO GPU
    -> DirectML (Qualcomm/other Windows GPUs) -> CPU.  Explicit OpenVINO
    requests resolve to ``intel:gpu`` or ``intel:cpu``; ``rocm`` and
    ``qualcomm``/``dml`` fail with an actionable error instead of silently
    running on CPU.  If torch is not installed every non-OpenVINO,
    non-DirectML request resolves to ``"cpu"``.
    """
    if device is not None:
        device_str = str(device).lower().strip()
        if device_str in ("", "auto", "none"):
            device = None
        else:
            if device_str in OPENVINO_DEVICE_ALIASES:
                return _resolve_openvino_device(device_str)

            if device_str in ROCM_DEVICE_ALIASES:
                if not is_rocm_available():
                    raise HardwareDeviceError(
                        "AMD ROCm execution was requested, but this PyTorch build "
                        "has no visible ROCm GPU.",
                        code="ROCM_UNAVAILABLE",
                        details={
                            "requested_device": device_str,
                            "torch_version": getattr(torch, "__version__", None),
                            "hip_version": getattr(
                                getattr(torch, "version", None), "hip", None
                            ),
                        },
                        remediation=(
                            "Install a ROCm-enabled PyTorch build from "
                            "https://pytorch.org/get-started/locally/ (ROCm wheels "
                            "use the cuda API, so device='cuda' also works), then "
                            "verify with `yolf env` and `rocminfo`."
                        ),
                    )
                return "cuda:0"

            if (
                device_str in DIRECTML_DEVICE_ALIASES
                or device_str.startswith("privateuseone:")
            ):
                return _resolve_directml_device(device_str)

            if torch is None:
                known_torch_prefixes = ("cpu", "cuda", "mps", "xpu")
                if not any(
                    device_str == p or device_str.startswith(f"{p}:")
                    for p in known_torch_prefixes
                ):
                    raise HardwareDeviceError(
                        f"Unrecognized or unsupported execution device {device!r}.",
                        code="INVALID_DEVICE",
                        details={"requested_device": str(device)},
                        remediation=(
                            "Use a supported device such as 'cpu', 'cuda', 'cuda:0', "
                            "'mps', 'xpu', 'rocm', 'intel:cpu', 'intel:gpu', 'intel:npu', "
                            "'openvino', 'dml', or 'qualcomm', or omit device for automatic "
                            "selection. Run `yolf env` to inspect available accelerators."
                        ),
                    )
                if device_str not in ("cpu", ""):
                    logger.warning(
                        "PyTorch is not installed; ignoring device=%r and using CPU. "
                        'Install detection dependencies with: pip install "yolf[detect]"',
                        device,
                    )
                return "cpu"

            if device_str == "cpu":
                return "cpu"

            if device_str.startswith("cuda"):
                if torch.cuda.is_available():
                    return device_str if ":" in device_str else "cuda:0"
                logger.warning("CUDA requested but not available. Falling back.")
                if is_mps_available():
                    return "mps"
                return "cpu"

            if device_str == "mps":
                if is_mps_available():
                    return "mps"
                logger.warning("Apple Silicon MPS requested but not available. Falling back to CPU.")
                return "cpu"

            if device_str.startswith("xpu"):
                if is_xpu_available():
                    return device_str if ":" in device_str else "xpu:0"
                logger.warning("Intel XPU requested but not available. Falling back to CPU.")
                return "cpu"

            try:
                _ = torch.device(device_str)
                return device_str
            except Exception as exc:
                raise HardwareDeviceError(
                    f"Unrecognized or unsupported execution device {device!r}.",
                    code="INVALID_DEVICE",
                    details={"requested_device": str(device)},
                    remediation=(
                        "Use a supported device such as 'cpu', 'cuda', 'cuda:0', "
                        "'mps', 'xpu', 'rocm', 'intel:cpu', 'intel:gpu', 'intel:npu', "
                        "'openvino', 'dml', or 'qualcomm', or omit device for automatic "
                        "selection. Run `yolf env` to inspect available accelerators."
                    ),
                ) from exc

    if torch is None:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda:0"
    if is_mps_available():
        return "mps"
    if is_xpu_available():
        return "xpu:0"
    if is_openvino_gpu_available():
        return "intel:gpu"
    if is_directml_available():
        return "privateuseone:0"
    return "cpu"


def get_default_device() -> str:
    """Backward-compatible default device getter."""
    return select_device(None)


DEFAULT_DEVICE = get_default_device()


def get_device_info() -> Dict[str, Any]:
    """Collect system hardware and acceleration status.

    Always returns a JSON-serializable mapping, including when torch is absent.
    """
    from yolf.common.backends import backend_diagnostics

    inference_backends = backend_diagnostics()
    if torch is None:
        openvino_devices = get_openvino_devices()
        openvino_gpu_avail = any(
            device == "GPU" or device.startswith("GPU.")
            for device in openvino_devices
        )
        return {
            "torch_installed": False,
            "accelerator": "cpu",
            "active_device": "cpu",
            "device_name": "CPU",
            "cuda_available": False,
            "cuda_version": None,
            "cuda_device_count": 0,
            "rocm_available": False,
            "rocm_version": None,
            "mps_available": False,
            "xpu_available": False,
            "xpu_device_count": 0,
            "directml_available": False,
            "directml_devices": [],
            "qualcomm_gpu_available": False,
            "openvino_available": is_openvino_available(),
            "openvino_gpu_available": openvino_gpu_avail,
            "openvino_devices": openvino_devices,
            "torch_version": None,
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "python_version": platform.python_version(),
            "cpu_threads": os.cpu_count() or 1,
            "bf16_supported": False,
            "inference_backends": inference_backends,
        }

    cuda_backend = getattr(torch, "cuda", None)
    cuda_is_available = getattr(cuda_backend, "is_available", None)
    cuda_avail = bool(cuda_is_available and cuda_is_available())
    rocm_avail = is_rocm_available()
    mps_avail = is_mps_available()
    xpu_avail = is_xpu_available()
    directml_devices = get_directml_devices()
    directml_avail = bool(directml_devices)
    qualcomm_avail = is_qualcomm_gpu_available()
    openvino_devices = get_openvino_devices()
    openvino_avail = bool(openvino_devices) or is_openvino_available()
    openvino_gpu_avail = any(
        device == "GPU" or device.startswith("GPU.") for device in openvino_devices
    )

    active_dev = select_device(None)
    dev_name = "CPU"
    if cuda_avail:
        try:
            dev_name = torch.cuda.get_device_name(0)
        except Exception:
            dev_name = "AMD ROCm GPU" if rocm_avail else "NVIDIA CUDA GPU"
    elif mps_avail:
        dev_name = f"Apple Silicon ({platform.processor() or 'Metal'})"
    elif xpu_avail:
        try:
            dev_name = torch.xpu.get_device_name(0)
        except Exception:
            dev_name = "Intel XPU"
    elif openvino_gpu_avail:
        dev_name = "Intel OpenVINO GPU"
    elif directml_avail:
        dev_name = directml_devices[0]

    if active_dev.startswith("cuda"):
        accelerator = "rocm" if rocm_avail else "cuda"
    elif active_dev == "mps":
        accelerator = "mps"
    elif active_dev.startswith("xpu"):
        accelerator = "xpu"
    elif active_dev.startswith("intel:"):
        accelerator = "openvino"
    elif active_dev.startswith("privateuseone"):
        accelerator = "directml"
    else:
        accelerator = "cpu"

    info: Dict[str, Any] = {
        "torch_installed": True,
        "accelerator": accelerator,
        "active_device": active_dev,
        "device_name": dev_name,
        "cuda_available": cuda_avail,
        "cuda_version": torch.version.cuda if cuda_avail and not rocm_avail else None,
        "cuda_device_count": (
            cuda_backend.device_count()
            if cuda_avail and callable(getattr(cuda_backend, "device_count", None))
            else 0
        ),
        "rocm_available": rocm_avail,
        "rocm_version": getattr(getattr(torch, "version", None), "hip", None),
        "mps_available": mps_avail,
        "xpu_available": xpu_avail,
        "xpu_device_count": (
            torch.xpu.device_count()
            if xpu_avail and hasattr(torch.xpu, "device_count")
            else 0
        ),
        "directml_available": directml_avail,
        "directml_devices": directml_devices,
        "qualcomm_gpu_available": qualcomm_avail,
        "openvino_available": openvino_avail,
        "openvino_gpu_available": openvino_gpu_avail,
        "openvino_devices": openvino_devices,
        "torch_version": torch.__version__,
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python_version": platform.python_version(),
        "cpu_threads": (
            torch.get_num_threads()
            if callable(getattr(torch, "get_num_threads", None))
            else (os.cpu_count() or 1)
        ),
        "bf16_supported": bool(
            cuda_avail
            and hasattr(torch.cuda, "is_bf16_supported")
            and torch.cuda.is_bf16_supported()
        ),
        "inference_backends": inference_backends,
    }

    if cuda_avail:
        try:
            mem_free, mem_total = torch.cuda.mem_get_info(0)
            info["cuda_memory_total_gb"] = round(mem_total / (1024 ** 3), 2)
            info["cuda_memory_free_gb"] = round(mem_free / (1024 ** 3), 2)
        except Exception:
            pass

    return info


def print_env_info(as_json: bool = False):
    """Print formatted hardware environment diagnostics."""
    info = get_device_info()
    if as_json:
        print(json.dumps(info, indent=2))
        return

    torch_version = info.get("torch_version") or "not installed (install yolf[detect])"
    print("=" * 60)
    print(" YOLF Execution Environment Diagnostics")
    print("=" * 60)
    print(f"  Active Device:      {info['active_device']} ({info['device_name']})")
    print(f"  Accelerator:        {info['accelerator']}")
    print(f"  Operating System:   {info['os']}")
    print(f"  Python Version:     {info['python_version']}")
    print(f"  PyTorch Version:    {torch_version}")
    print(f"  CPU Threads:        {info['cpu_threads']}")
    print(f"  CUDA Available:     {info['cuda_available']} (version: {info['cuda_version']})")
    print(f"  ROCm Available:     {info['rocm_available']} (version: {info['rocm_version']})")
    print(f"  Apple MPS:          {info['mps_available']}")
    print(f"  Intel XPU:          {info['xpu_available']}")
    ov_devices = ", ".join(info.get("openvino_devices") or []) or "no devices"
    print(f"  OpenVINO Runtime:   {info['openvino_available']} ({ov_devices})")
    print(f"  OpenVINO GPU:       {info['openvino_gpu_available']}")
    dml_devices = ", ".join(info.get("directml_devices") or []) or "no devices"
    print(f"  DirectML:           {info['directml_available']} ({dml_devices})")
    print(f"  Qualcomm GPU:       {info['qualcomm_gpu_available']}")
    backends = info.get("inference_backends", {})
    ort = backends.get("onnxruntime", {})
    ort_providers = ", ".join(ort.get("providers") or []) or "none"
    print(
        f"  ONNX Runtime:       {ort.get('available')} "
        f"(version: {ort.get('version')}; providers: {ort_providers})"
    )
    tensorrt = backends.get("tensorrt", {})
    print(
        f"  TensorRT Runtime:   {tensorrt.get('available')} "
        f"(version: {tensorrt.get('version')})"
    )
    rknn = backends.get("rknn", {})
    print(
        f"  RKNN Lite:          {rknn.get('available')} "
        f"(version: {rknn.get('version')})"
    )
    print(f"  BF16 Supported:     {info['bf16_supported']}")
    if "cuda_memory_total_gb" in info:
        print(
            f"  CUDA Memory:        {info['cuda_memory_free_gb']} GB free / "
            f"{info['cuda_memory_total_gb']} GB total"
        )
    print("=" * 60)
