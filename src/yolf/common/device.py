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
    {"openvino", "openvino:auto", "openvino:cpu", "openvino:gpu", "intel:cpu", "intel:gpu"}
)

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
            "'cpu' for plain PyTorch CPU. See docs/api.md "
            "(Hardware Acceleration & Device Matrix) and "
            "docs/troubleshooting.md (OpenVINO export failed)."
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

    return "intel:cpu"


def is_mps_available() -> bool:
    """Check if Apple Silicon Metal Performance Shaders (MPS) is available."""
    if torch is None:
        return False
    return bool(
        getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
    )


def is_xpu_available() -> bool:
    """Check if Intel Arc / Data Center GPU (XPU) is available."""
    if torch is None:
        return False
    return bool(hasattr(torch, "xpu") and torch.xpu.is_available())


def select_device(device: Optional[Union[str, Any]] = None) -> str:
    """Select an execution device with explicit fallbacks.

    Priority when ``device`` is None: CUDA/ROCm -> MPS -> XPU -> OpenVINO GPU
    -> CPU.  Explicit OpenVINO requests resolve to ``intel:gpu`` or
    ``intel:cpu``; they never silently fall back to PyTorch CPU.  If torch is
    not installed every non-OpenVINO request resolves to ``"cpu"``.
    """
    if device is not None:
        device_str = str(device).lower().strip()

        if device_str in OPENVINO_DEVICE_ALIASES:
            return _resolve_openvino_device(device_str)

        if torch is None:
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
        except Exception:
            logger.warning("Unrecognized device %r. Falling back to CPU.", device)
            return "cpu"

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
    return "cpu"


def get_default_device() -> str:
    """Backward-compatible default device getter."""
    return select_device(None)


DEFAULT_DEVICE = get_default_device()


def get_device_info() -> Dict[str, Any]:
    """Collect system hardware and acceleration status.

    Always returns a JSON-serializable mapping, including when torch is absent.
    """
    if torch is None:
        openvino_devices = get_openvino_devices()
        openvino_gpu_avail = any(
            device == "GPU" or device.startswith("GPU.")
            for device in openvino_devices
        )
        return {
            "torch_installed": False,
            "active_device": "cpu",
            "device_name": "CPU",
            "cuda_available": False,
            "cuda_version": None,
            "cuda_device_count": 0,
            "mps_available": False,
            "xpu_available": False,
            "openvino_available": is_openvino_available(),
            "openvino_gpu_available": openvino_gpu_avail,
            "openvino_devices": openvino_devices,
            "torch_version": None,
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "python_version": platform.python_version(),
            "cpu_threads": os.cpu_count() or 1,
            "bf16_supported": False,
        }

    cuda_avail = torch.cuda.is_available()
    mps_avail = is_mps_available()
    xpu_avail = is_xpu_available()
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
            dev_name = "NVIDIA / ROCm GPU"
    elif mps_avail:
        dev_name = f"Apple Silicon ({platform.processor() or 'Metal'})"
    elif xpu_avail:
        try:
            dev_name = torch.xpu.get_device_name(0)
        except Exception:
            dev_name = "Intel XPU"
    elif openvino_gpu_avail:
        dev_name = "Intel OpenVINO GPU"

    info: Dict[str, Any] = {
        "torch_installed": True,
        "active_device": active_dev,
        "device_name": dev_name,
        "cuda_available": cuda_avail,
        "cuda_version": torch.version.cuda if cuda_avail else None,
        "cuda_device_count": torch.cuda.device_count() if cuda_avail else 0,
        "mps_available": mps_avail,
        "xpu_available": xpu_avail,
        "openvino_available": openvino_avail,
        "openvino_gpu_available": openvino_gpu_avail,
        "openvino_devices": openvino_devices,
        "torch_version": torch.__version__,
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python_version": platform.python_version(),
        "cpu_threads": torch.get_num_threads(),
        "bf16_supported": bool(
            cuda_avail
            and hasattr(torch.cuda, "is_bf16_supported")
            and torch.cuda.is_bf16_supported()
        ),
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
    print(f"  Operating System:   {info['os']}")
    print(f"  Python Version:     {info['python_version']}")
    print(f"  PyTorch Version:    {torch_version}")
    print(f"  CPU Threads:        {info['cpu_threads']}")
    print(f"  CUDA Available:     {info['cuda_available']} (version: {info['cuda_version']})")
    print(f"  Apple MPS:          {info['mps_available']}")
    ov_devices = ", ".join(info.get("openvino_devices") or []) or "no devices"
    print(f"  Intel XPU:          {info['xpu_available']}")
    print(f"  OpenVINO Runtime:   {info['openvino_available']} ({ov_devices})")
    print(f"  OpenVINO GPU:       {info['openvino_gpu_available']}")
    print(f"  BF16 Supported:     {info['bf16_supported']}")
    if "cuda_memory_total_gb" in info:
        print(
            f"  CUDA Memory:        {info['cuda_memory_free_gb']} GB free / "
            f"{info['cuda_memory_total_gb']} GB total"
        )
    print("=" * 60)
