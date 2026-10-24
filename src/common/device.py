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
Hardware and Device Management
==============================
Provides unified hardware acceleration detection across NVIDIA CUDA, AMD ROCm,
Apple Silicon MPS, Intel XPU, Intel OpenVINO, and CPU fallbacks.
"""

import os
import sys
import platform
import logging
import json
from typing import Optional, Union, Dict, Any
import torch

logger = logging.getLogger("yolf.device")

# Monkeypatch OpenVINO structure for backward compatibility if present
try:
    import openvino as ov
    sys.modules['openvino.runtime'] = ov
    ov.runtime = ov
except Exception:
    pass


def is_openvino_gpu_available() -> bool:
    """Check if Intel OpenVINO GPU plugin is available."""
    try:
        import openvino as ov
        core = ov.Core()
        return "GPU" in core.available_devices
    except Exception:
        return False


def is_mps_available() -> bool:
    """Check if Apple Silicon Metal Performance Shaders (MPS) is available."""
    return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())


def is_xpu_available() -> bool:
    """Check if Intel Arc / Data Center GPU (XPU) is available."""
    return bool(hasattr(torch, "xpu") and torch.xpu.is_available())


def select_device(device: Optional[Union[str, torch.device]] = None) -> str:
    """
    Select execution device with graceful fallbacks.

    Priority if device is None:
        1. NVIDIA CUDA or AMD ROCm (cuda:0)
        2. Apple Silicon MPS (mps)
        3. Intel XPU (xpu:0)
        4. Intel OpenVINO GPU (intel:gpu)
        5. CPU fallback (cpu)

    Args:
        device: Device request ('cuda', 'cuda:0', 'mps', 'xpu', 'intel:gpu', 'cpu', None).

    Returns:
        Canonical device string identifier.
    """
    if device is not None:
        if isinstance(device, torch.device):
            device_str = str(device)
        else:
            device_str = str(device).lower().strip()

        # User explicitly requested CPU
        if device_str == "cpu":
            return "cpu"

        # User requested CUDA or ROCm
        if device_str.startswith("cuda"):
            if torch.cuda.is_available():
                return device_str if ":" in device_str else "cuda:0"
            logger.warning("CUDA requested but not available. Falling back.")
            if is_mps_available():
                return "mps"
            return "cpu"

        # User requested Apple Silicon MPS
        if device_str == "mps":
            if is_mps_available():
                return "mps"
            logger.warning("Apple Silicon MPS requested but not available. Falling back to CPU.")
            return "cpu"

        # User requested Intel XPU
        if device_str.startswith("xpu"):
            if is_xpu_available():
                return device_str if ":" in device_str else "xpu:0"
            logger.warning("Intel XPU requested but not available. Falling back to CPU.")
            return "cpu"

        # User requested OpenVINO GPU
        if device_str in ("intel:gpu", "openvino"):
            if is_openvino_gpu_available():
                return "intel:gpu"
            logger.warning("OpenVINO GPU requested but not available. Falling back to CPU.")
            return "cpu"

        # Unknown string, try torch.device parsing or fallback
        try:
            _ = torch.device(device_str)
            return device_str
        except Exception:
            logger.warning(f"Unrecognized device '{device}'. Falling back to CPU.")
            return "cpu"

    # Automatic selection
    if torch.cuda.is_available():
        return "cuda:0"
    elif is_mps_available():
        return "mps"
    elif is_xpu_available():
        return "xpu:0"
    elif is_openvino_gpu_available():
        return "intel:gpu"
    else:
        return "cpu"


def get_default_device() -> str:
    """Backward-compatible default device getter."""
    return select_device(None)


DEFAULT_DEVICE = get_default_device()


def get_device_info() -> Dict[str, Any]:
    """
    Collect system hardware and acceleration status.
    Returns dictionary with device capabilities and platform environment.
    """
    cuda_avail = torch.cuda.is_available()
    mps_avail = is_mps_available()
    xpu_avail = is_xpu_available()
    openvino_avail = is_openvino_gpu_available()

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
    elif openvino_avail:
        dev_name = "Intel OpenVINO GPU"

    info = {
        "active_device": active_dev,
        "device_name": dev_name,
        "cuda_available": cuda_avail,
        "cuda_version": torch.version.cuda if cuda_avail else None,
        "cuda_device_count": torch.cuda.device_count() if cuda_avail else 0,
        "mps_available": mps_avail,
        "xpu_available": xpu_avail,
        "openvino_available": openvino_avail,
        "torch_version": torch.__version__,
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python_version": platform.python_version(),
        "cpu_threads": torch.get_num_threads(),
        "bf16_supported": bool(cuda_avail and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()),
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
    """Print formatted hardware environment diagnostics (similar to synapse-sr --env)."""
    info = get_device_info()
    if as_json:
        print(json.dumps(info, indent=2))
        return

    print("=" * 60)
    print(" YOLF Execution Environment Diagnostics")
    print("=" * 60)
    print(f"  Active Device:      {info['active_device']} ({info['device_name']})")
    print(f"  Operating System:   {info['os']}")
    print(f"  Python Version:     {info['python_version']}")
    print(f"  PyTorch Version:    {info['torch_version']}")
    print(f"  CPU Threads:        {info['cpu_threads']}")
    print(f"  CUDA Available:     {info['cuda_available']} (version: {info['cuda_version']})")
    print(f"  Apple MPS:          {info['mps_available']}")
    print(f"  Intel XPU:          {info['xpu_available']}")
    print(f"  OpenVINO GPU:       {info['openvino_available']}")
    print(f"  BF16 Supported:     {info['bf16_supported']}")
    if "cuda_memory_total_gb" in info:
        print(f"  CUDA Memory:        {info['cuda_memory_free_gb']} GB free / {info['cuda_memory_total_gb']} GB total")
    print("=" * 60)
