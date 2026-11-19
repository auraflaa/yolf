---
title: "Hardware acceleration"
description: "Device routing and support status for NVIDIA CUDA, AMD ROCm, Apple MPS, Intel XPU, Intel OpenVINO, DirectML, ONNX Runtime, TensorRT, Rockchip RKNN, and CPU."
---

# Hardware Acceleration & GPU Compatibility

!!! note "Runtime support"
    CPU, OpenVINO CPU/GPU, Intel XPU, NVIDIA CUDA, ONNX Runtime, and native
    TensorRT are supported. ROCm, Apple MPS, DirectML, Core ML, QNN, and RKNN
    are in preview. See [Runtime support](backend-validation.md).

YOLF selects an execution backend from the installed runtimes and the requested
device string.

| Hardware Platform | Backend | Device strings | Status | Notes |
|---|---|---|---|---|
| **Universal fallback** | Multi-threaded CPU | `cpu` | **Supported** | Always available with PyTorch |
| **Intel GPU / CPU** | OpenVINO | `openvino`, `intel:gpu`, `intel:cpu`, `openvino:cpu` | **Supported** | Maintainer-tested on Intel Arc integrated graphics; exports IR on first use; validate on your host |
| **NVIDIA CUDA GPU** | CUDA | `cuda`, `cuda:0`, `cuda:1` | **Supported** | T4 validated with CUDA 13.0; other NVIDIA GPUs use the same CUDA path, so validate on your device |
| **Intel XPU** | Intel XPU | `xpu`, `xpu:0` | **Supported** | XPU PyTorch build required; maintainer-tested on Arc integrated graphics; validate on your device |
| **AMD Radeon / Instinct** | ROCm / HIP | `rocm`, `hip`, `amd`, `cuda` | Preview | ROCm exposes the CUDA API; `rocm` fails fast when no HIP device is visible |
| **Apple Silicon (M1-M4)** | Metal Performance Shaders | `mps` | Preview | MPS-enabled PyTorch build |
| **Qualcomm Adreno / other DX12 GPU** | Windows DirectML | `qualcomm`, `dml`, `directml`, `adreno`, `privateuseone:0` | Preview | Windows + `torch-directml`; `qualcomm` selects the matching adapter |

Auto-selection order: CUDA/ROCm → MPS → XPU → OpenVINO GPU → DirectML → CPU.
Auto-selection is best-effort routing. Pin the device explicitly when you need a
specific runtime.

## Fallback behaviour

These rules describe routing; they do not promote a preview row
to supported.

- Explicit `cuda`, `mps`, and `xpu` requests warn and fall back when the backend
  is unavailable.
- Explicit `intel:gpu`, `rocm`, `dml`, and `qualcomm` requests fail fast with a
  `HardwareDeviceError` and remediation instead of silently running on CPU.
- `openvino` selects `intel:gpu` when a GPU plugin exists, otherwise
  `intel:cpu`. Auto-selection never chooses OpenVINO CPU because PyTorch CPU is
  the better default.
- Torchvision, Hugging Face, and custom PyTorch adapters reject `intel:*`;
  OpenVINO execution is implemented for Ultralytics checkpoints only.

## Edge runtimes

Device selection is separate from runtime selection. Use `backend=` to choose
the detector runtime and `provider=` for ONNX Runtime execution providers:

| Runtime | Model | Selection |
|---|---|---|
| Ultralytics / PyTorch | `.pt` | `backend="ultralytics"` |
| ONNX Runtime | `.onnx` | `backend="onnxruntime"`, `provider="cuda"` |
| TensorRT engine | `.engine` | `backend="tensorrt"`, `device="cuda"` |
| Intel OpenVINO | IR directory | `backend="openvino"`, `device="intel:gpu"` |
| Rockchip RKNN | `.rknn` | `backend="rknn"` |

See [Edge deployment](edge-deployment.md) for Jetson, OpenVINO, RKNN,
CoreML, QNN, DirectML, and export commands.

## Environment inspection

```bash
yolf env
yolf env --json
```

The report includes `accelerator`, `active_device`, `device_name`,
`cuda_available`, `rocm_available`, `rocm_version`, `mps_available`,
`xpu_available`, `openvino_available`, `openvino_devices`,
`directml_available`, `directml_devices`, `qualcomm_gpu_available`, and
`inference_backends` (ONNX Runtime providers, TensorRT, OpenVINO, and RKNN).

## Installation notes

```bash
# NVIDIA CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# AMD ROCm
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.2

# Intel XPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu

# Apple Silicon / CPU
pip install torch torchvision

# Windows DirectML (Qualcomm Adreno / DX12)
pip install "yolf[detect,directml]"
```

Exact wheel URLs depend on your driver and PyTorch release. Use the selector at
<https://pytorch.org/get-started/locally/>.

Runtime "supported" means the path is implemented and has a maintainer smoke
run on the hardware noted in this table. It is not a universal guarantee;
rerun `scripts/backend_smoke.py` on your model and host before committing.

## Execution notes

- **Intel XPU (supported):** the detector forward pass runs on the GPU.
  NMS runs on the CPU because some Level Zero drivers raise a spurious
  out-of-resources error on the non-contiguous box slice Ultralytics uses
  there. On integrated Arc GPUs, small tile batches can be slower on XPU than
  on CPU; measure before choosing, and pass `device="cpu"` when CPU wins.
- **OpenVINO:** OpenVINO CPU and GPU are supported.
  Both execute Ultralytics IR exports. The first inference after loading can
  include kernel compilation, so measure steady-state latency only after a
  warmup run. On Intel iGPUs, OpenVINO GPU may be faster than CPU, but measure
  it on your host before relying on it.
