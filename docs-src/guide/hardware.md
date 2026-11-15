---
title: "Hardware acceleration"
description: "Device routing and verification status for NVIDIA CUDA, AMD ROCm, Apple MPS, Intel XPU, Intel OpenVINO, DirectML, ONNX Runtime, TensorRT, Rockchip RKNN, and CPU. Only CPU and OpenVINO CPU are verified today."
---

# Hardware Acceleration & GPU Compatibility

!!! warning "Only CPU and OpenVINO CPU are verified"
    The CUDA, ROCm, MPS, XPU, DirectML, and OpenVINO GPU rows below are
    **under review and testing**. Their routing and unit tests exist, but they have
    not passed a real-hardware smoke check here. See
    [Backend validation](backend-validation.md) for the current status and the
    check used to promote a row. If you run one of these targets, please open a
    [Backend Validation Report](https://github.com/auraflaa/yolf/issues/new?template=backend_validation.yml);
    a passing run can be promoted to Verified.

YOLF selects an execution backend from the installed runtimes and the requested
device string.

| Hardware Platform | Backend | Device strings | Status | Notes |
|---|---|---|---|---|
| **Universal fallback** | Multi-threaded CPU | `cpu` | **Verified** | Always available |
| **Intel GPU / CPU** | OpenVINO | `openvino`, `intel:gpu`, `intel:cpu`, `openvino:cpu` | **CPU verified**; GPU under review and testing | Ultralytics checkpoints only; exports IR on first use |
| **NVIDIA RTX / A100 / H100** | CUDA | `cuda`, `cuda:0`, `cuda:1` | Under review and testing | CUDA PyTorch build |
| **AMD Radeon / Instinct** | ROCm / HIP | `rocm`, `hip`, `amd`, `cuda` | Under review and testing | ROCm exposes the CUDA API; `rocm` fails fast when no HIP device is visible |
| **Apple Silicon (M1–M4)** | Metal Performance Shaders | `mps` | Under review and testing | MPS-enabled PyTorch build |
| **Intel Arc / Data Center GPU** | Intel XPU | `xpu`, `xpu:0` | Under review and testing | XPU-enabled PyTorch build |
| **Qualcomm Adreno / other DX12 GPU** | Windows DirectML | `qualcomm`, `dml`, `directml`, `adreno`, `privateuseone:0` | Under review and testing | Windows + `torch-directml`; `qualcomm` selects the matching adapter |

Auto-selection order: CUDA/ROCm → MPS → XPU → OpenVINO GPU → DirectML → CPU.
Auto-selection is best-effort routing, not a validation claim. For a verified
path, pin `device="cpu"` or `device="intel:cpu"` explicitly.

## Fallback behaviour

These rules describe routing; they do not promote a row under review and testing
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
CoreML, QNN, DirectML, export commands, and benchmarking guidance.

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
pip install "yolf[directml]"
```

Exact wheel URLs depend on your driver and PyTorch release. Use the selector at
<https://pytorch.org/get-started/locally/>.

## Execution notes

- **Intel XPU (under review and testing):** the detector forward pass runs on the GPU.
  NMS runs on the CPU because some Level Zero drivers raise a spurious
  out-of-resources error on the non-contiguous box slice Ultralytics uses
  there. On integrated Arc GPUs, small tile batches can be slower on XPU than
  on CPU; benchmark before choosing, and pass `device="cpu"` when CPU wins.
- **OpenVINO:** OpenVINO CPU is verified. OpenVINO GPU is under review and testing.
  Both execute Ultralytics IR exports. The first inference after loading can
  include kernel compilation, so benchmark steady-state latency only after a
  warmup run. On Intel iGPUs, OpenVINO GPU may be faster than CPU, but measure
  it on your host before relying on it.
