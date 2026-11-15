---
title: "Edge deployment"
description: "Plan and verify YOLF on NVIDIA Jetson, Intel OpenVINO, ONNX Runtime execution providers, Rockchip RK3588 NPUs, Qualcomm, CoreML, and DirectML. Only CPU and OpenVINO CPU are verified today."
---

# Edge deployment

!!! warning "Only CPU and OpenVINO CPU are verified"
    This page describes planned and under review and testing edge paths. Their
    routing and unit tests exist, but they have not passed a real-hardware
    smoke check here. See [Backend validation](backend-validation.md) before
    treating any row as production support. If you run one, please open a
    [Backend Validation Report](https://github.com/auraflaa/yolf/issues/new?template=backend_validation.yml);
    a passing run can be promoted to Verified.

YOLF's adaptive tiling, coordinate mapping, and Centrality NMS stay in
hardware-independent NumPy/Python code. Only the detector runtime changes.
That keeps the same YOLF variant, thresholds, and manifests usable across a
workstation and an edge board.

## Backend matrix

| Runtime | Model | `backend` | Provider or device | Status |
|---|---|---|---|---|
| PyTorch / Ultralytics | `.pt`, `.onnx`, `.engine`, OpenVINO IR | `ultralytics` or `auto` | `cuda`, `cpu`, `xpu` | CPU verified; accelerators under review and testing |
| ONNX Runtime | `.onnx`, `.ort` | `onnxruntime` | `cpu`, `cuda`, `tensorrt`, `openvino`, `dml`, `coreml`, `qnn`, `rocm` | Under review and testing |
| TensorRT | `.engine`, `.plan` | `tensorrt` | `cuda` | Under review and testing |
| OpenVINO | IR directory | `openvino` | `intel:gpu`, `intel:cpu` | CPU verified; GPU under review and testing |
| RKNN | `.rknn` | `rknn` | RK3588/RK3588S NPU | Under review and testing |
| CoreML | `.onnx` | `coreml` or `onnxruntime` | `coreml` provider | Under review and testing |
| DirectML | `.onnx` | `directml` or `onnxruntime` | `dml` provider | Under review and testing |
| Qualcomm QNN | `.onnx` | `qnn` or `onnxruntime` | `qnn` provider | Under review and testing |

`backend="auto"` selects ONNX Runtime for `.onnx` files when ONNX Runtime is
installed, TensorRT for `.engine`/`.plan`, OpenVINO for IR directories, RKNN
for `.rknn`, and Ultralytics for `.pt` checkpoints.

## Device priorities

These are validation priorities, not support claims. Each target is promoted
only after its smoke check passes.

1. **NVIDIA Jetson Orin Nano Super 8GB.** The best first edge target: Ampere
   GPU, CUDA and TensorRT in JetPack, and enough memory for a small detector
   plus several 320 px zoom patches. Expect the highest throughput per watt
   with a FP16 TensorRT engine and a batch size matched to YOLF's patch
   schedule.
2. **Jetson Orin NX and AGX Orin.** Same software path with more GPU and
   memory headroom for larger detectors, higher input resolutions, or more
   concurrent streams.
3. **Jetson Thor.** The Blackwell-generation path for high-performance
   robotics. Use the same TensorRT engine workflow once JetPack support for
   your board is available.
4. **Intel NUC, Arc, and integrated graphics.** Use OpenVINO IR through
   `device="intel:gpu"` or ONNX Runtime's OpenVINO execution provider.
5. **Rockchip RK3588/RK3588S.** Use the RKNN runtime for the 6 TOPS NPU.
   Export the model on a host with `rknn-toolkit2`, then run only the
   lightweight `rknn-toolkit-lite2` runtime on the board.
6. **Qualcomm, Apple, and Windows DX12.** Use the matching ONNX Runtime
   execution provider (`qnn`, `coreml`, or `dml`) when your ONNX Runtime
   build includes it.

Vendor TOPS figures are peak numbers. YOLF may run four or more patches for a
single high-resolution image, so report **patches per second**, **processed
pixels per second**, and end-to-end latency at a fixed `max_patch` rather than
comparing headline TOPS.

## Installation

### x86 CPU or CUDA

```bash
pip install "yolf[onnx]"
# For CUDA/TensorRT execution providers, install the NVIDIA ONNX Runtime
# build that matches your CUDA and cuDNN versions.
pip install onnxruntime-gpu
# For Ultralytics .pt checkpoints or .engine loading through Ultralytics:
pip install "yolf[detect]"
```

### NVIDIA Jetson

JetPack supplies CUDA, cuDNN, and TensorRT. Install a Jetson-compatible
PyTorch wheel from NVIDIA, then install YOLF with the required extra:

```bash
# ONNX Runtime edge path
pip install "yolf[onnx]"

# Ultralytics .pt or TensorRT .engine loading path
pip install "yolf[detect]"
```

For ONNX Runtime on Jetson, use NVIDIA's `onnxruntime-gpu` wheel or build ONNX
Runtime with the TensorRT execution provider. If your board's package index has
no ONNX Runtime wheel, install the NVIDIA runtime first and then install YOLF
with `pip install yolf`; YOLF imports the runtime only when the backend is
requested. If that build is unavailable, use a serialized TensorRT engine
instead; it is the recommended production path on Jetson.

### Intel OpenVINO

```bash
pip install "yolf[openvino]"
```

### Rockchip RK3588/RK3588S

Install `rknn-toolkit2` on the export host and `rknn-toolkit-lite2` on the
board. Rockchip distributes these packages outside PyPI for most releases.
YOLF imports `rknnlite.api.RKNNLite` only when `backend="rknn"` is requested.

### Apple CoreML, Qualcomm QNN, Windows DirectML

```bash
# macOS
pip install onnxruntime

# Windows DirectML
pip install onnxruntime-directml

# Qualcomm QNN
pip install onnxruntime-qnn
```

Execution-provider availability is a property of the installed ONNX Runtime
build. Check it before deploying:

```bash
yolf env
yolf env --json
```

## Export the detector

Export once on a machine with the target toolchain, then copy the artifact to
the device.

```bash
# Portable ONNX
yolo export model=yolov8s.pt format=onnx imgsz=640 opset=12 simplify=True

# TensorRT FP16 engine (build on the target Jetson or a matching GPU)
yolo export model=yolov8s.pt format=engine imgsz=640 half=True device=0

# OpenVINO IR
yolo export model=yolov8s.pt format=openvino imgsz=640

# Rockchip RKNN (export host needs rknn-toolkit2)
yolo export model=yolov8s.pt format=rknn name=rk3588 imgsz=640
```

A TensorRT engine is specific to the TensorRT version, GPU architecture, and
usually the JetPack release. Rebuild it after upgrading JetPack or moving to a
different Jetson model. Keep the engine out of source control.

## Run YOLF

```python
from yolf import YOLF

# Jetson: serialized TensorRT engine
detector = YOLF(
    model="weights/yolov8s.engine",
    backend="tensorrt",
    device="cuda",
    variant="s",
)

# Portable ONNX Runtime on Jetson CUDA
detector = YOLF(
    model="weights/yolov8s.onnx",
    backend="onnxruntime",
    provider="cuda",
    variant="s",
)

# Intel OpenVINO GPU
detector = YOLF(
    model="weights/yolov8s_openvino_model",
    backend="openvino",
    device="intel:gpu",
    variant="base",
)

# Rockchip RK3588 NPU
detector = YOLF(
    model="weights/yolov8s-rk3588.rknn",
    backend="rknn",
    variant="s",
)

result = detector.predict("aerial.jpg")
```

The CLI exposes the same options:

```bash
yolf predict aerial.jpg --model weights/yolov8s.engine \
  --backend tensorrt --device cuda --variant s

yolf predict aerial.jpg --model weights/yolov8s.onnx \
  --backend onnxruntime --provider cuda --variant s
```

## ONNX Runtime execution providers

| Provider | Alias | Notes |
|---|---|---|
| `CPUExecutionProvider` | `cpu` | Widely available; use as a correctness baseline |
| `CUDAExecutionProvider` | `cuda` | NVIDIA GPU; requires an ONNX Runtime GPU build |
| `TensorrtExecutionProvider` | `tensorrt` | Builds TensorRT engines from ONNX; enable the engine cache |
| `OpenVINOExecutionProvider` | `openvino` | Intel CPU/GPU; set `device_type` to `GPU` or `CPU` |
| `DmlExecutionProvider` | `dml` | Windows DirectML |
| `CoreMLExecutionProvider` | `coreml` | Apple Neural Engine / GPU |
| `QNNExecutionProvider` | `qnn` | Qualcomm Hexagon; provider options are platform-specific |
| `ROCMExecutionProvider` | `rocm` | AMD GPUs with a ROCm ONNX Runtime build |

YOLF fails fast when an explicitly requested provider is unavailable. Use
`provider="cpu"` only as a diagnostic fallback, not as a silent production
default. Provider-specific options can be passed through:

```python
detector = YOLF(
    model="weights/yolov8s.onnx",
    backend="onnxruntime",
    provider="tensorrt",
    backend_options={
        "provider_options": {
            "trt_fp16_enable": True,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": "./trt_cache",
        }
    },
)
```

## Benchmark on the device

Record the backend and provider in the same run as the latency and accuracy:

```bash
python -m benchmarks run \
  --dataset visdrone \
  --data-dir /datasets/VisDrone2019-DET-val \
  --variant s \
  --model weights/yolov8s.engine \
  --backend tensorrt \
  --device cuda \
  --warmup 10 \
  --sample-size 200 \
  --status development
```

Use a warmup pass and report steady-state latency. TensorRT and OpenVINO can
spend seconds compiling or selecting kernels on the first inference, and
ONNX Runtime may build a TensorRT engine on first use. Those costs are real
deployment costs, but they are not the steady-state frame budget.

## Operational notes

- Match the exported input size to the patch size. Coverage-grid tiles are
  `grid_size` pixels and zoom crops are `target_tile_size` pixels; the
  discovery/base pass is letterboxed to the detector input size (640 px by
  default). A 640 px export is the general-purpose default.
- FP16 is the usual Jetson production choice. INT8 needs a calibration set
  that reflects the deployment imagery and should be validated against FP16
  on the same manifest.
- Batch size in the exported model is a hard limit. Dynamic-batch ONNX models
  let YOLF group patches more efficiently; fixed-batch engines are simpler and
  often faster for a fixed patch schedule. Ultralytics-managed exported models
  are called one image at a time because they are commonly static batch 1.
- Keep `max_patch` and `max_targets` inside the memory budget of the board.
  The detector is only part of the cost: several 320 px patches and their
  feature maps must fit at the same time.
- OpenVINO CPU is selected explicitly with `device="intel:cpu"`. Auto
  selection uses the OpenVINO GPU when present and otherwise PyTorch CPU.

## Limitations

- The RKNN adapter expects the standard single-output YOLO export produced by
  Ultralytics. Split-head RKNN exports need a custom adapter.
- QNN provider options depend on the Qualcomm SDK and target SoC; they are
  passed through rather than guessed.
- A TensorRT engine cannot be moved between incompatible JetPack or GPU
  generations.
- ONNX Runtime execution providers are compiled into the wheel. Installing
  `onnxruntime` does not add CUDA, TensorRT, DirectML, CoreML, or QNN support.

## Further reading

- [Ultralytics TensorRT export](https://docs.ultralytics.com/integrations/tensorrt)
- [Ultralytics Jetson deployment](https://docs.ultralytics.com/guides/deepstream-nvidia-jetson)
- [ONNX Runtime execution providers](https://onnxruntime.ai/docs/execution-providers/)
- [Rockchip RKNN Toolkit2](https://github.com/rockchip-linux/rknn-toolkit2)
- [OpenVINO documentation](https://docs.openvino.ai)
- [NVIDIA Jetson Orin](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/)
