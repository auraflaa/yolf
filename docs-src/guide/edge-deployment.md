---
title: "Edge deployment"
description: "Plan YOLF on NVIDIA Jetson, Intel OpenVINO, ONNX Runtime execution providers, Rockchip RK3588 NPUs, Qualcomm, CoreML, and DirectML. CPU, OpenVINO CPU/GPU, Intel XPU, CUDA, ONNX Runtime, and TensorRT are supported; other edge runtimes are in preview."
---

# Edge deployment

!!! note "Runtime support"
    CPU, OpenVINO CPU/GPU, Intel XPU, NVIDIA CUDA, ONNX Runtime, and native
    TensorRT are supported. ROCm, Apple MPS, Windows DirectML, Core ML,
    Qualcomm QNN, and Rockchip RKNN are in preview. See
    [Runtime support](backend-validation.md).

YOLF's adaptive tiling, coordinate mapping, and global fusion stay in
hardware-independent NumPy/Python code. Only the detector runtime changes.
That keeps the same YOLF variant, thresholds, and manifests usable across a
workstation and an edge board.

## Backend matrix

| Runtime | Model | `backend` | Provider or device | Status |
|---|---|---|---|---|
| PyTorch / Ultralytics | `.pt`, `.onnx`, `.engine`, OpenVINO IR | `ultralytics` or `auto` | `cuda`, `cpu`, `xpu` | **Supported** (CUDA/XPU validated) |
| ONNX Runtime | `.onnx`, `.ort` | `onnxruntime` | `cpu`, `cuda`, `tensorrt`, `openvino`, `dml`, `coreml`, `qnn`, `rocm` | **Supported** for CPU/CUDA/TensorRT; other providers preview |
| TensorRT | `.engine`, `.plan` | `tensorrt` | `cuda` | **Supported** |
| OpenVINO | IR directory | `openvino` | `intel:gpu`, `intel:cpu` | **Supported** for CPU/GPU |
| RKNN | `.rknn` | `rknn` | RK3588/RK3588S NPU | Preview |
| LiteRT / TFLite | `.tflite` | `tflite` / `litert` / `edgetpu` | `cpu`, `edgetpu` (Coral TPU) | Preview |
| NCNN | `.param` + `.bin` / `*_ncnn_model/` | `ncnn` | `cpu` (ARM NEON), `vulkan` | Preview |
| CoreML | `.onnx` | `coreml` or `onnxruntime` | `coreml` provider | Preview |
| DirectML | `.onnx` | `directml` or `onnxruntime` | `dml` provider | Preview |
| Qualcomm QNN | `.onnx` | `qnn` or `onnxruntime` | `qnn` provider | Preview |

`backend="auto"` selects ONNX Runtime for `.onnx` files when ONNX Runtime is
installed, TensorRT for `.engine`/`.plan`, OpenVINO for IR directories, RKNN
for `.rknn`, and Ultralytics for `.pt` checkpoints.

## Device priorities

These are validation priorities, not support claims. Each target is promoted
only after its smoke check passes.

1. **NVIDIA Jetson Orin Nano Super 8GB.** A good first edge target: Ampere
   GPU, CUDA and TensorRT in JetPack, and usually enough memory for a small
   detector plus several 320 px zoom patches. Use an FP16 TensorRT engine and
   tune the batch size to YOLF's patch schedule, then measure throughput per
   watt on the board.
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

Vendor TOPS figures are peak numbers. YOLF may run several patches for a single
high-resolution image, so report **patches per second**, **processed pixels per
second**, and end-to-end latency at a fixed `max_patch` rather than comparing
headline TOPS.

## Installation

### x86 CPU or CUDA

```bash
# CPU ONNX Runtime
pip install "yolf[detect,onnx]"

# CUDA/TensorRT execution providers: install the detector stack, then the
# NVIDIA ONNX Runtime build that matches your CUDA and cuDNN versions.
# Do not install the CPU onnxruntime wheel alongside onnxruntime-gpu.
pip install "yolf[detect]"
pip install onnxruntime-gpu

# Ultralytics .pt checkpoints or .engine loading:
# already covered by "yolf[detect]" above.
```

### NVIDIA Jetson

JetPack supplies CUDA, cuDNN, and TensorRT. Install a Jetson-compatible
PyTorch wheel from NVIDIA, then install YOLF with the required extra:

```bash
# Ultralytics .pt or native TensorRT .engine loading path
pip install "yolf[detect]"

# ONNX Runtime edge path: add NVIDIA's Jetson onnxruntime-gpu wheel.
# Do not install the CPU onnxruntime wheel alongside it.
```

For ONNX Runtime on Jetson, use NVIDIA's `onnxruntime-gpu` wheel or build ONNX
Runtime with the TensorRT execution provider. If your board's package index has
no ONNX Runtime wheel, install the NVIDIA runtime first and then install YOLF
with `pip install "yolf[detect]"`; YOLF imports the runtime only when the backend is
requested. If that build is unavailable, use a serialized TensorRT engine
instead; it is the recommended production path on Jetson.

### Intel OpenVINO

```bash
pip install "yolf[detect,openvino]"
```

### Rockchip RK3588/RK3588S

Install `rknn-toolkit2` on the export host and `rknn-toolkit-lite2` on the
board. Rockchip distributes these packages outside PyPI for most releases.
YOLF imports `rknnlite.api.RKNNLite` only when `backend="rknn"` is requested.

### LiteRT / TFLite & NCNN

```bash
# LiteRT / TFLite (CPU & Coral Edge TPU)
pip install ai-edge-litert

# NCNN (ARM NEON / Raspberry Pi CPU or Vulkan)
pip install ncnn
```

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

## Microprocessors & Microcontrollers (Raspberry Pi, Arduino, ESP32)

YOLF supports small edge chips at two tiers depending on available RAM:

- **Edge Microprocessors / Linux SBCs (Raspberry Pi Zero 2 W / Pi 4 / Pi 5, Coral Edge TPU, Orange Pi):**
  Run Python `yolf` directly with `backend="tflite"` (`pip install ai-edge-litert`, or `device="edgetpu"` for Coral USB Accelerator) or `backend="ncnn"` (`pip install ncnn` for fast ARM NEON CPU inference).
- **PSRAM Microcontrollers (Arduino Portenta H7, Nicla Vision, ESP32-S3 8 MB PSRAM, STM32N6):**
  Include [`embedded/yolf_micro.h`](https://github.com/auraflaa/yolf/blob/main/embedded/yolf_micro.h) — a zero-allocation (`malloc`-free) C99/C++11 single-header implementation of YOLF's grid generation, targeted zoom crop placement, coordinate mapping, and centrality-weighted fusion for LiteRT Micro / ESP-DL / CMSIS-NN.
- **RAM-Constrained MCUs (Arduino Uno / Nano / ESP32-CAM):**
  Capture a JPEG frame on the microcontroller and `POST` it to `yolf serve` (`POST /predict`) over Wi-Fi/Ethernet.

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
    model="weights/yolo26s.engine",
    backend="tensorrt",
    device="cuda",
    variant="s",
)

# Portable ONNX Runtime on Jetson CUDA
detector = YOLF(
    model="weights/yolo26s.onnx",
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
yolf predict aerial.jpg --model weights/yolo26s.engine \
  --backend tensorrt --device cuda --variant s

yolf predict aerial.jpg --model weights/yolo26s.onnx \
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
    model="weights/yolo26s.onnx",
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

## Measure on the device

Run the same representative images through the deployed runtime and record the
backend, device, and steady-state latency. TensorRT and OpenVINO can spend
seconds compiling or selecting kernels on the first inference, and ONNX
Runtime may build a TensorRT engine on first use. Those are real deployment
costs, but they are not the steady-state frame budget.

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
