---
title: "Runtime support"
description: "Supported and preview execution runtimes, how to check your environment, and how to report a runtime problem."
---

# Runtime support

YOLF supports **CPU**, **Intel OpenVINO CPU and GPU**, **Intel XPU**,
**NVIDIA CUDA**, **ONNX Runtime** (CPU/CUDA/TensorRT providers), and native
**TensorRT**. AMD ROCm, Apple MPS, Windows DirectML, Core ML, Qualcomm QNN,
and Rockchip RKNN remain **preview** until validated on their hardware.
LiteRT/TFLite (CPU & Coral Edge TPU), NCNN, and OpenVINO NPU (`intel:npu`)
are also **preview**.

## Status

| Runtime | Status | What to expect |
|---|---|---|
| CPU (PyTorch) | **Supported** | Default path; no extra runtime required |
| Intel OpenVINO CPU | **Supported** | Install `yolf[detect,openvino]`; select `device="intel:cpu"` |
| Intel OpenVINO GPU | **Supported** | Install the OpenVINO GPU plugin with `yolf[detect,openvino]`; select `device="intel:gpu"`. Maintainer-tested on Intel Arc integrated graphics; validate on your host |
| NVIDIA CUDA | **Supported** | Requires a CUDA PyTorch build. T4 validated with CUDA 13.0; validate other GPUs on your host |
| Intel XPU | **Supported** | Requires an XPU-enabled PyTorch build. Maintainer-tested on Intel Arc integrated graphics; NMS runs on CPU; validate on your device |
| ONNX Runtime | **Supported** | CPU, CUDA, and TensorRT execution providers. Use `onnxruntime-gpu` for GPU providers. TensorRT EP requires matching TensorRT 10.x libraries |
| TensorRT | **Supported** | Native serialized engines. Validated with TensorRT 11.4 on Tesla T4 |
| AMD ROCm | Preview | Requires a ROCm PyTorch build |
| Apple MPS | Preview | Requires macOS and an MPS-enabled PyTorch build |
| Windows DirectML | Preview | Requires Windows and `torch-directml` |
| CoreML | Preview | Requires macOS and an ONNX Runtime CoreML build |
| Qualcomm QNN | Preview | Requires a QNN-enabled ONNX Runtime build |
| Rockchip RKNN | Preview | Requires an RK3588-class board and the RKNN runtime |
| LiteRT / TFLite | Preview | Install `ai-edge-litert` (or `tflite-runtime`); `device="edgetpu"` for Coral TPU |
| NCNN | Preview | Install `ncnn` for ARM NEON / Raspberry Pi CPU or Vulkan |
| OpenVINO NPU | Preview | Select `device="intel:npu"` with OpenVINO |

"Supported" means the path is implemented and has a maintainer smoke run on the
hardware noted in the table. It is not an independent benchmark or a universal
guarantee; rerun the check on your model, driver, and host before committing.

## Check your environment

Start with the diagnostics report:

```bash
yolf env --json
```

It lists the available devices, OpenVINO plugins, ONNX Runtime providers, and
the installed runtime versions.

Then run one real inference through the runtime you intend to use:

```bash
python scripts/backend_smoke.py \
  --model path/to/your_model.pt \
  --image path/to/your_image.jpg \
  --backend ultralytics --device cuda \
  --expected-backend ultralytics --expected-device cuda
```

Replace `--backend`, `--device`, and `--model` with your target. For ONNX
Runtime, add `--provider`; for OpenVINO, use `--backend openvino --device
intel:cpu`; for a serialized engine, use `--backend tensorrt`.

The command exits non-zero when the runtime falls back to a different device,
the provider is unavailable, or no detections are produced. Keep the JSON
output with `--json-out`.

## If something fails

Open a [Runtime Support Report](https://github.com/auraflaa/yolf/issues/new?template=backend_validation.yml)
with:

- the output of `yolf env --json`;
- the exact command you ran;
- the JSON report from `--json-out`;
- the error or unexpected output.

That gives enough context to reproduce the runtime problem. If the check
passes, include the report so other users can see the working configuration.

## Choosing a runtime

- **Supported:** CPU, OpenVINO CPU/GPU, Intel XPU, NVIDIA CUDA,
  ONNX Runtime, and native TensorRT.
- **Evaluation (preview):** ROCm, Apple MPS, Windows DirectML, Core ML,
  Qualcomm QNN, and Rockchip RKNN.
- **Before committing:** run the check and compare results on the same model,
  preprocessing, and representative images you will deploy.

Runtime choice is independent of the YOLF variant. See
[Hardware acceleration](hardware.md) for device strings and fallback behavior,
and [Custom models](custom-models.md) for the adapter boundary.

## Runtime references

YOLF owns tiling, zoom, and fusion. The detector library and the runtime own
model loading, preprocessing, decode, and local post-processing. Use the
upstream documentation for installation, model conversion, provider options,
quantization, and profiling.

| Runtime | YOLF selection | Upstream documentation |
|---|---|---|
| ONNX Runtime | `backend="onnxruntime"` with `provider=` | [Execution providers](https://onnxruntime.ai/docs/execution-providers/) |
| TensorRT | `backend="tensorrt"` with a serialized `.engine` | [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/index.html) |
| Intel OpenVINO | `backend="openvino"` with `device="intel:cpu"` or `intel:gpu` | [OpenVINO documentation](https://docs.openvino.ai/) |
| Rockchip RKNN | `backend="rknn"` with an `.rknn` model | [RKNN Toolkit2](https://github.com/airockchip/rknn-toolkit2) |
| LiteRT / TFLite | `backend="tflite"` (or `edgetpu`) with `.tflite` | [LiteRT documentation](https://ai.google.dev/edge/litert) |
| NCNN | `backend="ncnn"` with `.param` + `.bin` | [NCNN Wiki](https://github.com/Tencent/ncnn/wiki) |
| Apple Core ML | ONNX Runtime `coreml` provider | [Core ML execution provider](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html) |
| Windows DirectML | `torch-directml` or ONNX Runtime `dml` provider | [PyTorch with DirectML](https://learn.microsoft.com/en-us/windows/ai/directml/pytorch-windows) · [DirectML execution provider](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html) |
| Qualcomm QNN | ONNX Runtime `qnn` provider | [QNN execution provider](https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html) |

Microsoft lists DirectML as in sustained engineering and has moved new feature
work to Windows ML. The existing DirectML path remains supported; validate it
on your Windows build before production. See the
[DirectML overview](https://learn.microsoft.com/en-us/windows/ai/directml/dml).

### Other engines

These projects are high-performance alternatives, but YOLF has no adapter for
them. Use them directly, behind a custom adapter, or as an external service.
They are not part of the support matrix above.

- [MNN](https://mnn-docs.readthedocs.io/en/latest/)
- [Apache TVM](https://tvm.apache.org/docs/)
- [Tengine](https://tengine.readthedocs.io/)
- [Paddle Lite](https://www.paddlepaddle.org.cn/lite)
- [NVIDIA DeepStream](https://docs.nvidia.com/metropolis/deepstream/dev-guide/)
- [nndeploy](https://github.com/nndeploy/nndeploy)

Engine references adapted from
[awesome-yolo-object-detection](https://github.com/coderonion/awesome-yolo-object-detection#high-performance-inference-engine).
