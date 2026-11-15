---
title: "Runtime support"
description: "Supported and preview execution runtimes, how to check your environment, and how to report a runtime problem."
---

# Runtime support

YOLF runs on **CPU** and **Intel OpenVINO CPU** today. Other accelerators are
available as **preview** runtimes. They are ready for evaluation, but validate
them on your hardware, driver, and model before production.

## Status

| Runtime | Status | What to expect |
|---|---|---|
| CPU (PyTorch) | **Supported** | Default path; no extra runtime required |
| Intel OpenVINO CPU | **Supported** | Install the `openvino` extra; select `device="intel:cpu"` |
| Intel OpenVINO GPU | Preview | Requires the OpenVINO GPU plugin |
| NVIDIA CUDA | Preview | Requires a CUDA PyTorch build |
| AMD ROCm | Preview | Requires a ROCm PyTorch build |
| Apple MPS | Preview | Requires macOS and an MPS-enabled PyTorch build |
| Intel XPU | Preview | Requires an XPU-enabled PyTorch build |
| Windows DirectML | Preview | Requires Windows and `torch-directml` |
| ONNX Runtime | Preview | Portable ONNX execution and provider selection |
| TensorRT | Preview | Requires a serialized engine and the TensorRT runtime |
| Rockchip RKNN | Preview | Requires an RK3588-class board and the RKNN runtime |
| CoreML | Preview | Requires macOS and an ONNX Runtime CoreML build |
| Qualcomm QNN | Preview | Requires a QNN-enabled ONNX Runtime build |
| OpenVINO NPU | Not available | No device alias is exposed |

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

- **Production today:** CPU or OpenVINO CPU.
- **Evaluation:** CUDA, ROCm, MPS, XPU, DirectML, OpenVINO GPU, ONNX Runtime,
  TensorRT, and RKNN.
- **Before committing:** run the check and compare results on the same model,
  preprocessing, and representative images you will deploy.

Runtime choice is independent of the YOLF variant. See
[Hardware acceleration](hardware.md) for device strings and fallback behavior,
and [Custom models](custom-models.md) for the adapter boundary.
