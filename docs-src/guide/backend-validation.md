---
title: "Backend validation"
description: "Which YOLF backends are verified today, which are under review and testing, and how each row is promoted with a real smoke check."
---

# Backend validation

!!! warning "Support status"
    Only **CPU (PyTorch)** and **OpenVINO CPU** are verified today. Every other
    backend is **under review and testing**: the code path exists, but it has not
    passed a real-hardware smoke check in this environment. Do not describe an
    row under review and testing as production support.

YOLF has adapters for many runtimes, but an adapter is not the same as a
validated backend. The default test suite mocks vendor libraries so it can run
on any machine. This page separates what is **verified** from what is
**implemented but still under review and testing**, and defines the smoke check used
to promote a row.

## Status definitions

| Status | Meaning |
|---|---|
| **Verified** | A full YOLF inference passed on real hardware with the requested backend/device/provider. |
| **Under review and testing** | The code path exists and unit tests cover routing/fallback, but no real-hardware smoke has passed. Not a production support claim. |
| **Not supported** | No device alias or adapter is implemented. |

## Current status

| Capability | Code path | Status | Evidence |
|---|---|---|---|
| CPU (PyTorch) | Default `device="cpu"` | **Verified** | YOLO26s smoke: 22 detections, `status=ok` |
| OpenVINO CPU | `backend="openvino"`, `device="intel:cpu"` | **Verified** | YOLO26s IR smoke: 22 detections, `status=ok`; about 2.7× faster than PyTorch CPU on the validation host |
| ONNX Runtime CPU | `backend="onnxruntime"`, `provider="cpu"` | Under review and testing | Smoke check pending |
| OpenVINO GPU | `device="intel:gpu"` | Under review and testing | Hardware present; smoke check pending |
| ONNX Runtime other providers | `provider="cuda"`, `"tensorrt"`, `"openvino"`, `"dml"`, `"coreml"`, `"qnn"`, `"rocm"` | Under review and testing | Provider wheel and hardware required |
| NVIDIA CUDA | `device="cuda"` | Under review and testing | No NVIDIA GPU in this environment |
| AMD ROCm | `device="rocm"` / `device="hip"` | Under review and testing | No AMD GPU in this environment |
| Apple MPS | `device="mps"` | Under review and testing | No Apple Silicon in this environment |
| Intel XPU | `device="xpu"` | Under review and testing | PyTorch is CPU-only here |
| Windows DirectML | `device="dml"` / `device="qualcomm"` | Under review and testing | `torch-directml` not installed |
| CoreML | ONNX CoreML EP | Under review and testing | No macOS runner |
| Qualcomm QNN | ONNX QNN EP | Under review and testing | No Qualcomm runtime |
| TensorRT | `backend="tensorrt"` | Under review and testing | No NVIDIA GPU / TensorRT runtime |
| Rockchip RKNN | `backend="rknn"` | Under review and testing | No RK3588 board; tests use a fake runtime |
| OpenVINO NPU | — | **Not supported** | `yolf env` may list `NPU`, but no `intel:npu` alias exists |

Only rows marked **Verified** belong in a support statement. Promote a row by
running the smoke check on that hardware and updating this table.

## Report a run

Maintainers cannot validate hardware they do not have. If you run one of the
rows under review and testing, please open a
[Backend Validation Report](https://github.com/auraflaa/yolf/issues/new?template=backend_validation.yml)
with:

- the output of `yolf env --json`;
- the exact smoke command;
- the JSON report from `--json-out`;
- the error or unexpected output, if it failed.

If the run passes, open a PR that moves the row to **Verified** and links the
report. If it fails, the issue is the evidence needed to fix the path. That is
the only route from "under review and testing" to "verified".

## The smoke check

[`scripts/backend_smoke.py`](https://github.com/auraflaa/yolf/blob/main/scripts/backend_smoke.py)
runs the full YOLF pipeline and checks the runtime that was actually resolved:

```bash
python scripts/backend_smoke.py \
  --model yolo26n.onnx \
  --backend onnxruntime --provider cpu \
  --warmup 1 --repeat 3 \
  --expected-backend onnxruntime --expected-provider cpu
```

The JSON report includes `resolved_backend`, `resolved_device`,
`resolved_provider`, detection counts, labels, latency, and pipeline statistics.
The command exits non-zero when the runtime falls back to another device, when
the requested provider is missing, or when no detection is produced.

Use `--json-out report.json` to keep the evidence. A row is promoted only when
this command exits zero on the target hardware.

## What a CPU-only host can validate

A CPU-only development machine can fully validate:

- `device="cpu"` with PyTorch/Ultralytics;
- `backend="openvino"` with `device="intel:cpu"` when OpenVINO is installed.

It cannot validate CUDA, ROCm, XPU, MPS, TensorRT, RKNN, DirectML, CoreML, or
QNN. Unit tests still exercise the routing and fallback logic for those paths,
but that is not hardware validation.

ONNX Runtime CPU and OpenVINO GPU are the next rows to verify on this host.

## Run the check on target hardware

There is no hosted CI for the rows under review and testing. Run the smoke
check on the machine you want to validate, keep the JSON report, and attach it
to the issue or PR described above. Start with `yolf env --json` so the report
includes the runtime and device inventory.

```bash
yolf env --json

# CUDA (under review and testing until this passes)
python scripts/backend_smoke.py --model yolo26n.pt \
  --backend ultralytics --device cuda \
  --expected-backend ultralytics --expected-device cuda

# OpenVINO GPU (under review and testing until this passes)
python scripts/backend_smoke.py --model yolo26n_openvino_model \
  --backend openvino --device intel:gpu \
  --expected-backend openvino --expected-device intel:gpu

# RKNN (under review and testing until this passes)
python scripts/backend_smoke.py --model yolo26n-rk3588.rknn \
  --backend rknn --expected-backend rknn
```

## Promoting a backend

1. Run the smoke check on the target hardware.
2. Attach the JSON report and the runtime versions to the release notes.
3. Change the row from **Under review and testing** to **Verified**.
4. Only then include the backend in a support statement or default deployment
   recommendation.

Until step 1 passes, treat the row as **implemented**, not **validated**.
