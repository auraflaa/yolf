---
title: "Install YOLF"
description: "Install YOLF from PyPI, choose CPU, CUDA, ROCm, MPS, XPU, OpenVINO, or DirectML, and verify the runtime with yolf env."
---

# Installation Guide

YOLF is distributed as an open-source Python package on PyPI.

## 1. Quick Install via pip

The core package is import-light:

```bash
pip install yolf
```

For Python-API or CLI inference, install the detector extra:

```bash
pip install "yolf[detect]"
```

For the REST server, install the detector and server extras together (the
server imports the detection stack to run inference):

```bash
pip install "yolf[detect,server]"
```

The `server` extra alone only adds Flask and gunicorn; add `detect` (or use
`yolf[all]`) before starting `yolf serve`.

`pip install yolf` alone does not install PyTorch, Ultralytics, OpenCV, or
Flask. `import yolf` still works, and detector access raises
`MissingDependencyError` with the appropriate install hint.

## 2. Hardware Acceleration Options

!!! note "Accelerator status"
    Only CPU and OpenVINO CPU are verified. CUDA, ROCm, MPS, XPU, and DirectML
    are under review and testing. If you run one, please open a
    [Backend Validation Report](https://github.com/auraflaa/yolf/issues/new?template=backend_validation.yml).

Accelerator support comes from the installed PyTorch build; there is no separate
GPU extra.

### NVIDIA CUDA / AMD ROCm (Linux / Windows)
Ensure a PyTorch build with CUDA support is installed:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install "yolf[detect]"
```

### Apple Silicon MPS (macOS)
Standard PyTorch includes Metal Performance Shaders (MPS):
```bash
pip install torch torchvision
pip install "yolf[detect]"
```

### CPU-Only (Low-Footprint Cloud / CI)
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install "yolf[detect]"
```

### ONNX Runtime, TensorRT, and Edge NPUs

```bash
# Portable ONNX Runtime (CPU; install an onnxruntime-gpu build for CUDA/TensorRT)
pip install "yolf[onnx]"

# Intel OpenVINO
pip install "yolf[openvino]"

# Windows DirectML for device="dml" / "qualcomm" (PyTorch path)
pip install "yolf[directml]"

# ONNX Runtime DirectML execution provider (provider="dml")
pip install onnxruntime-directml

# Apple CoreML (macOS)
pip install onnxruntime

# Qualcomm QNN
pip install onnxruntime-qnn
```

TensorRT on Jetson is supplied by JetPack. Rockchip RK3588/RK3588S boards use
Rockchip's `rknn-toolkit-lite2` runtime. See [Edge deployment](guide/edge-deployment.md)
for the full backend matrix, export commands, and device-specific notes.

## 3. Docker Images (CPU and CUDA)

CPU and CUDA server images are published on Docker Hub with the same version as
the PyPI release. Pin an exact version in production:

```bash
# CPU (verified)
docker pull auraflaa/yolf:cpu
docker run -p 5000:5000 -v ./weights:/app/weights auraflaa/yolf:cpu

# CUDA (under review and testing)
docker pull auraflaa/yolf:gpu
docker run --gpus all -p 5000:5000 -v ./weights:/app/weights auraflaa/yolf:gpu
```

Tags `:0.0.1`, `:latest`, `:cpu`, and `:cpu-0.0.1` are CPU. Tags `:gpu`,
`:cuda`, `:gpu-0.0.1`, and `:cuda-0.0.1` are CUDA (under review and testing).
Both containers auto-download `YOLF_MODEL` into `/app/weights` on first start.
See
[Docker deployment](quickstart.md#3-modality-2-containerized-docker-server-volume-weights)
for Compose variants and local builds, and
[Releasing & Versioning](releasing.md#docker-hub-tags) for the full tag list.

## 4. Verify Your Environment

Run the diagnostic command to check detected hardware:
```bash
yolf --env
```

## 5. Keep the Installation Current

```bash
yolf update --check
yolf update --yes
```

The updater upgrades the current virtual environment with pip. See
[Updating YOLF](updating.md) for cache paths, editable installs, and production
pinning.
