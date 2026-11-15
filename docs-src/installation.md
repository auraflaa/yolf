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

The `server` extra alone only adds Flask and gunicorn; pair it with `detect`
before starting `yolf serve`.

`pip install yolf` alone does not install PyTorch, Ultralytics, OpenCV, or
Flask. `import yolf` still works, and detector access raises
`MissingDependencyError` with the appropriate install hint.

## 2. Runtime and hardware installation

!!! note "Runtime support"
    CPU and OpenVINO CPU are supported today. CUDA, ROCm, MPS, XPU, DirectML,
    OpenVINO GPU, ONNX Runtime providers, TensorRT, and RKNN are in preview.
    See [Runtime support](guide/backend-validation.md).

| Runtime | Install |
|---|---|
| Python API and CLI | `pip install "yolf[detect]"` |
| REST server | `pip install "yolf[server]"` plus `yolf[detect]` |
| NVIDIA CUDA | Matching CUDA PyTorch build; no YOLF extra |
| AMD ROCm | Matching ROCm PyTorch build; no YOLF extra |
| Apple MPS | Standard PyTorch on macOS; no YOLF extra |
| Intel XPU | Matching XPU PyTorch build; no YOLF extra |
| Intel OpenVINO CPU/GPU | `pip install "yolf[openvino]"` |
| ONNX Runtime | `pip install "yolf[onnx]"` plus the provider wheel you need |
| Windows DirectML | `pip install "yolf[directml]"` |
| Hugging Face detectors | `pip install "yolf[hf]"` |
| TensorRT | JetPack or a matching TensorRT wheel; no YOLF extra |
| Rockchip RKNN | `rknn-toolkit-lite2` from Rockchip; no YOLF extra |
| Apple CoreML | macOS `onnxruntime`; no YOLF extra |
| Qualcomm QNN | `onnxruntime-qnn`; no YOLF extra |

There is no `yolf[cuda]`, `yolf[rocm]`, or `yolf[xpu]` extra because those
runtimes come from the PyTorch build. OpenVINO, ONNX Runtime, DirectML, and
Hugging Face are YOLF extras because they add optional Python packages.

### PyTorch devices

=== "NVIDIA CUDA"

    ```bash
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
    pip install "yolf[detect]"
    ```

=== "AMD ROCm"

    ```bash
    pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.2
    pip install "yolf[detect]"
    ```

=== "Intel XPU"

    ```bash
    pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
    pip install "yolf[detect]"
    ```

=== "Apple MPS"

    ```bash
    pip install torch torchvision
    pip install "yolf[detect]"
    ```

=== "CPU only"

    ```bash
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    pip install "yolf[detect]"
    ```

### Optional runtimes

```bash
# Intel OpenVINO CPU or GPU
pip install "yolf[openvino]"

# Portable ONNX Runtime; add the provider wheel for CUDA, TensorRT, OpenVINO,
# DirectML, CoreML, or QNN
pip install "yolf[onnx]"

# Windows DirectML for device="dml" / "qualcomm"
pip install "yolf[directml]"

# Hugging Face detector adapters
pip install "yolf[hf]"
```

TensorRT on Jetson is supplied by JetPack. Rockchip RK3588/RK3588S boards use
Rockchip's `rknn-toolkit-lite2` runtime. See [Edge deployment](guide/edge-deployment.md).
for the full backend matrix, export commands, and device-specific notes.

## 3. Docker Images (CPU and CUDA)

CPU and CUDA server images are published on Docker Hub with the same version as
the PyPI release. Pin an exact version in production:

```bash
# CPU (supported)
docker pull auraflaa/yolf:cpu
docker run -p 5000:5000 -v ./weights:/app/weights auraflaa/yolf:cpu

# CUDA (in preview)
docker pull auraflaa/yolf:gpu
docker run --gpus all -p 5000:5000 -v ./weights:/app/weights auraflaa/yolf:gpu
```

Tags `:0.0.1`, `:latest`, `:cpu`, and `:cpu-0.0.1` are CPU. Tags `:gpu`,
`:cuda`, `:gpu-0.0.1`, and `:cuda-0.0.1` are CUDA (in preview).
Both containers auto-download `YOLF_MODEL` into `/app/weights` on first start.
See
[Docker deployment](quickstart.md#3-modality-2-containerized-docker-server-volume-weights)
for Compose variants and local builds, and
[Releasing & Versioning](https://github.com/auraflaa/yolf/blob/main/docs-src/releasing.md#docker-hub-tags) for the full tag list.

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
