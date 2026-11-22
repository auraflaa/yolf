---
title: "Install YOLF"
description: "Install YOLF from PyPI, choose CPU, CUDA, ROCm, MPS, XPU, OpenVINO, or DirectML, and verify the runtime with yolf env."
---

# Installation Guide

!!! warning "Pre-release"
    `v0.1.0` is the first public release. Until it is published, install from a
    checkout (`pip install -e ".[detect]"`) or a local wheel; PyPI and Docker
    Hub artifacts may not exist yet.

## 1. Install

```bash
# Core package: CLI, configuration, and evaluation library
pip install yolf

# Detector stack, Python API, and CLI inference
pip install "yolf[detect]"

# REST server (adds Flask and gunicorn)
pip install "yolf[detect,server]"
```

The core package is import-light. It installs the CLI, configuration system, and
evaluation library, but not PyTorch, Ultralytics, OpenCV, or Flask. `import yolf`
still works, and detector access raises `MissingDependencyError` with the
appropriate install hint.

The `server` extra alone only adds Flask and gunicorn; pair it with `detect`
before starting `yolf serve`. The detector stack stays optional because it is
large and platform-specific.

## 2. Runtime and hardware installation

!!! note "Runtime support"
    CPU, OpenVINO CPU/GPU, Intel XPU, NVIDIA CUDA, ONNX Runtime, and native
    TensorRT are supported. ROCm, Apple MPS, DirectML, Core ML, QNN, and RKNN
    are in preview. See [Runtime support](guide/backend-validation.md).

| Runtime | Install |
|---|---|
| Python API and CLI | `pip install "yolf[detect]"` |
| REST server | `pip install "yolf[detect,server]"` |
| NVIDIA CUDA | Matching CUDA PyTorch build; no YOLF extra |
| AMD ROCm | Matching ROCm PyTorch build; no YOLF extra |
| Apple MPS | Standard PyTorch on macOS; no YOLF extra |
| Intel XPU | Matching XPU PyTorch build; no YOLF extra |
| Intel OpenVINO CPU/GPU | `pip install "yolf[detect,openvino]"` |
| ONNX Runtime | `pip install "yolf[detect,onnx]"` for CPU; matching provider build for GPU/NPU |
| Windows DirectML | `pip install "yolf[detect,directml]"` |
| Hugging Face detectors | `pip install "yolf[detect,hf]"` |
| TensorRT | JetPack or a matching TensorRT wheel; no YOLF extra |
| Rockchip RKNN | `rknn-toolkit-lite2` from Rockchip; no YOLF extra |
| Apple CoreML | macOS `onnxruntime`; no YOLF extra |
| Qualcomm QNN | `onnxruntime-qnn`; no YOLF extra |

There is no `yolf[cuda]`, `yolf[rocm]`, or `yolf[xpu]` extra because those
runtimes come from the PyTorch build. OpenVINO, ONNX Runtime, DirectML, and
Hugging Face are YOLF extras because they add optional Python packages. Runtime
extras are additive: install them with `detect` unless that stack is already
present.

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
pip install "yolf[detect,openvino]"

# Portable ONNX Runtime; add the provider wheel for CUDA, TensorRT, OpenVINO,
# DirectML, CoreML, or QNN. For a GPU/NPU provider build, install
# "yolf[detect]" plus the matching onnxruntime wheel instead of the CPU extra.
pip install "yolf[detect,onnx]"

# Windows DirectML for device="dml" / "qualcomm"
pip install "yolf[detect,directml]"

# Hugging Face detector adapters
pip install "yolf[detect,hf]"
```

TensorRT on Jetson is supplied by JetPack. Rockchip RK3588/RK3588S boards use
Rockchip's `rknn-toolkit-lite2` runtime. See [Edge deployment](guide/edge-deployment.md)
for the full backend matrix, export commands, and device-specific notes.

## 3. Docker images

The manual Release workflow can publish a versioned image for each runtime when
`publish_docker: true` is selected. Before the first `v*` tag, build the runtime
you need from the included Dockerfiles:

| Runtime | Dockerfile | Status |
|---|---|---|
| CPU | `docker/Dockerfile.cpu` | Supported |
| CUDA | `docker/Dockerfile.gpu` | Preview |
| ROCm | `docker/Dockerfile.rocm` | Preview |
| OpenVINO CPU | `docker/Dockerfile.openvino` | Supported |
| OpenVINO GPU | `docker/Dockerfile.openvino` | Preview |
| Intel XPU | `docker/Dockerfile.xpu` | Preview |

CUDA, OpenVINO GPU, and Intel XPU are supported as package runtimes. Their
container images remain preview until a hardware container run is recorded.

```bash
# CPU (supported)
docker build -f docker/Dockerfile.cpu -t yolf:cpu .
docker run -p 5000:5000 -e YOLF_MODEL=yolo26s.pt -v ./weights:/app/weights yolf:cpu

# OpenVINO CPU (supported); add --device=/dev/dri and
# -e YOLF_DEVICE=intel:gpu for an Intel GPU.
docker build -f docker/Dockerfile.openvino -t yolf:openvino .
docker run -p 5000:5000 -e YOLF_MODEL=yolo26s.pt -v ./weights:/app/weights yolf:openvino

# CUDA image (preview; package runtime supported)
docker build -f docker/Dockerfile.gpu -t yolf:gpu .
docker run --gpus all -p 5000:5000 -e YOLF_MODEL=yolo26s.pt -v ./weights:/app/weights yolf:gpu

# Intel XPU image (preview; package runtime supported)
docker build -f docker/Dockerfile.xpu -t yolf:xpu .
docker run --device=/dev/dri -p 5004:5000 -e YOLF_MODEL=yolo26s.pt -v ./weights:/app/weights yolf:xpu
```

Every image requires `YOLF_MODEL`; there is no bundled or default checkpoint.
The server downloads it into `/app/weights` on first start. See
[Docker deployment](quickstart.md#3-modality-2-containerized-docker-server-volume-weights)
for Compose profiles, ROCm details, and runtime-specific device flags. Release
tags follow the same version as the package release.

## 4. Model weights

The repository includes a `weights/` directory as a local checkpoint cache, but
no model weights are committed. YOLF resolves a checkpoint from, in order:

1. an explicit file or directory path passed to `model`;
2. `YOLF_WEIGHTS_DIR`;
3. `WEIGHTS_DIR`;
4. `./weights/`;
5. `~/.cache/yolf/weights/`;
6. automatic download for recognized Ultralytics model names.

In Docker, `weights/` maps to `/app/weights`. Mount a host directory there to
reuse a checkpoint across containers:

```bash
docker run -p 5000:5000 \
  -e YOLF_MODEL=yolo26s.pt \
  -v ./weights:/app/weights \
  yolf:cpu
```

If the mount is empty, the server downloads `YOLF_MODEL` on first start and
reuses the cached file afterward.

## 5. Agent skill

The repository ships a single-file agent skill at
[`skills/yolf/SKILL.md`](https://github.com/auraflaa/yolf/blob/main/skills/yolf/SKILL.md).
It teaches a compatible coding agent to install, verify, and operate YOLF using
the CLI, Python API, and REST server.

```bash
npx skills add auraflaa/yolf@yolf
```

You can also copy `skills/yolf/SKILL.md` into your agent's skills directory. The
skill is instructions only; the Python package does not install or download it.
See [Agent skill](guide/agent-skill.md) for scope and maintenance details.

## 6. Verify Your Environment

Run the diagnostic command to check detected hardware:
```bash
yolf --env
```

## 7. Keep the Installation Current

```bash
yolf update --check
yolf update --yes
```

The updater upgrades the current virtual environment with pip. See
[Updating YOLF](updating.md) for cache paths, editable installs, and production
pinning.
