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

For the REST server, install the server extra:

```bash
pip install "yolf[server]"
```

`pip install yolf` alone does not install PyTorch, Ultralytics, OpenCV, or
Flask. `import yolf` still works, and detector access raises
`MissingDependencyError` with the appropriate install hint.

## 2. Hardware Acceleration Options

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

## 3. Verify Your Environment

Run the diagnostic command to check detected hardware:
```bash
yolf --env
```
