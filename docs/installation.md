# Installation Guide

YOLF is distributed as an open-source Python package on PyPI.

## 1. Quick Install via pip

```bash
pip install yolf
```

## 2. Hardware Acceleration Options

### NVIDIA CUDA / AMD ROCm (Linux / Windows)
Ensure a PyTorch build with CUDA support is installed:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install yolf
```

### Apple Silicon MPS (macOS)
Standard PyTorch includes Metal Performance Shaders (MPS):
```bash
pip install torch torchvision yolf
```

### CPU-Only (Low-Footprint Cloud / CI)
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install yolf
```

## 3. Verify Your Environment

Run the diagnostic command to check detected hardware:
```bash
yolf --env
```
