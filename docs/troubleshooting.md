# Troubleshooting Guide

### CUDA Out of Memory (OOM)
- Reduce tile batch size: YOLF batches slices automatically. You can restrict max memory usage or switch to CPU/MPS.
- Enable half precision (FP16).

### Apple Silicon MPS Warnings
- Ensure PyTorch >= 2.0.0 is installed (`pip install torch torchvision`).
- If an unsupported MPS kernel is encountered, YOLF falls back safely to CPU.
