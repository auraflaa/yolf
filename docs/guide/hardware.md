# Hardware Acceleration & GPU Compatibility

YOLF provides out-of-the-box hardware acceleration across all major platforms:

| Hardware Platform | Backend | Auto-Detection Identifier |
|---|---|---|
| **NVIDIA RTX / A100 / H100** | CUDA | `cuda:0` |
| **AMD Radeon / Instinct** | ROCm / HIP | `cuda:0` |
| **Apple Silicon (M1/M2/M3/M4)** | Metal Performance Shaders | `mps` |
| **Intel Arc / Data Center GPU** | Intel XPU | `xpu:0` |
| **Intel GPU / CPU** | OpenVINO | `openvino` (GPU when present, else CPU), `intel:gpu`, `intel:cpu` |
| **Universal Fallback** | Multi-threaded CPU | `cpu` |

## Environment Inspection

Inspect active hardware and memory status:
```bash
yolf --env
```
