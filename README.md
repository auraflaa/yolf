<h1 align="center">YOLF — You Only Look Focused</h1>

<h3 align="center">Adaptive Small-Object Detection for High-Resolution Imagery</h3>

<p align="center">
  <a href="https://github.com/auraflaa/yolf/actions/workflows/tests.yml"><img src="https://img.shields.io/badge/CI-GitHub_Actions-2088FF?logo=githubactions&logoColor=white" alt="CI"></a>
  <a href="https://auraflaa.github.io/yolf/"><img src="https://img.shields.io/badge/docs-GitHub_Pages-blue.svg" alt="Documentation"></a>
  <a href="https://pypi.org/project/yolf/"><img src="https://img.shields.io/badge/PyPI-yolf-3775A9?logo=pypi&logoColor=white" alt="PyPI"></a>
  <a href="https://pypi.org/project/yolf/"><img src="https://img.shields.io/badge/python-3.9+-blue.svg" alt="Python 3.9+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#installation">Install</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#paradigms">Variants</a> ·
  <a href="#python-api">API</a> ·
  <a href="#devices-and-platforms">Backend status</a> ·
  <a href="#documentation">Docs</a>
</p>

> **Model examples:** checkpoint names in commands are illustrative
> placeholders. YOLF is model-agnostic; pass any supported detector checkpoint.
> The media example below was generated with YOLO26s.
>
> **Backend status:** CPU and OpenVINO CPU are verified. CUDA, ROCm, MPS, XPU,
> DirectML, OpenVINO GPU, ONNX Runtime providers, TensorRT, and RKNN are under
> review and testing. See [Backend validation](https://auraflaa.github.io/yolf/guide/backend-validation/).

<p align="center">
  <img src="docs/assets/yolf-banner.jpg" alt="YOLF detections at a VisDrone intersection with cars, pedestrians, and a tricycle" width="100%">
</p>

<p align="center">
  <sub>YOLF detections at a VisDrone intersection: cars, pedestrians, and a tricycle. Source: <a href="https://github.com/VisDrone/VisDrone-Dataset">VisDrone dataset</a>; consult its terms before redistribution. Example media generated with YOLF using <strong>YOLO26s</strong>. Illustration only — not a literal inference replay. <a href="docs/assets/ATTRIBUTION.txt">Media attribution</a>.</sub>
</p>

---

## Overview

Standard object detectors are trained on fixed input resolutions such as 640 × 640. On high-resolution aerial, satellite, surveillance, or maritime imagery, small and distant objects lose the pixels they need to be recognized. Uniform sliding-window inference wastes compute on empty background and frequently cuts targets across tile boundaries.

**YOLF (You Only Look Focused)** is a training-free adaptive inference framework that wraps an existing frozen detector:

- **Global discovery** finds candidate objects at full-image scale.
- **A coverage grid** guarantees that no part of the image is skipped.
- **Targeted zoom windows** spend extra compute on dense, ambiguous, or small-object regions.
- **Geometry-aware fusion** merges base-pass, grid, and zoom detections while suppressing duplicates, boundary fragments, and contained boxes.

YOLF does **not** retrain or modify the detector weights. It changes *where* and *at what resolution* the detector runs.

> **Compute model:** the coverage grid is still evaluated by default. YOLF saves compute by avoiding a uniform *fine-grained* scan of the whole image, not by skipping coarse coverage. The `--no-grid` ablation runs only discovery plus targeted windows.

<p align="center">
  <img src="docs/assets/yolf-demo.gif" alt="Animated YOLF pipeline on a VisDrone aerial street scene: a sliding active window, dynamic refinement crops, static coverage tiles, and fusion" width="100%">
</p>

<p align="center">
  <sub>YOLF's pipeline on a VisDrone aerial street scene: a sliding active window reveals dynamic refinement crops and static coverage tiles, then fusion highlights the actual NMS/GNMS-suppressed duplicates. Detections and animation by YOLF with <strong>YOLO26s</strong>. Illustration only — not a literal inference replay. Source: <a href="https://github.com/VisDrone/VisDrone-Dataset">VisDrone dataset</a>; consult its terms before redistribution. <a href="docs/assets/ATTRIBUTION.txt">Media attribution</a>.</sub>
</p>

---

## Key Features

- **Training-free:** works with existing Ultralytics YOLO/RT-DETR checkpoints, Torchvision detectors, Hugging Face detectors, and custom PyTorch modules.
- **Model-agnostic core, adapter-based detector:** YOLF owns coverage, routing, centrality, and global GNMS; the detector adapter owns local decode/NMS. If your model's tile post-processing differs, adapt that layer and keep the YOLF components.
- **Adaptive refinement:** discovery priors decide which regions receive expensive 320 px zoom crops.
- **Boundary-aware fusion:** Centrality NMS, grid-edge dropping, and fragment suppression resolve partial and duplicate detections.
- **Three paradigms:** balanced base YOLF, refinement-first YOLF-A, and static-first YOLF-S.
- **Three execution modes:** Python API, CLI, and a container-friendly REST server.
- **Hardware aware:** CPU and Intel OpenVINO CPU are verified. CUDA, ROCm, Apple MPS, Intel XPU, Windows DirectML, ONNX Runtime providers, TensorRT engines, and Rockchip RKNN are under review and testing.
- **Structured output:** `DetectionResult` objects, JSON envelopes, pandas DataFrames, COCO-style records, and annotated images.
- **Reproducible presets:** `campaign_v3`, `paper`, `reproduce_v3`, and `fast` capture named operating points.

---

## How It Works

### 1. Global discovery

Base YOLF and YOLF-A pass the full image once to the detector at a low discovery confidence (`base_pass_conf`, default `0.05`). These detections are **priors for tiling**, not final output. A prior below the final `confidence` can still seed a zoom window, but it is filtered out before the result is returned. YOLF-S skips this downscaled pass.

### 2. Coverage grid

The image is divided into native-resolution tiles (`grid_size`, default `640` px) with optional overlap (`overlap`, default `0.2` for base). The grid guarantees coarse coverage. `grid: false` is an ablation that removes the coverage grid and leaves only the discovery pass plus targeted windows.

### 3. Targeted refinement

YOLF builds a target queue from the discovery priors. By default (`target_select: uncertain`) it groups uncertain, small, or low-score priors into coverage windows and places up to `max_targets` (default `6`) zoom windows of `target_tile_size` (default `320` px). `target_select: score` uses the historical score-ordered queue and enables the FRS radius logic.

### 4. Scale-aware filtering and fusion

Zoom detections are filtered for truncated border fragments and oversized boxes (`zoom_filter`, `zoom_max_box`, `edge_px`). All candidates are then merged with **Centrality NMS** (`fusion: centrality_nms`, `global_nms_threshold`, `fusion_centrality_weight`). YOLF-v3 additionally drops boxes cut by inner grid seams (`grid_edge_drop`) and fused boxes contained inside trusted base-pass boxes (`fragment_contain`).

### 5. Telemetry

`DetectionResult` reports detection counts, confidence statistics, COCO size buckets (< 32², 32²–96², > 96² px), density per megapixel, coverage ratio, latency/FPS, tiles evaluated, zoom crops, total patches, pixels processed, and pixel amplification.

---

## Installation

The core package is import-light and installs the CLI, configuration system, and evaluation library:

```bash
pip install yolf
```

Pin an exact release in production (`pip install "yolf==0.0.1"`). The package version is derived from the Git release tag, so PyPI versions and the CPU image's `:<version>` tag match exactly. CUDA tags (`:gpu-<version>`, `:cuda-<version>`, `:gpu`, `:cuda`) are under review and testing. See [Releasing & Versioning](https://auraflaa.github.io/yolf/releasing/).

The detector stack is optional because it is large and platform-specific:

```bash
# Detector + Python API + CLI inference
pip install "yolf[detect]"

# REST inference server (server dependencies plus the detector stack)
pip install "yolf[detect,server]"
```

### Optional extras

| Extra | Installs | Use for |
|---|---|---|
| `detect` | PyTorch, Torchvision, Ultralytics, OpenCV, Pillow | Python API and CLI inference |
| `server` | Flask, gunicorn (non-Windows) | Server dependencies; combine with `detect` for inference |
| `bench` | pandas, matplotlib | DataFrame export, benchmark plots |
| `hf` | transformers | Hugging Face detectors |
| `onnx` | ONNX Runtime, PyTorch, OpenCV, Pillow | Portable edge inference through ONNX Runtime execution providers |
| `openvino` | OpenVINO runtime | Intel GPU/CPU execution through OpenVINO |
| `directml` | torch-directml (Windows) | Qualcomm Adreno and other DirectML GPUs |
| `docs` | MkDocs Material, mkdocstrings | Documentation builds |
| `dev` | pytest, ruff, mypy, build, twine | Development and packaging |
| `all` | all of the above | Full development environment |

```bash
pip install "yolf[server]"
pip install "yolf[bench]"
pip install "yolf[hf]"
pip install "yolf[onnx]"
pip install "yolf[openvino]"
pip install "yolf[directml]"      # Windows only
pip install "yolf[all]"
```



CUDA, ROCm, Apple MPS, Intel XPU, and CPU execution come from the installed PyTorch build; there is no separate GPU extra. Install the PyTorch build that matches your hardware first if you need a specific accelerator.

Calling `YOLF(...)` without the detector extra raises `MissingDependencyError` with the exact install command instead of an import traceback.

---

## Quickstart

### Python API

```python
from yolf import YOLF

# 1. Initialize a detector with frozen weights.
# "yolov8x.pt" is an example checkpoint; CPU and OpenVINO CPU are verified.
detector = YOLF(model="yolov8x.pt", device="cpu")

# 2. Run adaptive inference
results = detector.predict("high_resolution_image.jpg")

# 3. Inspect detections and telemetry
print(f"Detections: {results.count}")
print(f"Small-object ratio: {results.small_object_ratio:.2%}")
print(f"Latency: {results.latency_ms:.1f} ms")
print(f"Tiles: {results.tiles_evaluated}, zooms: {results.zoom_crops}")

# 4. Export
results.save("annotated_output.jpg")
df = results.to_pandas()          # requires yolf[bench]
coco = results.to_coco()          # COCO-style prediction records
records = results.to_dict()       # box + bbox + score + label + class_id + area
```

Reuse the detector instance for multiple images. The one-shot helper constructs a new detector each call and therefore reloads the model:

```python
from yolf import detect

results = detect("image.jpg", model="yolov8n.pt", variant="base")
```

### CLI

```bash
# Annotated image
yolf predict image.jpg --model yolov8x.pt --device cpu --output output.jpg

# Machine-readable JSON on stdout (logs stay on stderr)
yolf predict image.jpg --json | jq '.detections'

# Small-object aerial preset on verified OpenVINO CPU
yolf predict aerial.tif --variant s --device intel:cpu

# Launch the REST server
yolf serve --port 8000 --variant base --device cpu
```

### Server

```bash
yolf serve --host 0.0.0.0 --port 8000 --model yolov8x.pt --device cpu
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"image_base64": "...", "confidence": 0.25}'
```

### Docker

CPU and CUDA images are published separately. Pull the runtime your host can actually execute:

| Tag | Runtime | Host requirement |
|---|---|---|
| `auraflaa/yolf:0.0.1`, `:latest`, `:cpu`, `:cpu-0.0.1` | CPU | Any x86_64 Docker host |
| `auraflaa/yolf:gpu`, `:cuda`, `:gpu-0.0.1`, `:cuda-0.0.1` | CUDA | NVIDIA GPU + NVIDIA Container Toolkit |

```bash
# CPU (verified)
docker pull auraflaa/yolf:cpu
docker run -p 5000:5000 -v ./weights:/app/weights auraflaa/yolf:cpu

# GPU (CUDA; under review and testing)
docker pull auraflaa/yolf:gpu
docker run --gpus all -p 5000:5000 -v ./weights:/app/weights auraflaa/yolf:gpu
```

The CUDA image defaults to `YOLF_DEVICE=cuda`. It can still start on a CPU-only host with `-e YOLF_DEVICE=cpu`, but the CPU tag is the smaller, correct choice there. Both images auto-download `YOLF_MODEL` into the weights volume on first start. See [Docker deployment](https://auraflaa.github.io/yolf/quickstart/#3-modality-2-containerized-docker-server-volume-weights) and [Docker Hub tags](https://auraflaa.github.io/yolf/releasing/#docker-hub-tags).

---

## Paradigms

| Paradigm | Class | Strategy | Best for |
|---|---|---|---|
| **Base YOLF** | `YOLF` | Discovery + 640 px coverage grid + uncertainty-driven 320 px zoom + Centrality NMS | General high-resolution imagery with mixed object scales |
| **YOLF-A** | `YOLFA` | Refinement-first target queue, then adaptive residual coverage filling | Crowded scenes where small targets are the priority |
| **YOLF-S** | `YOLFS` | Full static grid, tile-level radius routing, dynamic zoom, single shared NMS | Dedicated small-object domains: aerial, satellite, maritime |

```python
from yolf import YOLF, YOLFA, YOLFS

base = YOLF(model="yolov8x.pt", variant="base")
aggressive = YOLFA(model="yolov8x.pt")
small = YOLFS(model="yolov8x.pt")
```

Or via the CLI:

```bash
yolf predict aerial.jpg --variant base
yolf predict aerial.jpg --variant a
yolf predict aerial.jpg --variant s
```

### What each variant actually changes

- **Base** runs the full coverage grid and targets uncertain priors.
- **YOLF-A** spends its budget on targeted refinement first, then fills remaining uncovered grid cells. It does **not** run DBSCAN clustering.
- **YOLF-S** evaluates a complete static grid with overlap, routes each tile to direct or refinement based on tile-level effective radius, and fuses static + dynamic candidates with one shared Centrality NMS pass.

### Custom detectors and local suppression

YOLF's global stages are detector-independent, but **local tile-level
suppression is model-specific**. YOLO NMS, DETR query selection, segmentation
mask NMS, and custom heads do not share the same semantics. The shipped
adapters cover common runtimes, but a universal detector + local-NMS
combination is not guaranteed.

For a new detector, clone the repository and adapt the adapter + local
post-processing while keeping YOLF's coverage geometry, centrality kernels,
effective-radius routing, and global GNMS. The [adapting detectors
guide](https://auraflaa.github.io/yolf/guide/adapting-detectors/) explains what
to keep, what to replace, and how to validate the integration.

### Named presets

| Preset | Values | Purpose |
|---|---|---|
| `default` | `{}` | Variant defaults |
| `campaign_v3`, `campaign`, `paper`, `reproduce_v3` | `confidence=0.01`, `threshold=0.65` (mapped to `iou_threshold`), `base_pass_iou=0.25`, `gnms_mode=projection` | v3 benchmark operating point |
| `fast` | `max_targets=2`, `target_select=score` | Smaller/faster interactive run |

```python
detector = YOLF(preset="campaign_v3")
detector = YOLF(preset="fast", max_targets=4)   # explicit values win
```

CLI: `yolf predict image.jpg --preset campaign_v3`.

---

## Hyperparameters

Values resolve in this order: explicit API/CLI/HTTP value → named preset →
variant defaults → variant YAML. Canonical names win over aliases.

| Parameter | Default | Purpose |
|---|---|---|
| `confidence` | `0.25` | Final candidate threshold |
| `iou_threshold` | `0.4` | Per-patch detector NMS IoU |
| `base_pass_conf` | `0.05` | Discovery threshold |
| `base_pass_iou` | `0.25` | Discovery NMS IoU |
| `global_nms_threshold` | `0.4` | Fusion/global NMS IoU |
| `grid_size` | `640` | Coverage/static tile size (px) |
| `target_tile_size` | `320` | Zoom crop size (px) |
| `enable_zoom` | `true` | Layer-2 zoom refinement |
| `overlap` | `0.2` base / `0.0` A/S | Tile overlap fraction |
| `max_targets` | `6` | Zoom crop budget |
| `gnms_mode` | `centrality` | Fusion kernel |
| `fusion_centrality_weight` | `0.5` | Centrality/confidence rank weight |

Aliases, variant-specific controls, centrality kernels, routing parameters, and
named presets are in the [full hyperparameter reference](https://auraflaa.github.io/yolf/hyperparameters/).

---

## CLI Reference

| Command | Purpose |
|---|---|
| `yolf predict SOURCE [OPTIONS]` | Single-image inference |
| `yolf serve [OPTIONS]` | Start the REST server |
| `yolf env [--json]` | Hardware/environment diagnostics |
| `yolf docs [TOPIC] [--url]` | Open or print documentation URLs |
| `yolf update [--check\|--yes\|--force\|--json]` | Check PyPI or upgrade |
| `yolf version` / `yolf --version` | Print the package version |
| `yolf help TOPIC` | Layered help |

```bash
yolf predict image.jpg --model yolov8x.pt --device cpu --output output.jpg
yolf predict image.jpg --json | jq '.detections'
yolf serve --host 0.0.0.0 --port 8000 --model yolov8x.pt --device cpu
yolf env --json
```

Global flags: `--debug` for full tracebacks, `--quiet` to suppress non-error
logs. Exit codes: `0` success, `1` runtime/inference error, `2` configuration
or CLI error, `130` interrupt. Full flag tables, the `--json` envelope, and
per-command details are in the [CLI reference](https://auraflaa.github.io/yolf/cli/).

---

## Python API

```python
from yolf import YOLF, YOLFA, YOLFS, detect

# "yolov8x.pt" is an example checkpoint.
detector = YOLF(
    model="yolov8x.pt",
    variant="base",
    confidence=0.25,
    iou_threshold=0.4,
    grid_size=640,
    target_tile_size=320,
    enable_zoom=True,
    device="cpu",
)
result = detector.predict("image.jpg")
print(result.count, result.latency_ms)
result.save("annotated.jpg")
```

`YOLF` is the balanced base class; `YOLFA` and `YOLFS` are the aggressive and
static-first variants. All three share the same interface. `detect(...)` is a
one-shot helper that constructs a detector per call.

| Member | Purpose |
|---|---|
| `predict(source, conf=0.25, iou=0.45)` | Run inference on a path, array, or PIL image |
| `get_config()` | Return the resolved API configuration |
| `get_analytics()` | Return run telemetry history |
| `last_result` | Most recent `DetectionResult` |
| `DetectionResult.count` | Number of detections |
| `DetectionResult.to_dict()` / `to_coco()` / `to_pandas()` | Export records |
| `DetectionResult.save(path)` / `plot()` | Annotated image |

Detector adapters cover Ultralytics YOLO/RT-DETR, Torchvision, Hugging Face,
and custom PyTorch/callable models. See the [API reference](https://auraflaa.github.io/yolf/api/)
for full signatures, `DetectionResult` fields, and adapter contracts.

---

## REST Server

The server fixes the model and device at startup; per-request `model` and
`device` are ignored.

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Run inference |
| `GET /health` | Liveness/readiness |
| `GET /info` | Runtime and model information |
| `GET /metrics` | Prometheus metrics |

`POST /predict` accepts JSON with `image_base64` or a `data:` URL, multipart
file upload, or (when enabled) `image_path` / `image_url`. Request fields can
override inference parameters such as `confidence` and `variant`.

```bash
yolf serve --host 0.0.0.0 --port 8000 --model yolov8x.pt --device cpu
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"image_base64": "...", "confidence": 0.25}'
```

Responses include detections (`box`, `bbox`, `score`, `label`, `class_id`,
`area`), `total_detections`, `timings`, `stats`, and `metadata`. Authentication,
input limits, rate limits, and the full request/response schema are in the
[server API reference](https://auraflaa.github.io/yolf/api/#http-rest-server-api-precedence-hierarchy).

---

## Docker

CPU, CUDA, and ROCm images are built from the included Dockerfiles. The CPU
image is the verified default; the CUDA and ROCm images are under review and
testing.

| Tag | Runtime | Status |
|---|---|---|
| `auraflaa/yolf:cpu`, `:cpu-0.0.1`, `:latest`, `:0.0.1` | CPU | Published / verified |
| `auraflaa/yolf:gpu`, `:gpu-0.0.1`, `:cuda`, `:cuda-0.0.1` | CUDA | Published; under review and testing |

### CPU server

```bash
docker build -f docker/Dockerfile.cpu -t yolf:cpu .
docker run -p 5000:5000 -v "$PWD/weights:/app/weights" yolf:cpu
```

### CUDA server

```bash
docker build -f docker/Dockerfile.gpu -t yolf:gpu .
docker run --gpus all -p 5000:5000 -v "$PWD/weights:/app/weights" yolf:gpu
```

### ROCm server

```bash
docker build -f docker/Dockerfile.rocm -t yolf:rocm .
docker run --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host -p 5000:5000 \
  -v "$PWD/weights:/app/weights" yolf:rocm
```

`docker/Dockerfile.rocm` accepts `--build-arg ROCM_PYTORCH_IMAGE=...` so you can pin a ROCm/PyTorch tag. ROCm exposes the CUDA API; `YOLF_DEVICE=rocm` resolves to `cuda:0`.

Compose uses explicit CPU and GPU profiles so the two base servers cannot fight
over port `5000`:

```bash
docker compose -f docker/docker-compose.yml --profile cpu up -d
docker compose -f docker/docker-compose.yml --profile gpu up -d
```

### Environment

| Variable | Default | Meaning |
|---|---|---|
| `YOLF_MODEL` | `yolov8x.pt` (example) | Checkpoint downloaded into `/app/weights`; override with your model |
| `YOLF_DEVICE` | `cpu` / `cuda` / `rocm` by image | Device string |
| `YOLF_VARIANT` | `base` | Baseline variant |
| `YOLF_SERVER_PORT` | `5000` | Container port |
| `YOLF_SERVER_THREADS` | `4` | Gunicorn threads |
| `YOLF_SERVER_TIMEOUT` | `300` | Gunicorn timeout |
| `YOLF_SERVER_API_KEY` | unset | API auth |
| `YOLF_SERVER_RATE_LIMIT` | `120` | Requests/minute/client |
| `YOLF_MAX_UPLOAD_BYTES` | 32 MiB | Request body cap |
| `YOLF_MAX_IMAGE_PIXELS` | 100 MP | Decoded-image cap |
| `YOLF_ALLOW_LOCAL_PATHS` | false | Permit `image_path` |
| `YOLF_ALLOW_REMOTE_IMAGES` | false | Permit `image_url` |
| `YOLF_ALLOWED_HOSTS` | unset | Remote host allowlist |

The CPU, CUDA, and ROCm images run one Gunicorn worker with multiple threads. Scale horizontally with multiple containers rather than increasing workers, because the model and metrics state are in-process.

---

## Devices and Platforms

> **Status:** only CPU and OpenVINO CPU are verified. The other rows are under
> review and testing; see [Backend validation](https://auraflaa.github.io/yolf/guide/backend-validation/).
> Auto-selection is best-effort routing, not a validation claim.

| Platform | Backend | Device string | Status | Notes |
|---|---|---|---|---|
| Any platform | CPU | `cpu` | **Verified** | Always available with PyTorch |
| Intel GPU/CPU | OpenVINO | `openvino`, `intel:cpu`, `openvino:cpu` | **CPU verified**; GPU under review | Ultralytics checkpoints only; exports IR on first use |
| NVIDIA GPU | CUDA | `cuda`, `cuda:0`, `cuda:1` | Under review and testing | Requires a CUDA PyTorch build |
| AMD GPU | ROCm/HIP | `rocm`, `hip`, `amd`, `cuda` | Under review and testing | ROCm exposes the CUDA API; `rocm` fails fast if no HIP build/device |
| Apple Silicon | MPS | `mps` | Under review and testing | Requires an MPS-enabled PyTorch build |
| Intel Arc/Data Center GPU | XPU | `xpu`, `xpu:0` | Under review and testing | Requires an XPU-enabled PyTorch build |
| Qualcomm Adreno / other DX12 GPU | DirectML | `qualcomm`, `dml`, `directml`, `adreno`, `privateuseone:0` | Under review and testing | Windows + `torch-directml`; Qualcomm aliases select the matching adapter |

Runtime selection is separate from device selection:

| Runtime | Model | `backend` | `provider` |
|---|---|---|---|
| PyTorch / Ultralytics | `.pt`, Ultralytics `.onnx` | `auto` or `ultralytics` | - |
| ONNX Runtime | `.onnx`, `.ort` | `onnxruntime` | `cpu`, `cuda`, `tensorrt`, `openvino`, `dml`, `coreml`, `qnn`, `rocm` |
| TensorRT engine | `.engine`, `.plan` | `tensorrt` | - |
| Intel OpenVINO | IR directory | `openvino` | - |
| Rockchip RKNN | `.rknn` | `rknn` | - |

```python
from yolf import YOLF

# Jetson TensorRT engine
YOLF(model="weights/yolov8s.engine", backend="tensorrt", device="cuda")

# Portable ONNX Runtime
YOLF(model="weights/yolov8s.onnx", backend="onnxruntime", provider="cuda")

# Intel OpenVINO
YOLF(model="weights/yolov8s_openvino_model", backend="openvino", device="intel:gpu")
```

`backend="auto"` picks ONNX Runtime for `.onnx` when installed, TensorRT for
`.engine`/`.plan`, OpenVINO for IR directories, RKNN for `.rknn`, and
Ultralytics for `.pt`. See [Edge deployment](https://auraflaa.github.io/yolf/guide/edge-deployment/)
for Jetson, RK3588, CoreML, QNN, DirectML, export commands, and benchmarking.

Auto-selection order: CUDA/ROCm → Apple MPS → Intel XPU → OpenVINO GPU → DirectML → CPU.

### Fallback vs fail-fast

- Explicit `cuda`, `mps`, and `xpu` requests warn and fall back if the backend is unavailable.
- Explicit `intel:gpu`, `rocm`, `dml`, and `qualcomm` requests **fail fast** with a `HardwareDeviceError` and remediation instead of silently running on CPU.
- `openvino` automatically selects `intel:gpu` when a GPU plugin exists and `intel:cpu` otherwise.
- Auto-selection never chooses OpenVINO CPU, because PyTorch CPU is the better default there.
- Torchvision, Hugging Face, and custom PyTorch adapters reject `intel:*`; OpenVINO execution is only implemented for Ultralytics checkpoints.

Inspect the active backend:

```bash
yolf env
yolf env --json
```

Key diagnostics include `accelerator`, `active_device`, `device_name`, `cuda_available`, `rocm_available`, `rocm_version`, `mps_available`, `xpu_available`, `openvino_available`, `openvino_devices`, `directml_available`, `directml_devices`, `qualcomm_gpu_available`, and `inference_backends` (ONNX Runtime providers, TensorRT, OpenVINO, and RKNN).

### Install notes

```bash
# NVIDIA CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# AMD ROCm
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.2

# Intel XPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu

# Apple Silicon / CPU
pip install torch torchvision

# Windows DirectML (Qualcomm Adreno / DX12)
pip install "yolf[directml]"
```

Exact wheel URLs depend on your driver and PyTorch release; use the selector at <https://pytorch.org/get-started/locally/>.

---

## Outputs and Telemetry

| Output | How to get it |
|---|---|
| `[x1, y1, x2, y2]` boxes + scores + labels | `result.boxes`, `result.scores`, `result.labels` |
| List of dictionaries | `result.to_dict()` |
| pandas DataFrame | `result.to_pandas()` (`yolf[bench]`) |
| COCO-style records (`xywh`) | `result.to_coco()` |
| Evaluation wrapper | `result.to_evaluation()` |
| Annotated image | `result.plot()`, `result.save(path)` |
| JSON envelope | CLI `--json` |
| REST JSON | `POST /predict` |

COCO area buckets use pixel areas: small `< 1024`, medium `1024–9216`, large `> 9216`. `pixels_processed` is the sum of detector input tile areas, so `pixel_amplification` can exceed 1 when zoom crops are used.

---

## Supported Inputs and Models

- **Images:** JPEG, PNG, BMP, TIFF, WebP; file paths, URLs, base64/data URIs, PIL Images, and OpenCV BGR NumPy arrays.
- **Ultralytics:** YOLOv5/v8/v9/v10/YOLO11, YOLO-World, RT-DETR; `.pt`, `.onnx`, `.engine`, and OpenVINO IR.
- **Torchvision:** Faster R-CNN, RetinaNet, SSD/SSDlite, FCOS, and custom detection modules.
- **Hugging Face:** DETR, Deformable DETR, YOLOS, and other object-detection architectures.
- **Outputs:** boxes, scores, labels, class IDs, DataFrames, COCO-style prediction records, annotated images.

The package does not bundle model weights. Checkpoints are resolved from an explicit path, `YOLF_WEIGHTS_DIR`, `WEIGHTS_DIR`, `./weights`, `~/.cache/yolf/weights`, or an auto-download for recognized Ultralytics names.

---

## Reproducibility and Benchmarks

The `campaign_v3`/`paper` preset captures the v3 operating point:

```bash
yolf predict image.jpg --preset campaign_v3 --device cpu
```

Benchmark protocols, result ledgers, and caveats live under [`benchmarks/`](benchmarks/) and the [Benchmarking guide](https://auraflaa.github.io/yolf/benchmarking/). Named presets are defaults, not magic: explicit values always override them.

The public package intentionally excludes the research-only oracle/debug trace harness and ground-truth seeding helpers from the internal research branches. Those tools require dataset ground truth and are not part of production inference. The public `--diagnostics` switch only adds YOLF-S routing provenance (static tiles/radii, dynamic crops, and per-detection routes).

---

## Updating

YOLF updates only when you ask it to:

```bash
yolf update --check      # report installed vs latest
yolf update              # confirm, then upgrade
yolf update --yes        # non-interactive
yolf update --json       # machine-readable status
```

The updater runs `python -m pip install --upgrade yolf` in the environment that
owns the `yolf` executable. It never modifies an editable checkout. Update
checks cache for 24 hours and can be disabled with `YOLF_UPDATE_CHECK=0`. See
[Updating YOLF](https://auraflaa.github.io/yolf/updating/) for cache paths and
production pinning guidance.

Releases are tag-driven and explicit; commits, pushes, and PR merges do not
publish packages or Docker images. See [Releasing](https://auraflaa.github.io/yolf/releasing/).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `MissingDependencyError: yolf[detect]` | `pip install "yolf[detect]"` |
| CUDA requested but not available | Install a CUDA PyTorch build or use `--device cpu`; auto-selection also works |
| `OPENVINO_GPU_UNAVAILABLE` | Install `yolf[openvino]`, update the Intel GPU driver, or use `--device intel:cpu` |
| `ONNXRUNTIME_NOT_INSTALLED` | `pip install "yolf[onnx]"`; use an NVIDIA ONNX Runtime build on Jetson |
| `ONNX_PROVIDER_UNAVAILABLE` | Install an ONNX Runtime wheel/build with the requested provider, or use `provider="cpu"` to diagnose |
| `TENSORRT_NOT_INSTALLED` | Use the TensorRT runtime from JetPack, or install a matching TensorRT wheel |
| `RKNN_NOT_INSTALLED` | Install `rknn-toolkit-lite2` on the RK3588/RK3588S board |
| `ROCM_UNAVAILABLE` | Install a ROCm PyTorch build; verify with `rocminfo` and `yolf env` |
| `DIRECTML_NOT_INSTALLED` / `QUALCOMM_GPU_UNAVAILABLE` | Windows + `pip install "yolf[directml]"`; update the Adreno driver |
| `DEVICE_UNSUPPORTED` for Torchvision/HF | OpenVINO is Ultralytics-only; use CPU/CUDA/MPS/XPU/DirectML |
| `to_pandas()` fails | `pip install "yolf[bench]"` |
| Server rejects `image_path` / `image_url` | Enable `--allow-local-paths` / `--allow-remote-images` with the appropriate allowlists |
| `TILE_BUDGET_TOO_SMALL` | Increase `--max-patch` or reduce the coverage grid |
| JSON output includes progress bars | Upgrade to the current release; `--json` redirects backend stdout to stderr |
| `yolf update` says "Could not check PyPI" | Verify network access; update manually with `python -m pip install --upgrade yolf` |
| `yolf update` refuses in CI | Re-run with `--yes` for non-interactive upgrades, or update in the deployment pipeline |

Error codes and remediation strings are documented in [Errors](https://auraflaa.github.io/yolf/errors/) and [Troubleshooting](https://auraflaa.github.io/yolf/troubleshooting/).

---

## Documentation

Comprehensive guides, API references, and deployment manuals are available on GitHub Pages:

👉 **[https://auraflaa.github.io/yolf/](https://auraflaa.github.io/yolf/)**

- [Quickstart Guide](https://auraflaa.github.io/yolf/quickstart/)
- [Python API Reference](https://auraflaa.github.io/yolf/api/)
- [CLI Reference](https://auraflaa.github.io/yolf/cli/)
- [System Architecture](https://auraflaa.github.io/yolf/architecture/)
- [Hardware Acceleration](https://auraflaa.github.io/yolf/guide/hardware/)
- [Troubleshooting & Errors](https://auraflaa.github.io/yolf/errors/)

---

## Contributing

We welcome community contributions, bug reports, and suggestions. Development happens on the `dev` branch; pull requests target `dev`, and maintainers promote tested changes to `main`. Please read our [Contributing Guidelines](CONTRIBUTING.md) and [Code of Conduct](CODE_OF_CONDUCT.md) before submitting pull requests.

---

## License

YOLF is open-source software licensed under the [Apache 2.0 License](LICENSE).
