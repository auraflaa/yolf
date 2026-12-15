<h1 align="center">YOLF — You Only Look Focused</h1>

<h3 align="center">Adaptive Small-Object Detection for High-Resolution Imagery</h3>

<p align="center">
  <a href="https://pypi.org/project/yolf/"><img src="https://img.shields.io/pypi/v/yolf?color=0073B7&logo=pypi&logoColor=white" alt="PyPI"></a>
  <a href="https://pepy.tech/projects/yolf"><img src="https://static.pepy.tech/badge/yolf" alt="Downloads"></a>
  <a href="https://hub.docker.com/r/priyangshuxmukherjee/yolf"><img src="https://img.shields.io/badge/Docker-yolf-2496ED?logo=docker&logoColor=white" alt="Docker Hub"></a>
  <a href="https://auraflaa.github.io/yolf/"><img src="https://img.shields.io/badge/Docs-GitHub_Pages-7C3AED?logo=materialformkdocs&logoColor=white" alt="Documentation"></a>
  <a href="https://auraflaa.github.io/yolf/installation/"><img src="https://img.shields.io/badge/Python-3.9+-10B981?logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/auraflaa/yolf/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-D97706?logo=apache&logoColor=white" alt="License: Apache-2.0"></a>
</p>

<p align="center">
  <a href="https://www.kaggle.com/code/priyangshumukherjee/yolf-quickstart-adaptive-small-object-detection"><img src="https://img.shields.io/badge/Quickstart-Open_in_Kaggle-20BEFF?logo=kaggle&logoColor=white" alt="Open in Kaggle"></a>
  <a href="https://colab.research.google.com/github/auraflaa/yolf/blob/main/notebooks/yolf_quickstart.ipynb"><img src="https://img.shields.io/badge/Quickstart-Open_in_Colab-F9AB00?logo=googlecolab&logoColor=white" alt="Open in Colab"></a>
  <a href="https://arxiv.org/abs/2612.08125"><img src="https://img.shields.io/badge/arXiv-2612.08125-B31B1B?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://medium.com/@priyangshumukherjee07/introducing-yolf-keep-the-detector-change-where-it-looks-01922360933b"><img src="https://img.shields.io/badge/Blog-Medium-000000?logo=medium&logoColor=white" alt="Blog"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#installation">Install</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#interactive-notebooks">Notebooks</a> ·
  <a href="#paradigms">Variants</a> ·
  <a href="#python-api">API</a> ·
  <a href="#devices-and-platforms">Backend status</a> ·
  <a href="#documentation">Docs</a>
</p>

> **Model examples:** checkpoint names in commands are illustrative
> placeholders. YOLF is model-agnostic; pass any supported detector checkpoint.
> The media examples below were generated with Base YOLF using **YOLO26s**.
>
> **Runtime support:** CPU, OpenVINO CPU/GPU, Intel XPU, NVIDIA CUDA,
> ONNX Runtime, and native TensorRT are supported. ROCm, MPS, Windows
> DirectML, Core ML, QNN, RKNN, LiteRT/TFLite, NCNN, and OpenVINO NPU are in preview. See
> [Runtime support](https://auraflaa.github.io/yolf/guide/backend-validation/).

<p align="center">
  <img src="https://auraflaa.github.io/yolf/assets/yolf-banner.jpg" alt="Base YOLF (YOLO26s) detections at a VisDrone intersection with cars, pedestrians, and a motorcycle" width="100%">
</p>

<p align="center">
  <sub>Base YOLF detections at a VisDrone intersection (cars, pedestrians, and a motorcycle) using compact <strong>YOLO26s</strong>. Source: <a href="https://github.com/VisDrone/VisDrone-Dataset">VisDrone dataset</a>; consult its terms before redistribution. <a href="https://auraflaa.github.io/yolf/assets/ATTRIBUTION.txt">Media attribution</a>.</sub>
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
  <img src="https://auraflaa.github.io/yolf/assets/yolf-demo.gif" alt="Animated Base YOLF (YOLO26s) pipeline on a VisDrone aerial highway scene: global discovery pass in blue (11 detections), sliding static coverage grid, 4 dynamic targeted zoom crops, and geometry-aware fusion converging to 20 green final detections" width="100%">
</p>

<p align="center">
  <sub>Literal Base YOLF (<strong>YOLO26s</strong>) execution trace on a VisDrone aerial highway scene: <strong>blue</strong> temporary detections from the global discovery pass (11 objects, 1 person) and sliding coverage/zoom windows, <strong>dashed red</strong> suppressed duplicates during geometry-aware fusion (67 removed), and <strong>green</strong> final converged detections (20 objects, 8 people). Source: <a href="https://github.com/VisDrone/VisDrone-Dataset">VisDrone dataset</a>; consult its terms before redistribution. <a href="https://auraflaa.github.io/yolf/assets/ATTRIBUTION.txt">Media attribution</a>.</sub>
</p>

---

## Benchmarks

Evaluated with fixed defaults across five imaging domains and five detector architectures without retraining or per-dataset tuning (`FP32`, `640 px` inputs, `conf = 0.01`, `overlap = 0.20`, `K <= 8` zoom crops).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://auraflaa.github.io/yolf/assets/yolf-benchmarks-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="https://auraflaa.github.io/yolf/assets/yolf-benchmarks.png">
    <img src="https://auraflaa.github.io/yolf/assets/yolf-benchmarks.png" alt="YOLF benchmark comparison across VisDrone-val, MOT17Det, KITTI, FLIR Thermal, and VisDrone seam fragmentation" width="100%">
  </picture>
</p>

Under fixed `640 px` inputs, YOLF leads all five evaluated detector architectures (`100%` bootstrap win probability, `P(ΔAP > 0) = 1.000` over 1,000 resamples vs. every comparator) and all five imaging domains (`YOLF-A` leads all 5; base `YOLF` leads 4 and ties `GOIS` on AI-TOD v2), while cutting tile-seam fragments by **2.6×** (`9.3%` vs. `24.2%` FSR) and avoiding the large-object collapse of uniform slicing on COCO val2017 and MOT17Det.

See the full **[Benchmarks](https://auraflaa.github.io/yolf/benchmarks/)** for all five domains, dynamic single-pass scaling (`SP-1280`–`SP-2560`), T4 latency & VRAM, 95% bootstrap CIs, COCO val2017 control, 13-rule controlled reconciliation, and kernel/zoom ablations — including operating regimes where scaled single-pass inference remains preferable.

---

## Key Features

- **Training-free:** works with existing Ultralytics YOLO/RT-DETR checkpoints, Torchvision detectors, Hugging Face detectors, RF-DETR, Roboflow Inference, MMDetection, Detectron2, and custom PyTorch modules.
- **Model-agnostic core, adapter-based detector:** YOLF owns coverage, routing, spatial trust, and global fusion; the detector adapter owns local decode/NMS. If your model's tile post-processing differs, adapt that layer and keep the YOLF components.
- **Adaptive refinement:** discovery priors decide which regions receive expensive 320 px zoom crops.
- **Boundary-aware fusion:** global fusion, grid-edge dropping, and fragment suppression resolve partial and duplicate detections.
- **Three paradigms:** balanced base YOLF, refinement-first YOLF-A, and static-first YOLF-S.
- **Three execution modes:** Python API, CLI, and a container-friendly REST server.
- **Hardware aware:** CPU, Intel OpenVINO CPU/GPU, Intel XPU, NVIDIA CUDA, ONNX Runtime, and native TensorRT are supported. AMD ROCm, Apple MPS, Windows DirectML, Core ML, Qualcomm QNN, and Rockchip RKNN are in preview.
- **Structured output:** `DetectionResult` objects, JSON envelopes, pandas DataFrames, COCO-style records, and annotated images.

---

## Launch Film

<p align="center">
  <a href="https://www.youtube.com/watch?v=V5PcCd1wqD8">
    <img src="https://auraflaa.github.io/yolf/assets/yolf-launch-thumbnail.png" alt="Introducing YOLF — High-Resolution Object Detection Without Retraining" width="100%">
  </a>
</p>

<p align="center">
  <sub><strong>Launch Film (0:50):</strong> <a href="https://www.youtube.com/watch?v=V5PcCd1wqD8">Watch on YouTube (4K60)</a> or <a href="https://auraflaa.github.io/yolf/#watch-the-launch-film-050">play inline in the docs</a>.</sub>
</p>


---

## How It Works

### 1. Global discovery

Base YOLF and YOLF-A pass the full image once to the detector at a low discovery confidence (`base_pass_conf`, default `0.05`). These detections are **priors for tiling**, not final output. A prior below the final `confidence` can still seed a zoom window, but it is filtered out before the result is returned. YOLF-S skips this downscaled pass.

### 2. Coverage grid

The image is divided into native-resolution tiles (`grid_size`, default `640` px) with optional overlap (`overlap`, default `0.2` for base). The grid guarantees coarse coverage. `grid: false` is an ablation that removes the coverage grid and leaves only the discovery pass plus targeted windows.

### 3. Targeted refinement

YOLF builds a target queue from the discovery priors. By default (`target_select: uncertain`) it groups uncertain, small, or low-score priors into coverage windows and places up to `max_targets` (default `6`) zoom windows of `target_tile_size` (default `320` px). `target_select: effective_radius` (or `--preset effective_radius`) uses confidence-sorted placement with Effective Radius placed-tile suppression, and `target_select: score` keeps the legacy score-ordered FRS queue.

### 4. Scale-aware filtering and fusion

Zoom detections are filtered for truncated border fragments and oversized boxes (`zoom_filter`, `zoom_max_box`, `edge_px`). All candidates are then merged with **global fusion** (`fusion: centrality_nms`, `global_nms_threshold`, `fusion_centrality_weight`). YOLF-v3 additionally drops boxes cut by inner grid seams (`grid_edge_drop`) and fused boxes contained inside trusted base-pass boxes (`fragment_contain`).

### 5. Telemetry

`DetectionResult` reports detection counts, confidence statistics, COCO size buckets (< 32², 32²–96², > 96² px), density per megapixel, coverage ratio, latency/FPS, tiles evaluated, zoom crops, total patches, pixels processed, and pixel amplification.

---

## Installation

```bash
# Core package: CLI, configuration, and evaluation library
pip install yolf

# Detector stack, Python API, and CLI inference
pip install "yolf[detect]"

# REST inference server
pip install "yolf[detect,server]"
```

The core package is import-light. The detector stack stays optional because it
is large and platform-specific. Package versions and container tags derive from
the same Git release tag.

### Runtime installation

| Runtime | Install |
|---|---|
| Python API and CLI | `pip install "yolf[detect]"` |
| REST server | `pip install "yolf[detect,server]"` |
| NVIDIA CUDA | Matching CUDA PyTorch build; no YOLF extra |
| AMD ROCm | Matching ROCm PyTorch build; no YOLF extra |
| Apple MPS | Standard PyTorch on macOS; no YOLF extra |
| Intel XPU | Matching XPU PyTorch build; no YOLF extra |
| Intel OpenVINO CPU/GPU | `pip install "yolf[detect,openvino]"` |
| ONNX Runtime | `pip install "yolf[detect,onnx]"` for CPU; use the matching provider wheel for GPU/NPU |
| Windows DirectML | `pip install "yolf[detect,directml]"` |
| Hugging Face detectors | `pip install "yolf[detect,hf]"` |
| TensorRT | JetPack or a matching TensorRT wheel; no YOLF extra |
| Rockchip RKNN | `rknn-toolkit-lite2` from Rockchip; no YOLF extra |
| LiteRT / TFLite (Coral Edge TPU) | `pip install ai-edge-litert` |
| NCNN (ARM / Raspberry Pi) | `pip install ncnn` |
| Apple CoreML | macOS `onnxruntime`; no YOLF extra |
| Qualcomm QNN | `onnxruntime-qnn`; no YOLF extra |

There is no `yolf[cuda]`, `yolf[rocm]`, or `yolf[xpu]` extra because those
runtimes come from the PyTorch build. OpenVINO, ONNX Runtime, DirectML, and
Hugging Face are YOLF extras because they add optional Python packages. Runtime
extras are additive: install them with `detect` unless that stack is already
present. For a GPU/NPU ONNX Runtime provider, install `yolf[detect]` plus the
matching provider wheel instead of the CPU `onnx` extra.

Official runtime setup, conversion, and provider documentation is linked from
[Runtime support](https://auraflaa.github.io/yolf/guide/backend-validation/#runtime-references).


### Agent skill

Install the YOLF skill so a compatible coding agent can set up and operate the
package for you:

```bash
npx skills add auraflaa/yolf@yolf
```

The skill is a single `SKILL.md` with no helper scripts. It walks a compatible
agent through checking the environment, installing the right `yolf` extra,
verifying hardware, and running a smoke test before inference. It lives in
[`skills/yolf`](https://github.com/auraflaa/yolf/tree/main/skills/yolf). See [Agent skill](https://auraflaa.github.io/yolf/guide/agent-skill/)
for install and manual-copy instructions.

Calling `YOLF(...)` without the detector extra raises `MissingDependencyError` with the exact install command instead of an import traceback.

---

## Quickstart

### Python API

```python
from yolf import YOLF

# 1. Initialize a detector with frozen weights.
# "yolo26s.pt" is an example checkpoint; CPU, CUDA, XPU, and OpenVINO CPU/GPU are supported.
detector = YOLF(model="yolo26s.pt", device="cpu")

# 2. Run adaptive inference
results = detector.predict("high_resolution_image.jpg")

# 3. Inspect detections and telemetry
print(f"Detections: {results.count}")
print(f"Small-object ratio: {results.small_object_ratio:.2%}")
print(f"Latency: {results.latency_ms:.1f} ms")
print(f"Tiles: {results.tiles_evaluated}, zooms: {results.zoom_crops}")

# 4. Export
results.save("annotated_output.jpg")
df = results.to_pandas()          # requires pandas
coco = results.to_coco()          # COCO-style prediction records
records = results.to_dict()       # box + bbox + score + label + class_id + area
```

Reuse the detector instance for multiple images. `model` is required; YOLF
never chooses a checkpoint on your behalf. The one-shot helper constructs a new
detector each call and therefore reloads the model:

```python
from yolf import detect

results = detect("image.jpg", model="yolo26s.pt", variant="base")
```

### CLI

```bash
# --model is required; there is no default checkpoint.
# Annotated image
yolf predict image.jpg --model yolo26s.pt --device cpu --output output.jpg

# Machine-readable JSON on stdout (logs stay on stderr)
yolf predict --model yolo26s.pt image.jpg --json | jq '.detections'

# Small-object aerial preset on supported OpenVINO CPU
yolf predict --model yolo26s.pt aerial.tif --variant s --device intel:cpu

# Launch the REST server (local only)
yolf serve --model yolo26s.pt --host 127.0.0.1 --port 8000 --variant base --device cpu
```

### Server

```bash
yolf serve --host 127.0.0.1 --port 8000 --model yolo26s.pt --device cpu
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"image_base64": "...", "confidence": 0.25}'
```

The CLI default host is `127.0.0.1` for local-only access. Pass `--host 0.0.0.0` explicitly to accept remote connections, and add
`--api-key` before exposing the server beyond localhost.

### Docker

Docker server images are published by the manual Release workflow from a
`v*` tag. CPU and OpenVINO CPU images are supported; CUDA, ROCm, OpenVINO GPU,
and Intel XPU images are preview. Build commands, Compose profiles, and
environment variables are in the Docker section below.

### Interactive Notebooks

Run YOLF directly on **Kaggle** or **Google Colab**:

| Notebook | Focus | Hardware | Kaggle | Colab |
|---|---|---|---|---|
| `yolf_quickstart.ipynb` | Quickstart, variants, Python/CLI API, presets & kernels | GPU (T4) | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/priyangshumukherjee/yolf-quickstart-adaptive-small-object-detection) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/auraflaa/yolf/blob/main/notebooks/yolf_quickstart.ipynb) |
| `high_res_detection_analysis.ipynb` | Multi-strategy slicing, tradeoffs & failure analysis | GPU (T4) | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/priyangshumukherjee/high-res-detection-tradeoffs-and-failure-analysis) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/auraflaa/yolf/blob/main/notebooks/high_res_detection_analysis.ipynb) |
| `yolf_production_guide.ipynb` | CPU/GPU/ONNX/OpenVINO runtimes, batching & REST serving | GPU (T4) | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/priyangshumukherjee/yolf-in-production-runtimes-and-rest-serving) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/auraflaa/yolf/blob/main/notebooks/yolf_production_guide.ipynb) |
| `yolf_cpu_edge_guide.ipynb` | CPU-only ONNX, OpenVINO, and latency-budget tuning | CPU | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/priyangshumukherjee/yolf-on-cpu-and-edge-onnx-and-openvino-guide) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/auraflaa/yolf/blob/main/notebooks/yolf_cpu_edge_guide.ipynb) |

---

## Paradigms

| Paradigm | Class | Strategy | Best for |
|---|---|---|---|
| **Base YOLF** | `YOLF` | Discovery + 640 px coverage grid + uncertainty-driven 320 px zoom + global fusion | General high-resolution imagery with mixed object scales |
| **YOLF-A** | `YOLFA` | Refinement-first target queue, then adaptive residual coverage filling | Crowded scenes where small targets are the priority |
| **YOLF-S** | `YOLFS` | Full static grid, tile-level radius routing, dynamic zoom, single shared NMS | Dedicated small-object domains: aerial, satellite, maritime |

```python
from yolf import YOLF, YOLFA, YOLFS

base = YOLF(model="yolo26s.pt", variant="base")
aggressive = YOLFA(model="yolo26s.pt")
small = YOLFS(model="yolo26s.pt")
```

Or via the CLI:

```bash
yolf predict --model yolo26s.pt aerial.jpg --variant base
yolf predict --model yolo26s.pt aerial.jpg --variant a
yolf predict --model yolo26s.pt aerial.jpg --variant s
```

### What each variant actually changes

- **Base** runs the full coverage grid and targets uncertain priors.
- **YOLF-A** spends its budget on targeted refinement first, then fills remaining uncovered grid cells. It does **not** run DBSCAN clustering.
- **YOLF-S** evaluates a complete static grid with overlap, routes each tile to direct or refinement, and fuses static + dynamic candidates with one shared global fusion pass.

### Custom detectors and local suppression

YOLF's global stages are detector-independent, but **local post-processing is
model-specific**. The default supported path is NMS-based detectors. End-to-end
or set-prediction models are supported when their library already handles the
local decode and selection.

Keep the library's local NMS or post-processing in the adapter; YOLF owns
coverage, zoom placement, and global fusion. See the
[Custom models guide](https://auraflaa.github.io/yolf/guide/custom-models/) for
the supported library boundary and validation checklist.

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
| `max_det` | `300` | Detector cap per crop; use `500` to match baseline runs |
| `gnms_mode` | `centrality` | Fusion ranking kernel: `centrality`, `projection`, `corridor`, `gaussian`, `inner_edge_cdf`, or `super_gaussian` |
| `grid_placement` | `edge_clipped` | Coverage tile border handling: `edge_clipped` or `boundary_shifted` |
| `fusion_centrality_weight` | `0.5` | Balance between spatial trust and confidence |

Aliases, variant controls, routing parameters, and named presets are in the
[full hyperparameter reference](https://auraflaa.github.io/yolf/hyperparameters/).

---

## CLI Reference

| Command | Purpose |
|---|---|
| `yolf predict SOURCE --model MODEL [OPTIONS]` | Single-image inference |
| `yolf serve [OPTIONS]` | Start the REST server |
| `yolf env [--json]` | Hardware/environment diagnostics |
| `yolf docs [TOPIC] [--url]` | Open or print documentation URLs |
| `yolf update [--check\|--yes\|--force\|--json]` | Check PyPI or upgrade |
| `yolf version` / `yolf --version` | Print the package version |
| `yolf help TOPIC` | Layered help |

```bash
yolf predict image.jpg --model yolo26s.pt --device cpu --output output.jpg
yolf predict --model yolo26s.pt image.jpg --json | jq '.detections'
yolf serve --host 127.0.0.1 --port 8000 --model yolo26s.pt --device cpu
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

# "yolo26s.pt" is an example checkpoint.
detector = YOLF(
    model="yolo26s.pt",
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
yolf serve --host 127.0.0.1 --port 8000 --model yolo26s.pt --device cpu
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"image_base64": "...", "confidence": 0.25}'
```

The CLI default host is `127.0.0.1` for local-only access. Pass `--host 0.0.0.0` explicitly to accept remote connections, and add
`--api-key` before exposing the server beyond localhost.

Responses include detections (`box`, `bbox`, `score`, `label`, `class_id`,
`area`), `total_detections`, `analytics`, `effective_parameters`, `timings`,
`stats`, and `diagnostics`. Authentication, input limits, rate limits, and the
full request/response schema are in the
[server API reference](https://auraflaa.github.io/yolf/api/#http-rest-server-api-precedence-hierarchy).

---

## Docker

Prebuilt multi-runtime server images live on Docker Hub under [`priyangshuxmukherjee/yolf`](https://hub.docker.com/r/priyangshuxmukherjee/yolf) (and are mirrored to `ghcr.io/auraflaa/yolf` on CI releases) and run on **Windows (Docker Desktop / WSL2), macOS, and Linux** without cloning any source repository. A standalone PyPI-backed `docker/Dockerfile` is also included (`pip install "yolf[detect,server]"`).

| Image tag | Runtime | Platform(s) | Status |
|---|---|---|---|
| `priyangshuxmukherjee/yolf:latest` / `:1.0.7` | CPU | `linux/amd64` (`linux/arm64` coming soon) | **Live** |
| `priyangshuxmukherjee/yolf:gpu` | NVIDIA CUDA | `linux/amd64` | Coming soon |
| `priyangshuxmukherjee/yolf:rocm` | AMD ROCm | `linux/amd64` | Coming soon (preview) |
| `priyangshuxmukherjee/yolf:openvino` | Intel OpenVINO CPU/GPU | `linux/amd64` | Coming soon (preview) |
| `priyangshuxmukherjee/yolf:xpu` | Intel Arc / Data Center GPU | `linux/amd64` | Coming soon (preview) |

Every image requires `YOLF_MODEL`. It downloads that checkpoint into `/app/weights` on first start; mount a named Docker volume (`yolf_weights:/app/weights`) or host path to reuse checkpoints across containers on any OS. There is no bundled or default checkpoint.

### CPU server (Windows / macOS / Linux)

```bash
# Linux / macOS
docker run -p 5000:5000 \
  -e YOLF_MODEL=yolo26s.pt \
  -v yolf_weights:/app/weights \
  priyangshuxmukherjee/yolf:latest
```

```powershell
# Windows PowerShell
docker run -p 5000:5000 `
  -e YOLF_MODEL=yolo26s.pt `
  -v yolf_weights:/app/weights `
  priyangshuxmukherjee/yolf:latest
```

### CUDA server (Linux / Windows WSL2 with NVIDIA GPU)

```bash
docker run --gpus all -p 5000:5000 \
  -e YOLF_MODEL=yolo26s.pt \
  -v yolf_weights:/app/weights \
  priyangshuxmukherjee/yolf:gpu
```

### ROCm server

```bash
docker build -f docker/Dockerfile.rocm -t yolf:rocm .
docker run --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host -p 5000:5000 \
  -e YOLF_MODEL=yolo26s.pt \
  -v "$PWD/weights:/app/weights" yolf:rocm
```

`docker/Dockerfile.rocm` accepts `--build-arg ROCM_PYTORCH_IMAGE=...` so you can pin a ROCm/PyTorch tag. ROCm exposes the CUDA API; `YOLF_DEVICE=rocm` resolves to `cuda:0`.

### OpenVINO server

The OpenVINO image uses `YOLF_DEVICE=intel:cpu` by default and installs the
OpenVINO runtime. It serves an OpenVINO export of `YOLF_MODEL`.

```bash
docker build -f docker/Dockerfile.openvino -t yolf:openvino .
docker run -p 5000:5000 \
  -e YOLF_MODEL=yolo26s.pt \
  -v "$PWD/weights:/app/weights" yolf:openvino
```

For an Intel GPU, expose the render device and switch the device string:

```bash
docker run --device=/dev/dri -p 5003:5000 \
  -e YOLF_DEVICE=intel:gpu \
  -e YOLF_MODEL=yolo26s.pt \
  -v "$PWD/weights:/app/weights" yolf:openvino
```

### Intel XPU server

```bash
docker build -f docker/Dockerfile.xpu -t yolf:xpu .
docker run --device=/dev/dri -p 5004:5000 \
  -e YOLF_MODEL=yolo26s.pt \
  -v "$PWD/weights:/app/weights" yolf:xpu
```

The XPU PyTorch wheels bring the oneAPI runtime; the host supplies the GPU
driver and `/dev/dri`.

### Compose profiles

Each runtime has its own profile. Compose requires `YOLF_MODEL`; no checkpoint
is defaulted. Run one profile at a time unless you change the host port,
because the CPU and OpenVINO profiles both bind host port `5000`:

```bash
export YOLF_MODEL=yolo26s.pt
docker compose -f docker/docker-compose.yml --profile cpu up -d
docker compose -f docker/docker-compose.yml --profile gpu up -d
docker compose -f docker/docker-compose.yml --profile openvino up -d
docker compose -f docker/docker-compose.yml --profile openvino-gpu up -d
docker compose -f docker/docker-compose.yml --profile xpu up -d
```

The GPU profile starts Base, A, and S servers on ports `5000`-`5002`. The
OpenVINO GPU and XPU profiles use ports `5003` and `5004`.

### Environment

| Variable | Default | Meaning |
|---|---|---|
| `YOLF_MODEL` | **required** | Checkpoint path or name downloaded into `/app/weights`; there is no default |
| `YOLF_DEVICE` | Runtime-specific: `cpu`, `cuda`, `rocm`, `intel:cpu`, or `xpu` | Device string |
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

Every image runs one Gunicorn worker with multiple threads. Scale horizontally
with multiple containers rather than increasing workers, because the model and
metrics state are in-process.

---

## Devices and Platforms

> **Runtime support:** CPU, OpenVINO CPU/GPU, Intel XPU, NVIDIA CUDA,
> ONNX Runtime, and native TensorRT are supported. ROCm, Apple MPS, Windows
> DirectML, Core ML, QNN, RKNN, LiteRT/TFLite, NCNN, and OpenVINO NPU are in preview. See
> [Runtime support](https://auraflaa.github.io/yolf/guide/backend-validation/).
> Auto-selection is best-effort routing.

| Platform | Backend | Device string | Status | Notes |
|---|---|---|---|---|
| Any platform | CPU | `cpu` | **Supported** | Always available with PyTorch |
| Intel GPU/CPU | OpenVINO | `openvino`, `intel:cpu`, `intel:gpu`, `openvino:cpu` | **Supported** | Maintainer-tested on Intel Arc integrated graphics; exports IR on first use; validate on your host |
| NVIDIA GPU | CUDA | `cuda`, `cuda:0`, `cuda:1` | **Supported** | T4 validated with CUDA 13.0; validate other GPUs on your host |
| Intel Arc/Data Center GPU | XPU | `xpu`, `xpu:0` | **Supported** | XPU PyTorch build required; maintainer-tested on Arc integrated graphics; validate on your device |
| AMD GPU | ROCm/HIP | `rocm`, `hip`, `amd`, `cuda` | Preview | ROCm exposes the CUDA API; `rocm` fails fast if no HIP build/device |
| Apple Silicon | MPS | `mps` | Preview | Requires an MPS-enabled PyTorch build |
| Qualcomm Adreno / other DX12 GPU | DirectML | `qualcomm`, `dml`, `directml`, `adreno`, `privateuseone:0` | Preview | Windows + `torch-directml`; Qualcomm aliases select the matching adapter |

Runtime selection is separate from device selection:

| Runtime | Model | `backend` | `provider` | Status |
|---|---|---|---|---|
| PyTorch / Ultralytics | `.pt`, Ultralytics `.onnx` | `auto` or `ultralytics` | - | **Supported** |
| ONNX Runtime | `.onnx`, `.ort` | `onnxruntime` | `cpu`, `cuda`, `tensorrt`, `openvino`, `dml`, `coreml`, `qnn`, `rocm` | **Supported** for CPU/CUDA/TensorRT; other providers preview |
| TensorRT engine | `.engine`, `.plan` | `tensorrt` | - | **Supported** |
| Intel OpenVINO | IR directory | `openvino` | - | **Supported** for CPU/GPU |
| Rockchip RKNN | `.rknn` | `rknn` | - | Preview |
| LiteRT / TFLite | `.tflite` | `tflite` / `edgetpu` | - | Preview |
| NCNN | `.param` + `.bin` | `ncnn` | - | Preview |

"Supported" means the path is implemented and has a maintainer smoke run, not
an independent benchmark or a universal guarantee. Rerun
`scripts/backend_smoke.py` on your model and hardware before committing.

```python
from yolf import YOLF

# Jetson TensorRT engine
YOLF(model="weights/yolo26s.engine", backend="tensorrt", device="cuda")

# Portable ONNX Runtime
YOLF(model="weights/yolo26s.onnx", backend="onnxruntime", provider="cuda")

# Intel OpenVINO
YOLF(model="weights/yolo26s_openvino_model", backend="openvino", device="intel:gpu")
```

`backend="auto"` picks ONNX Runtime for `.onnx` when installed, TensorRT for
`.engine`/`.plan`, OpenVINO for IR directories, RKNN for `.rknn`, LiteRT/TFLite for `.tflite`, NCNN for `.param`/NCNN directories, and
Ultralytics for `.pt`. See [Edge deployment](https://auraflaa.github.io/yolf/guide/edge-deployment/)
for Jetson, RK3588, CoreML, QNN, DirectML, and export commands, and
[Custom models](https://auraflaa.github.io/yolf/guide/custom-models/) for the
adapter boundary.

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
pip install "yolf[detect,directml]"
```

Exact wheel URLs depend on your driver and PyTorch release; use the selector at <https://pytorch.org/get-started/locally/>.

---

## Outputs and Telemetry

| Output | How to get it |
|---|---|
| `[x1, y1, x2, y2]` boxes + scores + labels | `result.boxes`, `result.scores`, `result.labels` |
| List of dictionaries | `result.to_dict()` |
| pandas DataFrame | `result.to_pandas()` (requires pandas) |
| COCO-style records (`xywh`) | `result.to_coco()` |
| Evaluation wrapper | `result.to_evaluation()` |
| Annotated image | `result.plot()`, `result.save(path)` |
| JSON envelope | CLI `--json` |
| REST JSON | `POST /predict` |

COCO area buckets use pixel areas: small `< 1024`, medium `1024–9216`, large `> 9216`. `pixels_processed` is the sum of detector input tile areas, so `pixel_amplification` can exceed 1 when zoom crops are used.

---

## Supported Inputs and Models

- **Images:** JPEG, PNG, BMP, TIFF, WebP; file paths, URLs, base64/data URIs, PIL Images, and OpenCV BGR NumPy arrays.
- **Ultralytics:** YOLOv5/v8/v9/v10/YOLO11/YOLO26, YOLO-World, RT-DETR; `.pt`, `.onnx`, `.engine`, and OpenVINO IR.
- **Torchvision:** Faster R-CNN, RetinaNet, SSD/SSDlite, FCOS, and custom detection modules.
- **Hugging Face:** DETR, Deformable DETR, YOLOS, and other object-detection architectures.
- **Outputs:** boxes, scores, labels, class IDs, DataFrames, COCO-style prediction records, annotated images.

The package does not bundle model weights. Checkpoints are resolved from an explicit path, `YOLF_WEIGHTS_DIR`, `WEIGHTS_DIR`, `./weights`, `~/.cache/yolf/weights`, or an auto-download for recognized Ultralytics names.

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

Releases are manual and on-demand; commits, pushes, and PR merges never
publish packages or Docker images. Package and Docker publication are
independent choices in the Release workflow. Maintainers can find the procedure
in [`docs-src/releasing.md`](https://github.com/auraflaa/yolf/blob/main/docs-src/releasing.md).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `MissingDependencyError: yolf[detect]` | `pip install "yolf[detect]"` |
| CUDA requested but not available | Install a CUDA PyTorch build or use `--device cpu`; auto-selection also works |
| `OPENVINO_GPU_UNAVAILABLE` | Install the OpenVINO extra (`"yolf[detect,openvino]"`), update the Intel GPU driver, or use `--device intel:cpu` |
| `ONNXRUNTIME_NOT_INSTALLED` | Install `"yolf[detect,onnx]"` (CPU) or the matching ONNX Runtime provider build on GPU/Jetson |
| `ONNX_PROVIDER_UNAVAILABLE` | Install an ONNX Runtime wheel/build with the requested provider, or use `provider="cpu"` to diagnose |
| `TENSORRT_NOT_INSTALLED` | Use the TensorRT runtime from JetPack, or install a matching TensorRT wheel |
| `RKNN_NOT_INSTALLED` | Install `rknn-toolkit-lite2` on the RK3588/RK3588S board |
| `ROCM_UNAVAILABLE` | Install a ROCm PyTorch build; verify with `rocminfo` and `yolf env` |
| `DIRECTML_NOT_INSTALLED` / `QUALCOMM_GPU_UNAVAILABLE` | Windows + `"yolf[detect,directml]"`; update the Adreno driver |
| `DEVICE_UNSUPPORTED` for Torchvision/HF | OpenVINO is Ultralytics-only; use CPU/CUDA/MPS/XPU/DirectML |
| `to_pandas()` fails | `pip install pandas` |
| Server rejects `image_path` / `image_url` | Enable `--allow-local-paths` / `--allow-remote-images` with the appropriate allowlists |
| `TILE_BUDGET_TOO_SMALL` | Increase `--max-patch` or reduce the coverage grid |
| JSON output includes progress bars | Upgrade to the current release; `--json` redirects backend stdout to stderr |
| `yolf update` says "Could not check PyPI" | Verify network access; update manually with `python -m pip install --upgrade yolf` |
| `yolf update` refuses in CI | Re-run with `--yes` for non-interactive upgrades, or update in the deployment pipeline |

Error codes and remediation strings are documented in [Errors](https://auraflaa.github.io/yolf/errors/) and [Troubleshooting](https://auraflaa.github.io/yolf/troubleshooting/).

---

## Repository Structure

```text
yolf/
├── src/
│   ├── yolf/          # Core package, Python API, CLI, REST server, and shared runtime/fusion modules
│   ├── yolf_a/        # YOLF-A (aggressive refinement-first variant)
│   └── yolf_s/        # YOLF-S (small-object tile-routing variant)
├── notebooks/         # Interactive Kaggle & Google Colab notebooks
├── embedded/          # Zero-allocation C99/C++11 header (yolf_micro.h) for microcontrollers
├── docker/            # Multi-runtime Dockerfiles (CPU, CUDA, OpenVINO, ROCm, XPU) & Compose
├── docs-src/          # MkDocs documentation source (published to auraflaa.github.io/yolf)
├── skills/yolf/       # Agent skill specification
├── scripts/           # Release helper, compatibility checks, and media generation
└── tests/             # Unit, integration, contract, and system tests
```

See [`CHANGELOG.md`](https://github.com/auraflaa/yolf/blob/main/CHANGELOG.md) for release history.

---

## Documentation

Full documentation: **[auraflaa.github.io/yolf](https://auraflaa.github.io/yolf/)**.
The source lives in [`docs-src/`](https://github.com/auraflaa/yolf/tree/main/docs-src); the generated `docs/` directory is
not committed. The [`docs` workflow](https://github.com/auraflaa/yolf/blob/main/.github/workflows/docs.yml) rebuilds it with
`mkdocs build --strict` and deploys it to GitHub Pages.

- [Quickstart](https://auraflaa.github.io/yolf/quickstart/)
- [Benchmarks](https://auraflaa.github.io/yolf/benchmarks/)
- [Choose a variant](https://auraflaa.github.io/yolf/variants/)
- [Hyperparameters](https://auraflaa.github.io/yolf/hyperparameters/)
- [Custom models](https://auraflaa.github.io/yolf/guide/custom-models/)
- [Agent skill](https://auraflaa.github.io/yolf/guide/agent-skill/)
- [Python API](https://auraflaa.github.io/yolf/api/)
- [CLI](https://auraflaa.github.io/yolf/cli/)
- [Runtime support](https://auraflaa.github.io/yolf/guide/backend-validation/)
- [Troubleshooting](https://auraflaa.github.io/yolf/troubleshooting/)

---

## Contributing

We welcome community contributions, bug reports, and suggestions. Development happens on the `dev` branch; pull requests target `dev`, and maintainers promote tested changes to `main`. Please read our [Contributing Guidelines](https://github.com/auraflaa/yolf/blob/main/CONTRIBUTING.md) and [Code of Conduct](https://github.com/auraflaa/yolf/blob/main/CODE_OF_CONDUCT.md) before submitting pull requests.

---

## Citation

If you use YOLF in your work, please cite the [arXiv preprint](https://arxiv.org/abs/2612.08125) (also available via [`CITATION.cff`](https://github.com/auraflaa/yolf/blob/main/CITATION.cff)):

```bibtex
@misc{mukherjee2026lookfocuseddetectorguidedregion,
      title={You Only Look Focused: Detector-Guided Region Allocation and Geometry-Driven Global Suppression},
      author={Priyangshu Mukherjee and Rao Kumar Shrinidhi Reddy and Ankitha Hathwar T N and S. H. Shabbeer Basha},
      year={2026},
      eprint={2612.08125},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.08125},
}
```

---

## License

YOLF is open-source under the [Apache License 2.0](https://github.com/auraflaa/yolf/blob/main/LICENSE).

---

## Need Something Custom?

If you are facing a similar problem that YOLF is addressing, but YOLF isn't the right fit, reach out and we shall see how we can help you: [priyangshu.tech@gmail.com](mailto:priyangshu.tech@gmail.com).

---

<p align="center">If it is useful to you, a ⭐ helps other people find it.</p>
