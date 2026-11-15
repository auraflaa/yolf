<div align="center">

# YOLF — You Only Look Focused

**Adaptive Small-Object Detection for High-Resolution Imagery**

<p align="center">
  <a href="https://github.com/auraflaa/yolf/actions/workflows/tests.yml"><img src="https://img.shields.io/badge/CI-GitHub_Actions-2088FF?logo=githubactions&logoColor=white" alt="CI"></a>
  <a href="https://auraflaa.github.io/yolf/"><img src="https://img.shields.io/badge/docs-GitHub_Pages-blue.svg" alt="Documentation"></a>
  <a href="https://pypi.org/project/yolf/"><img src="https://img.shields.io/badge/PyPI-yolf-3775A9?logo=pypi&logoColor=white" alt="PyPI"></a>
  <a href="https://pypi.org/project/yolf/"><img src="https://img.shields.io/badge/python-3.9+-blue.svg" alt="Python 3.9+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License"></a>
</p>

[Overview](#overview) •
[How It Works](#how-it-works) •
[Installation](#installation) •
[Quickstart](#quickstart) •
[Paradigms](#paradigms) •
[Hyperparameters](#hyperparameters) •
[CLI Reference](#cli-reference) •
[Python API](#python-api) •
[Server](#rest-server) •
[Devices](#devices-and-platforms) •
[Documentation](#documentation)

</div>

<p align="center">
  <img src="docs/assets/yolf-banner.jpg" alt="YOLF detections at a VisDrone intersection with cars, pedestrians, and a tricycle" width="100%">
</p>

<p align="center">
  <sub>YOLF detections at a VisDrone intersection: cars, pedestrians, and a tricycle. Source: <a href="https://github.com/VisDrone/VisDrone-Dataset">VisDrone dataset</a>; consult its terms before redistribution. Detections by YOLF with <strong>YOLO26s</strong>. <a href="docs/assets/ATTRIBUTION.txt">Media attribution</a>.</sub>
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
- **Hardware aware:** CUDA, ROCm, Apple MPS, Intel XPU, Intel OpenVINO, Windows DirectML, ONNX Runtime execution providers, TensorRT engines, Rockchip RKNN NPUs, and CPU.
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

Pin an exact release in production (`pip install "yolf==0.0.1"`). The package version is derived from the Git release tag, so PyPI versions and the CPU image's `:<version>` tag match exactly. CUDA images use `:gpu-<version>` and `:cuda-<version>` (plus `:gpu` / `:cuda`). See [Releasing & Versioning](https://auraflaa.github.io/yolf/releasing/).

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

# 1. Initialize a detector with frozen weights
detector = YOLF(model="yolov8x.pt", device="cuda")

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
yolf predict image.jpg --model yolov8x.pt --output output.jpg

# Machine-readable JSON on stdout (logs stay on stderr)
yolf predict image.jpg --json | jq '.detections'

# Small-object aerial preset on Intel OpenVINO
yolf predict aerial.tif --variant s --device openvino

# Launch the REST server
yolf serve --port 8000 --variant base --device cuda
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
# CPU
docker pull auraflaa/yolf:cpu
docker run -p 5000:5000 -v ./weights:/app/weights auraflaa/yolf:cpu

# GPU (CUDA)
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

All parameters are resolved in this order:

1. Explicit API/CLI/HTTP value.
2. Named preset.
3. Variant defaults (`DEFAULT_BASE_CONFIG`, `DEFAULT_A_CONFIG`, `DEFAULT_S_CONFIG`).
4. Variant YAML (`src/yolf/config.yaml`, `src/yolf_a/config.yaml`, `src/yolf_s/config.yaml`).

Canonical names win when an alias and a canonical name are both supplied. The CLI registers shared flags for both `predict` and `serve`.

### Thresholds and confidence

| Parameter | Aliases / CLI | Effective default | Meaning |
|---|---|---|---|
| `confidence` | `conf`; `--confidence`, `--conf`, `-c` | `0.25` | Final candidate confidence threshold |
| `base_pass_conf` | `base_pass_confidence`; `--base-pass-conf` | `0.05` | Discovery confidence. Low-score priors seed zoom tiles but are filtered from final output |
| `iou_threshold` | `threshold`, `iou`; `--iou-threshold`, `--iou`, `--threshold` | `0.4` | Per-patch detector NMS IoU |
| `base_pass_iou` | `base_pass_iou_threshold`; `--base-pass-iou` | `0.25` | Detector NMS IoU for the discovery pass |
| `global_nms_threshold` | `fusion_iou_threshold`, `gnms_iou_threshold`; `--global-nms-threshold`, `--fusion-iou-threshold` | `0.4` | Fusion/global NMS IoU |

### Tiling and refinement

| Parameter | Aliases / CLI | Base | A | S | Meaning |
|---|---|---|---|---|---|
| `grid_size` | `--grid-size`, `--tile-size` | `640` | `640` | `640` | Coverage/static tile size in pixels |
| `tile_size` | `--static-tile-size` | — | — | `640` | YOLF-S static tile size; `"cell"` uses grid-cell dimensions |
| `target_tile_size` | `zoom_size`, `zoom_tile_size`; `--zoom-size`, `--target-tile-size` | `320` | `320` | `320` | Zoom crop size |
| `grid` | `--grid`, `--no-grid` | `true` | `true` | ignored | Enable the native-resolution coverage grid |
| `enable_zoom` | `--enable-zoom`, `--no-zoom` | `true` | `true` | ignored | Enable Layer-2 zoom refinement |
| `overlap` | `overlap_ratio`, `static_overlap`; `--overlap-ratio`, `--overlap`, `--static-overlap` | `0.2` | `0.0` | `0.0` | Fractional overlap between adjacent tiles |
| `max_targets` | `--max-targets` | `6` | `6` | `6` | Maximum targeted/zoom crop budget; `0` disables |
| `max_patch` | `max_patches`, `patches`; `--max-patch` | `null` | `null` | ignored | Total patch ceiling; `"grid"` means coverage-grid only |
| `target_select` | `--target-select` | `uncertain` | `uncertain` | — | Base/A zoom policy: `uncertain` or `score` |
| `target_min_count` | `--target-min-count` | `2` | `2` | — | Minimum priors required to anchor a window |
| `uncertain_max_score` | `--uncertain-max-score` | `0.5` | `0.5` | — | Upper confidence bound for uncertain priors |
| `uncertain_max_size` | `--uncertain-max-size` | `64` | `64` | — | Upper box side (px) for uncertain priors |
| `zoom_skip_large` | `--zoom-skip-large` | `0` | `0` | — | Skip zoom windows over confident large objects; `0` = off |
| `zoom_skip_score` | `--zoom-skip-score` | `0.25` | `0.25` | — | Confidence threshold for `zoom_skip_large` |
| `zoom_filter` | `--zoom-filter`, `--no-zoom-filter` | `true` | `true` | `true` | Reject truncated/oversized zoom boxes |
| `zoom_max_box` | `--zoom-max-box` | `160` | `160` | `160` | Maximum kept box side from zoom crops |
| `edge_px` | `--edge-px` | `2` | `2` | `2` | Border margin for detecting truncated boxes |

### Fusion and suppression

| Parameter | CLI | Base | A | S | Meaning |
|---|---|---|---|---|---|
| `fusion` | `--fusion` | `centrality_nms` | `centrality_nms` | always centrality | `centrality_nms` or `legacy_gnms` |
| `fusion_centrality_weight` | `--fusion-centrality-weight` | `0.5` | `0.5` | `0.5` | Rank weight: `score * ((1-w) + w*clip(centrality, 0, 1.5))` |
| `gnms_mode` | `--centrality-mode`, `--gnms-mode` | `centrality` | `centrality` | `centrality` | Centrality kernel |
| `base_trust_px` | `--base-trust-px` | `160` | `160` | — | Base detections above this side get centrality `1.1` |
| `base_centrality_scale` | `--base-centrality-scale` | `0.5` | `0.5` | — | Centrality multiplier for smaller base boxes |
| `grid_edge_drop` | `--grid-edge-drop`, `--no-grid-edge-drop` | `true` | ignored | ignored | Drop grid boxes cut by inner seams |
| `fragment_contain` | `--fragment-contain` | `0.8` | ignored | ignored | Drop fused boxes contained in trusted base boxes; `0` disables |
| `frs` | `--frs`, `--no-frs` | `true` | `true` | `true` | Foveated Redundancy Suppression |
| `frs_dynamic` | `--frs-dynamic`, `--no-frs-dynamic` | `true` | `true` | `true` | Dynamic FRS radius from object scale |

> **FRS is selection-dependent.** With the default `target_select="uncertain"` (base/A) or `dynamic_select="uncertain"` (S), the FRS radius branch is bypassed. FRS becomes active when you choose `target_select="score"` (base/A) or `dynamic_select="score"` / `"frs"` (S).

### Centrality kernels

| Parameter | CLI | Default | Used by |
|---|---|---|---|
| `sigma_scale` | `--sigma-scale` | `0.25` | Gaussian kernel scale |
| `beta` | `--beta` | `0.5` | `projection` scale exponent |
| `s_min` | `--s-min` | `0.05` | `projection` scale floor |
| `lambda_pe` | `--lambda-pe` | `1.0` | `projection` penalty; negative returns score |

Valid kernels: `centrality` (default), `projection`, and `gaussian`. Legacy spellings (`distance`, `co*`, `corridor*`, `pe*`, `projection_raw`, `projection_soft`) remain accepted; corridor aliases resolve to `projection`.

### Radius, routing, and YOLF-S controls

| Parameter | CLI | Base | A | S | Meaning |
|---|---|---|---|---|---|
| `alpha_c` | `--alpha-c` | `1.0` | `1.0` | `1.0` | Density coefficient: `alpha = alpha_c * log10(10 + N)` |
| `alpha` | `--alpha` | `null` | `null` | `null` | Manual density-alpha override |
| `radius` | `--radius` | `null` | `null` | `null` | Manual foveal/routing radius |
| `ocl` | `--ocl`, `--route-ocl` | `image` | `image` | `tile` | Operation calculation level: `image` or `tile` |
| `routing` | `--routing`, `--no-routing` | ignored | ignored | `true` | YOLF-S tile-level Effective Radius routing |
| `route_conf` | `--route-conf` | — | — | `0.05` | Minimum confidence considered for routing |
| `dynamic` | `--dynamic`, `--no-dynamic` | ignored | ignored | `true` | YOLF-S dynamic refinement pass |
| `dynamic_select` | `--dynamic-select` | — | — | `uncertain` | `uncertain`/`cover` or `score`/`frs` |
| `class_aware` | `--class-aware`, `--class-agnostic` | per-class | per-class | `true` | YOLF-S NMS grouping |
| `sort_by_centrality` | `--sort-by-centrality` | `false` | `false` | — | Legacy GNMS candidate sorting |
| `diagnostics` | `--diagnostics` | ignored | ignored | `false` | Add YOLF-S routing provenance to results/JSON/API metadata |

### Parameter precedence details

- `YOLF.get_config()` returns the API-level resolved configuration, including defaults such as `max_targets`, `target_select`, `fusion`, and `zoom_max_box`. Raw pipeline YAML may still add internal-only keys that are not part of this public view.
- A per-call variant switch (`detector.predict(image, variant="s")`) starts from the target variant's defaults and carries only user-supplied instance values and presets. It no longer inherits unrelated base defaults.
- The raw pipelines load `config.yaml` first, then server configuration, then request payload values.

---

## CLI Reference

### Commands

| Command | Purpose |
|---|---|
| `yolf predict SOURCE [OPTIONS]` | Single-image inference |
| `yolf serve [OPTIONS]` | Start the REST server |
| `yolf env [--json]` | Hardware/environment diagnostics |
| `yolf docs [TOPIC] [--url]` | Open or print documentation URLs |
| `yolf update [--check\|--yes\|--force\|--json]` | Check PyPI or upgrade the current environment |
| `yolf version` / `yolf --version` | Print the package version |
| `yolf` / `yolf --help` | Rich navigation overview |
| `yolf help TOPIC` / `yolf help all` | Detailed help pages |
| `yolf COMMAND --help` | Every flag for one command |

Global flags: `--debug` (full traceback), `--quiet` / `-q` (suppress non-error logs).

Running `yolf` with no arguments opens a small numbered navigation menu when
attached to a terminal. In CI or a pipe it prints the same overview without
prompting. Help is deliberately layered: the overview stays short, while
`yolf help detect`, `yolf help runtime`, and `yolf COMMAND --help` provide the
details on request.

### `yolf predict`

| Argument | Default | Description |
|---|---|---|
| `SOURCE` | required | Local path, `http(s)` URL, or `data:` URI |
| `--model`, `-m` | `$YOLF_MODEL` or `yolov8x.pt` | Ultralytics/Torchvision/Hugging Face identifier or local checkpoint |
| `--variant`, `-V` | `$YOLF_VARIANT` or `base` | `base`, `a`, or `s` |
| `--device`, `-d` | `$YOLF_DEVICE` or auto | See [Devices](#devices-and-platforms) |
| `--output`, `-o` | none | Write an annotated image |
| `--json` | off | Emit one JSON envelope on stdout; backend logs go to stderr |
| shared hyperparameter flags | variant defaults | See [Hyperparameters](#hyperparameters) |

### `yolf serve`

| Flag | Default | Description |
|---|---|---|
| `--host` | `$YOLF_SERVER_HOST` / `$YOLF_HOST` / `0.0.0.0` | Bind address |
| `--port`, `-p` | `$YOLF_SERVER_PORT` / `5000` | Port |
| `--model`, `-m` | `$YOLF_MODEL` / `yolov8x.pt` | Detector fixed at startup |
| `--variant`, `-V` | `$YOLF_VARIANT` / `base` | Server baseline variant |
| `--device`, `-d` | `$YOLF_DEVICE` / auto | Execution device |
| `--api-key` | `$YOLF_SERVER_API_KEY` / `$YOLF_API_KEY` | Bearer token; unset disables auth |
| `--rate-limit` | `$YOLF_SERVER_RATE_LIMIT` / `120` | Requests/minute/client; `0` disables |
| `--max-upload-bytes` | `$YOLF_MAX_UPLOAD_BYTES` / 32 MiB | Request body cap |
| `--max-image-pixels` | `$YOLF_MAX_IMAGE_PIXELS` / 100 MP | Decoded-image cap |
| `--allow-local-paths` | `$YOLF_ALLOW_LOCAL_PATHS` / false | Permit `image_path` |
| `--input-dir` | `$YOLF_SERVER_INPUT_DIR` | Confine local paths to a directory |
| `--allow-remote-images` | `$YOLF_ALLOW_REMOTE_IMAGES` / false | Permit `image_url` |
| `--allowed-hosts` | `$YOLF_ALLOWED_HOSTS` | Comma-separated remote host allowlist |
| shared hyperparameter flags | variant defaults | Server baseline overrides |

The server fixes the model and device at startup. Per-request `model` and `device` fields are not applied.

### Exit codes

| Code | Meaning |
|---|---|
| `0` | Success |
| `1` | Runtime/inference/model/image/device error |
| `2` | Configuration error or invalid CLI arguments |
| `130` | `KeyboardInterrupt` |

### `--json` envelope

```json
{
  "schema_version": "1.0",
  "status": "success",
  "variant": "base",
  "model": "yolov8x.pt",
  "device": "cuda:0",
  "backend": "ultralytics",
  "provider": null,
  "image": {
    "source": "image.jpg",
    "shape": [1080, 1920],
    "pixels": 2073600
  },
  "total_detections": 2,
  "labels": ["car", "person"],
  "class_counts": {"car": 1, "person": 1},
  "detections": [
    {
      "box": [15.0, 22.0, 108.0, 96.0],
      "bbox": [15.0, 22.0, 93.0, 74.0],
      "score": 0.91,
      "label": "car",
      "class_id": 2,
      "area": 6882.0
    }
  ],
  "diagnostics": null,
  "telemetry": {
    "latency_ms": 842.1,
    "fps": 1.19,
    "small_objects": 1,
    "medium_objects": 1,
    "large_objects": 0,
    "small_object_ratio": 0.5,
    "mean_confidence": 0.88,
    "density_per_mp": 0.96,
    "coverage_ratio": 0.02,
    "tiles_evaluated": 6,
    "zoom_crops": 1,
    "total_patches": 8
  },
  "artifacts": {"annotated_image": "output.jpg"}
}
```

`box` is `[x1, y1, x2, y2]`; `bbox` is COCO `[x, y, width, height]`. The `diagnostics` field is `null` unless YOLF-S runs with `--diagnostics`; then it contains static tile windows/radii, dynamic crop windows, and per-detection routing provenance. The same object is returned by the Python API in `result.metadata["diagnostics"]` and by the REST server when diagnostics are enabled.

---

## Python API

### `YOLF`, `YOLFA`, `YOLFS`

```python
YOLF(
    model="yolov8x.pt",
    variant="base",
    confidence=None,
    iou_threshold=None,
    grid_size=None,
    target_tile_size=None,
    enable_zoom=None,
    overlap=None,
    alpha_c=None,
    gnms_mode=None,
    base_trust_px=None,
    fragment_contain=None,
    frs=None,
    frs_dynamic=None,
    routing=None,
    device=None,
    backend=None,
    *,
    provider=None,
    backend_options=None,
    preset=None,
    base_pass_iou=None,
    base_pass_conf=None,
    global_nms_threshold=None,
    max_history=1000,
    retain_source_image=True,
    **kwargs,
)
```

- `model`: Ultralytics checkpoint/name, local path, `torchvision:<name>`, Hugging Face ID, `BaseDetectionModel`, `nn.Module`, or callable.
- `variant`: `"base"`, `"a"`, or `"s"`.
- `preset`: `default`, `campaign_v3`, `campaign`, `paper`, `reproduce_v3`, or `fast`.
- All other keywords are normalized and forwarded to the pipeline. Unknown keys are preserved for forward compatibility.
- `device=None` auto-selects the best available backend.
- `backend`: `auto`, `ultralytics`, `onnxruntime`, `tensorrt`, `openvino`, or `rknn` (plus the ONNX Runtime aliases `coreml`, `directml`, and `qnn`).
- `provider`: ONNX Runtime execution provider (`cpu`, `cuda`, `tensorrt`, `openvino`, `dml`, `coreml`, `qnn`, or `rocm`).
- `backend_options`: runtime-specific keyword arguments such as `provider_options`, `session_options`, `class_names`, or `max_det`.
- `max_history`: number of per-run telemetry entries kept in `history`; default `1000`. Use `None` for unbounded history or `0` to disable it.
- `retain_source_image`: keep the decoded image on the result for `result.plot()`; set `False` in long-running services.

`YOLFA(model, *, preset=None, **kwargs)` and `YOLFS(model, *, preset=None, **kwargs)` force their variant.

### Methods and attributes

| Member | Description |
|---|---|
| `predict(source, **overrides)` | Run inference; returns `DetectionResult` |
| `__call__(source, **overrides)` | Alias for `predict` |
| `get_config()` | Return the API-level resolved configuration |
| `metadata` | Detector snapshot: model, resolved path, variant, device, backend, provider, preset, class names, and config |
| `class_names` | Resolved detector class-name list |
| `get_analytics()` | All-time aggregate counts/latency/FPS, independent of the bounded history |
| `reset_analytics()` | Clear history, counters, and last result |
| `last_result`, `last_run_stats`, `history` | Telemetry state; `history` retains up to `max_history` runs |
| `variant`, `device`, `confidence`, `iou_threshold`, `base_pass_conf`, `base_pass_iou`, `global_nms_threshold`, `grid_size`, `target_tile_size`, `overlap`, `gnms_mode`, `frs`, `routing` | Resolved attributes |

`get_config()` returns the resolved public configuration. Raw pipeline YAML may add internal-only keys outside this view; use the hyperparameter table for the documented defaults.

### `DetectionResult`

| Field | Meaning |
|---|---|
| `boxes` | `(N, 4)` float32 array in `[x1, y1, x2, y2]` |
| `scores` | `(N,)` confidence array |
| `labels` | Class-name list |
| `class_ids` | Integer class IDs |
| `count`, `num_detections` | Number of detections |
| `class_counts` | `{label: count}` |
| `mean_confidence`, `std_confidence`, `min_confidence`, `max_confidence` | Confidence statistics |
| `box_areas`, `mean_box_area`, `median_box_area`, `min_box_area`, `max_box_area` | Area statistics |
| `small_objects`, `medium_objects`, `large_objects` | COCO area buckets |
| `small_object_ratio` | Fraction below 32² px |
| `density_per_mp`, `coverage_ratio` | Spatial density and image coverage |
| `latency_ms`, `fps` | End-to-end timing |
| `tiles_evaluated`, `zoom_crops`, `total_patches` | Tile telemetry |
| `pixels_processed`, `pixel_amplification` | Pixels passed through the detector vs original image pixels |
| `analytics` | Dictionary of all numeric telemetry |
| `metadata` | Run metadata: model, variant, device, backend, provider, image ID, schema version, class names, config, diagnostics |
| `variant`, `model`, `device`, `backend`, `provider`, `image_id`, `schema_version`, `class_names`, `config`, `diagnostics` | Convenience accessors for the same run metadata |

| Method | Description |
|---|---|
| `to_dict()` | List of `box`, `bbox`, `score`, `label`, `class_id`, `area` |
| `to_pandas()` | DataFrame (`xmin`, `ymin`, `xmax`, `ymax`, `score`, `label`, `class_id`, `area`); requires `yolf[bench]` |
| `to_coco()` | COCO-style prediction records (`bbox` = xywh) |
| `to_evaluation(image_id=None)` | Evaluation wrapper with `[x1, y1, x2, y2]` boxes |
| `summary()` | Formatted telemetry summary |
| `plot(image=None)` | Annotated BGR image |
| `save(path, image=None)` | Write annotated image |
| `validate()` | Raise `InferenceError` on inconsistent arrays |

### `detect` / `predict`

```python
from yolf import detect, predict

result = detect("image.jpg", model="yolov8n.pt", variant="base", device="cpu")
```

`detect` constructs a new `YOLF` each call. For batches, reuse a `YOLF` instance.

### Model adapters

| Model input | Adapter | Notes |
|---|---|---|
| Ultralytics `.pt`/`.onnx`/`.engine`, YOLO, RT-DETR | `UltralyticsModelAdapter` | Also supports `intel:*` OpenVINO execution |
| ONNX Runtime `.onnx`/`.ort` | `ONNXRuntimeAdapter` | `backend="onnxruntime"`; choose `provider=` |
| TensorRT `.engine`/`.plan` | `TensorRTModelAdapter` | `backend="tensorrt"`; NVIDIA CUDA devices |
| Rockchip `.rknn` | `RKNNLiteAdapter` | `backend="rknn"`; RK3588/RK3588S NPU |
| `torchvision:<name>` or bare Torchvision detection name | `TorchvisionDetectionAdapter` | `intel:*` is rejected; use CPU/CUDA/MPS/XPU/DirectML |
| `hf:<id>` or `org/repo` | `HuggingFaceModelAdapter` | `intel:*` is rejected |
| `nn.Module` | `TorchvisionDetectionAdapter` | Task compatibility depends on the module |
| Callable | `CallableDetectionAdapter` | Must return YOLF-compatible detections |
| `BaseDetectionModel` | used directly | For tests and custom backends |

Task guards reject non-detection Ultralytics tasks and classifier architectures.

---

## REST Server

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Server metadata and endpoint map |
| `GET` | `/health` | Public liveness probe (no auth, no rate limit) |
| `GET` | `/info` | Version, model, device, resolved config, device info, analytics |
| `GET` | `/metrics` | Prometheus text metrics |
| `POST` | `/predict` | Inference using the server's baseline variant |
| `POST` | `/predict_yolf` | Force base variant |
| `POST` | `/predict_yolf_a` | Force YOLF-A |
| `POST` | `/predict_yolf_s` | Force YOLF-S |

All routes except `/health` require auth when an API key is configured:

```http
Authorization: Bearer <key>
X-API-Key: <key>
```

### Request formats

- **Multipart:** file field `file` or `image`, plus optional hyperparameter form fields.
- **Raw body:** image bytes (`cv2.imdecode`).
- **JSON:** `image_base64` / `base64` / `image` (base64 or data URI), `image_path`, or `image_url` / `url`.
- **Query string:** hyperparameters applied to any format.

Local paths are disabled unless `--allow-local-paths`; remote URLs are disabled unless `--allow-remote-images`. Remote URL resolution blocks loopback, private, link-local, reserved, multicast, and `.localhost`/`.local`/`.internal` hosts.

### Response

```json
{
  "status": "success",
  "success": true,
  "schema_version": "1.0",
  "variant": "base",
  "image_shape": [1080, 1920],
  "total_detections": 2,
  "bounding_boxes": [
    {"box": [15.0, 22.0, 108.0, 96.0], "bbox": [15.0, 22.0, 93.0, 74.0],
     "score": 0.91, "label": "car", "class_id": 2, "area": 6882.0}
  ],
  "analytics": {"...": "DetectionResult.analytics"},
  "effective_parameters": {"...": "server defaults + request overrides"},
  "timings": {"total_latency_ms": 842.1, "inference_latency_ms": 790.0, "fusion_latency_ms": 20.0},
  "stats": {"num_tiles": 6, "num_zoom_windows": 1, "total_pixels_processed": 3400000, "final_detections": 2},
  "diagnostics": null
}
```

Errors use:

```json
{
  "error": {
    "type": "HardwareDeviceError",
    "code": "OPENVINO_GPU_UNAVAILABLE",
    "message": "...",
    "details": {"...": "..."},
    "remediation": "..."
  },
  "status": "error",
  "success": false
}
```

Status codes: `400` validation, `401` auth, `403` path/URL policy, `404` route/model, `405` method, `413` payload cap, `429` rate limit, `500` inference/runtime.

### Metrics

`GET /metrics` exposes `yolf_server_info`, `yolf_server_uptime_seconds`, `yolf_server_requests_total`, `yolf_inference_requests_total`, `yolf_inference_errors_total`, `yolf_detections_total`, and latency summaries.

---

## Docker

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
| `YOLF_MODEL` | `yolov8x.pt` | Model downloaded into `/app/weights` |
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

| Platform | Backend | Device string | Notes |
|---|---|---|---|
| NVIDIA GPU | CUDA | `cuda`, `cuda:0`, `cuda:1` | Requires a CUDA PyTorch build |
| AMD GPU | ROCm/HIP | `rocm`, `hip`, `amd`, `cuda` | ROCm exposes the CUDA API; `rocm` fails fast if no HIP build/device |
| Apple Silicon | MPS | `mps` | Requires an MPS-enabled PyTorch build |
| Intel Arc/Data Center GPU | XPU | `xpu`, `xpu:0` | Requires an XPU-enabled PyTorch build |
| Intel GPU/CPU | OpenVINO | `openvino`, `intel:gpu`, `intel:cpu`, `openvino:cpu` | Ultralytics checkpoints only; exports IR on first use |
| Qualcomm Adreno / other DX12 GPU | DirectML | `qualcomm`, `dml`, `directml`, `adreno`, `privateuseone:0` | Windows + `torch-directml`; Qualcomm aliases select the matching adapter |
| Any platform | CPU | `cpu` | Always available with PyTorch |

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
yolf predict image.jpg --preset campaign_v3 --device cuda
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
