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
  <a href="#variants">Variants</a> ·
  <a href="#docker">Docker</a> ·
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

Requires **Python 3.9+** (`3.11+` recommended).

```bash
pip install yolf                  # Core CLI, config & evaluation library
pip install "yolf[detect]"        # Detector stack, Python API & CLI inference
pip install "yolf[detect,server]" # REST inference server
```

Optional extras: `yolf[detect,openvino]` (Intel OpenVINO), `yolf[detect,onnx]` (ONNX Runtime), `yolf[detect,directml]` (Windows DirectML), `yolf[detect,hf]` (Hugging Face), `yolf[dev]`, `yolf[docs]`, `yolf[all]`. CUDA, ROCm, XPU, and MPS use the matching PyTorch build with `yolf[detect]`.

See the **[Installation Guide](https://auraflaa.github.io/yolf/installation/)** for platform-specific PyTorch/edge runtime setup, and **[Updating](https://auraflaa.github.io/yolf/updating/)** for `yolf update`.

### Agent skill

Install the single-file [`skills/yolf/SKILL.md`](https://github.com/auraflaa/yolf/tree/main/skills/yolf) skill for Claude Code, Cursor, Codex, Antigravity, or Gemini CLI:

```bash
npx skills add auraflaa/yolf@yolf
```

---

## Quickstart

### Python API

```python
from yolf import YOLF

detector = YOLF(model="yolo26s.pt", device="cpu")
results = detector.predict("high_resolution_image.jpg")

print(results.count, f"{results.small_object_ratio:.2%}", f"{results.latency_ms:.1f} ms")
results.save("annotated_output.jpg")
```

For single-image scripting use `detect("image.jpg", model="yolo26s.pt")`; reuse `YOLF` / `YOLFA` / `YOLFS` for batches. Full API, export formats (`to_pandas()`, `to_coco()`, `to_dict()`), and custom detector adapters (`rfdetr:`, `roboflow:`, `mmdet:`, `detectron2:`, Torchvision, Hugging Face): **[Python API](https://auraflaa.github.io/yolf/api/)** · **[Custom Models](https://auraflaa.github.io/yolf/guide/custom-models/)**.

### CLI & REST Server

```bash
yolf predict image.jpg --model yolo26s.pt --device cpu --output output.jpg
yolf predict image.jpg --model yolo26s.pt --variant s --json --quiet
yolf serve --model yolo26s.pt --host 127.0.0.1 --port 8000 --device cpu
```

Full flag reference, server security options (`--api-key`, `--allow-local-paths`, `--allow-remote-images`), and Prometheus `/metrics`: **[CLI Reference](https://auraflaa.github.io/yolf/cli/)** · **[API & Server](https://auraflaa.github.io/yolf/api/)**.

### Interactive Notebooks

| Notebook | Focus | Hardware | Kaggle | Colab |
|---|---|---|---|---|
| `yolf_quickstart.ipynb` | Quickstart, variants, Python/CLI API & kernels | GPU (T4) | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/priyangshumukherjee/yolf-quickstart-adaptive-small-object-detection) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/auraflaa/yolf/blob/main/notebooks/yolf_quickstart.ipynb) |
| `high_res_detection_analysis.ipynb` | Multi-strategy slicing, tradeoffs & failure analysis | GPU (T4) | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/priyangshumukherjee/high-res-detection-tradeoffs-and-failure-analysis) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/auraflaa/yolf/blob/main/notebooks/high_res_detection_analysis.ipynb) |
| `yolf_production_guide.ipynb` | CPU/GPU/ONNX/OpenVINO runtimes, batching & REST serving | GPU (T4) | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/priyangshumukherjee/yolf-in-production-runtimes-and-rest-serving) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/auraflaa/yolf/blob/main/notebooks/yolf_production_guide.ipynb) |
| `yolf_cpu_edge_guide.ipynb` | CPU-only ONNX, OpenVINO & latency-budget tuning | CPU | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/priyangshumukherjee/yolf-on-cpu-and-edge-onnx-and-openvino-guide) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/auraflaa/yolf/blob/main/notebooks/yolf_cpu_edge_guide.ipynb) |

---

## Variants

| Variant | Class | Strategy | Best for |
|---|---|---|---|
| **Base YOLF** | `YOLF` | Discovery + 640 px coverage grid + uncertainty zoom + global fusion | Mixed object scales |
| **YOLF-A** | `YOLFA` | Refinement-first target queue + residual coverage | Crowded small-target scenes |
| **YOLF-S** | `YOLFS` | Full static grid + tile-level routing + dynamic zoom | Aerial, satellite & maritime |

See **[Variants](https://auraflaa.github.io/yolf/variants/)**, **[Hyperparameters](https://auraflaa.github.io/yolf/hyperparameters/)**, and **[YOLF vs. SAHI](https://auraflaa.github.io/yolf/guide/yolf-vs-sahi/)** for tuning presets (`default`, `fast`, `paper_campaign`) and fusion kernels.

---

## Docker

Prebuilt multi-runtime server images live on Docker Hub ([`priyangshuxmukherjee/yolf`](https://hub.docker.com/r/priyangshuxmukherjee/yolf)) and GHCR (`ghcr.io/auraflaa/yolf`):

| Tag | Runtime | Status |
|---|---|---|
| `priyangshuxmukherjee/yolf:latest` / `:1.0.7` | CPU (`linux/amd64`) | **Live** |
| `priyangshuxmukherjee/yolf:cuda` / `:1.0.7-cuda` | NVIDIA CUDA | **Live** |
| `priyangshuxmukherjee/yolf:openvino` / `:1.0.7-openvino` | Intel OpenVINO CPU/GPU | **Live** |
| `priyangshuxmukherjee/yolf:xpu` / `:1.0.7-xpu` | Intel Arc / Data Center GPU | **Live** |
| `docker/Dockerfile.rocm` | AMD ROCm | Preview (local build) |

```bash
docker run -p 5000:5000 -e YOLF_MODEL=yolo26s.pt -v yolf_weights:/app/weights priyangshuxmukherjee/yolf:latest
```

Compose profiles in [`docker/docker-compose.yml`](https://github.com/auraflaa/yolf/blob/main/docker/docker-compose.yml): `--profile cpu`, `--profile gpu`, `--profile openvino`, `--profile openvino-gpu`, `--profile xpu`, and `--profile rocm`. See **[Edge & Container Deployment](https://auraflaa.github.io/yolf/guide/edge-deployment/)** for hardware flags and embedded C [`embedded/yolf_micro.h`](https://github.com/auraflaa/yolf/blob/main/embedded/yolf_micro.h).

---

## Devices, Runtimes & Troubleshooting

- **Supported runtimes:** CPU, Intel OpenVINO (CPU/GPU), Intel XPU, NVIDIA CUDA, ONNX Runtime, and TensorRT.
- **Preview runtimes:** AMD ROCm, Apple MPS, Windows DirectML (`qualcomm`/`dml`), Core ML, Qualcomm QNN, Rockchip RKNN, LiteRT/TFLite, NCNN, and header-only C micro-YOLF.
- **Diagnostics:** Run `yolf env --json` to inspect active devices and installed backends.

For the full device matrix, error codes, and fixes: **[Runtime Support](https://auraflaa.github.io/yolf/guide/backend-validation/)** · **[Hardware Guide](https://auraflaa.github.io/yolf/guide/hardware/)** · **[Errors](https://auraflaa.github.io/yolf/errors/)** · **[Troubleshooting](https://auraflaa.github.io/yolf/troubleshooting/)**.

---

## Documentation

Full documentation is hosted at **[auraflaa.github.io/yolf](https://auraflaa.github.io/yolf/)** (source in [`docs-src/`](https://github.com/auraflaa/yolf/tree/main/docs-src); release history in [`CHANGELOG.md`](https://github.com/auraflaa/yolf/blob/main/CHANGELOG.md)):

[Quickstart](https://auraflaa.github.io/yolf/quickstart/) · [Benchmarks](https://auraflaa.github.io/yolf/benchmarks/) · [Variants](https://auraflaa.github.io/yolf/variants/) · [Hyperparameters](https://auraflaa.github.io/yolf/hyperparameters/) · [Python API](https://auraflaa.github.io/yolf/api/) · [CLI](https://auraflaa.github.io/yolf/cli/) · [Custom Models](https://auraflaa.github.io/yolf/guide/custom-models/) · [Edge Deployment](https://auraflaa.github.io/yolf/guide/edge-deployment/) · [Agent Skill](https://auraflaa.github.io/yolf/guide/agent-skill/) · [YOLF vs. SAHI](https://auraflaa.github.io/yolf/guide/yolf-vs-sahi/)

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
