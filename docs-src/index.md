---
title: "Adaptive small-object detection"
description: "YOLF is a training-free inference layer for high-resolution imagery. Keep your detector, change where it looks."
---

<p align="center">
  <img src="assets/logo-wordmark.svg#only-light" alt="YOLF - You Only Look Focused" width="100%" style="max-width:460px">
  <img src="assets/logo-wordmark-dark.svg#only-dark" alt="YOLF - You Only Look Focused" width="100%" style="max-width:460px">
</p>

<h1 align="center">Keep the detector. Change where it looks.</h1>

<p align="center"><b>Training-free adaptive inference for high-resolution imagery.</b></p>

<div class="yolf-hero-pills">
  <a class="yolf-pill yolf-pill--kaggle" href="https://www.kaggle.com/code/priyangshumukherjee/yolf-quickstart-adaptive-small-object-detection">Kaggle</a>
  <a class="yolf-pill yolf-pill--colab" href="https://colab.research.google.com/github/auraflaa/yolf/blob/main/notebooks/yolf_quickstart.ipynb">Colab</a>
  <a class="yolf-pill yolf-pill--pypi" href="https://pypi.org/project/yolf/">PyPI</a>
  <a class="yolf-pill yolf-pill--docker" href="https://hub.docker.com/r/priyangshuxmukherjee/yolf">Docker</a>
  <a class="yolf-pill yolf-pill--arxiv" href="https://arxiv.org/abs/2612.08125">arXiv</a>
</div>

<p align="center">
  <img src="assets/yolf-banner.jpg" alt="YOLF detections on a VisDrone street scene" width="100%" style="max-width:900px">
</p>

<p align="center"><sub>YOLF on high-resolution imagery. Source: <a href="https://github.com/VisDrone/VisDrone-Dataset">VisDrone dataset</a>; consult its terms before redistribution. <a href="assets/ATTRIBUTION.txt">Media attribution</a>.</sub></p>

## Watch the launch film (0:50)

<div style="position:relative;max-width:900px;margin:0 auto;aspect-ratio:16/9;border-radius:12px;overflow:hidden;box-shadow:0 12px 32px rgba(15,23,42,0.14);">
  <iframe
    src="https://www.youtube-nocookie.com/embed/V5PcCd1wqD8?rel=0"
    title="Introducing YOLF: High-Resolution Object Detection Without Retraining"
    style="position:absolute;inset:0;width:100%;height:100%;border:0;"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    referrerpolicy="strict-origin-when-cross-origin"
    allowfullscreen>
  </iframe>
</div>

<p align="center"><sub>Plays inline on GitHub Pages — or <a href="https://www.youtube.com/watch?v=V5PcCd1wqD8">open on YouTube</a>.</sub></p>

YOLF wraps an existing frozen detector and changes where it is applied. It
finds small objects on large images without retraining the detector: a global
pass, a coverage grid, targeted zoom crops, and one cross-tile fusion step.

It is model-agnostic, with multiple supported hardware paths. Actual runtime
support varies; see [Runtime support](guide/backend-validation.md) before
deploying a specific accelerator. Use your detector library for the model and
its local post-processing; YOLF owns coverage, resolution, and global
reconciliation.

```bash
pip install "yolf[detect]"
```

```python
from yolf import YOLF

# "yolo26s.pt" is an example checkpoint; use any supported detector.
detector = YOLF(model="yolo26s.pt", device="cpu")
result = detector.predict("high_resolution_image.jpg")
print(result.count, result.latency_ms)
result.save("annotated.jpg")
```

`model` is required in the Python API, and `--model` is required in the CLI.
YOLF does not choose a checkpoint for you.

Try YOLF interactively in the [Quickstart notebook on Kaggle](https://www.kaggle.com/code/priyangshumukherjee/yolf-quickstart-adaptive-small-object-detection) or [Google Colab](https://colab.research.google.com/github/auraflaa/yolf/blob/main/notebooks/yolf_quickstart.ipynb) — see [all notebooks](examples.md#interactive-notebooks).

## What you can do

<div class="grid cards" markdown>

- **Aerial and satellite survey**

    Keep every tile accounted for while spending extra resolution on small,
    dense targets.

    [YOLF-S](variants/s.md) · [Examples](examples.md)

- **Surveillance and maritime scenes**

    Cover wide, high-resolution frames and reconcile partial detections at
    tile boundaries.

    [YOLF Base](variants/base.md) · [How YOLF works](architecture.md)

- **Crowded scenes**

    Spend the refinement budget on dense, uncertain regions first.

    [YOLF-A](variants/a.md) · [Choose a variant](variants/index.md)

- **Your own detector**

    Keep the library's local decode and NMS; YOLF handles tiling and global
    fusion.

    [Custom models](guide/custom-models.md)

</div>

## Three variants

| Variant | Strategy | Best for |
|---|---|---|
| [YOLF Base](variants/base.md) | Discovery, coverage grid, uncertainty zoom | General high-resolution imagery with mixed scales |
| [YOLF-A](variants/a.md) | Refinement-first, then residual coverage | Crowded scenes where small targets are the priority |
| [YOLF-S](variants/s.md) | Static grid, tile routing, dynamic zoom | Aerial, satellite, and maritime small-object domains |

All three share the same API, detector adapters, and output schema. See
[Choose a variant](variants/index.md) for the trade-offs.

## How it works

1. **Global discovery** finds candidate objects at full-image scale.
2. **A coverage grid** keeps every part of the image accounted for.
3. **Targeted zoom** spends extra compute on uncertain or crowded regions.
4. **Global fusion** reconciles detections across views and suppresses
   duplicates and boundary fragments.

YOLF does not retrain or modify detector weights. It changes where and at what
resolution the detector runs.

<p align="center">
  <img src="assets/yolf-demo.gif" alt="Animated Base YOLF (YOLO26s) pipeline on a VisDrone aerial highway scene: global discovery pass in blue (11 detections), sliding static coverage grid, 4 dynamic targeted zoom crops, and geometry-aware fusion converging to 20 green final detections" width="100%" style="max-width:880px" loading="lazy" decoding="async">
</p>

<p align="center"><sub>Literal Base YOLF (<strong>YOLO26s</strong>) execution trace: global discovery pass (blue temporary boxes: 11 objects, 1 person), sliding static coverage grid, 4 dynamic targeted zoom crops, duplicate suppression (dashed red: 67 removed), and final converged detections (green: 20 objects, 8 people). Source: <a href="https://github.com/VisDrone/VisDrone-Dataset">VisDrone dataset</a>; see <a href="assets/ATTRIBUTION.txt">media attribution</a>.</sub></p>

## Benchmarks

Evaluated with fixed defaults across five domains and five detector architectures without retraining (`FP32`, `640 px` inputs, `conf = 0.01`, `overlap = 0.20`, `K <= 8` zoom crops):

<p align="center">
  <img src="assets/yolf-benchmarks.png#only-light" alt="YOLF benchmark comparison across VisDrone-val, FLIR Thermal, KITTI, MOT17Det, and five detector backbones" width="100%" style="max-width:960px" loading="lazy" decoding="async">
  <img src="assets/yolf-benchmarks-dark.png#only-dark" alt="YOLF benchmark comparison across VisDrone-val, FLIR Thermal, KITTI, MOT17Det, and five detector backbones" width="100%" style="max-width:960px" loading="lazy" decoding="async">
</p>

Across frozen YOLOv8x multi-domain splits, YOLF reaches **26.00** AP@500 on VisDrone-val (`+4.36` over SAHI-NMS), **26.32** on FLIR Thermal (`+1.66`), **2.55** on AI-TOD v2 (`+0.69`), **30.38** on KITTI (`+2.45`), and **33.76** on MOT17Det (`+11.66`), while holding **50.61** AP@500 on COCO val2017 (`+0.31` over single-pass 640 px) and cutting Fragment Survival Rate `2.6x` (`24.2%` to `9.3%`) on identical frozen SAHI proposals. See the full [Benchmarks](benchmarks.md) page for the cross-architecture & COCO comparison table, dynamic single-pass scaling (`SP-1280`–`SP-2560`), Tesla T4 latency/VRAM, controlled reconciliation, and kernel/zoom ablations.

## Runtime support

**CPU**, **OpenVINO CPU/GPU**, **Intel XPU**, **NVIDIA CUDA**, **ONNX Runtime**,
and native **TensorRT** are supported. ROCm, MPS, Windows DirectML, Core ML,
QNN, RKNN, LiteRT/TFLite (Coral Edge TPU), NCNN, and OpenVINO NPU are in preview. Check your environment before deploying:

```bash
yolf env --json
```

See [Runtime support](guide/backend-validation.md) for the status table and the
one-image check.

## Documentation

<div class="grid cards" markdown>

- **Get started**

    Install the detector stack and run your first prediction.

    [Installation](installation.md) · [Quickstart](quickstart.md)

- **Variants**

    Compare the balanced, refinement-first, and static-first paths.

    [Choose a variant](variants/index.md) · [Hyperparameters](hyperparameters.md)

- **Guides**

    Architecture, custom models, hardware, edge deployment, and updating.

    [How YOLF works](architecture.md) · [Custom models](guide/custom-models.md)

- **Help**

    Runtime support, common questions, and error fixes.

    [Runtime support](guide/backend-validation.md) · [FAQ](faq.md) · [Troubleshooting](troubleshooting.md)

</div>

---

<sub>YOLF is released under the Apache License 2.0. Citation: <a href="https://arxiv.org/abs/2612.08125">arXiv:2612.08125</a>. Media attribution lives in <a href="assets/ATTRIBUTION.txt">docs-src/assets/ATTRIBUTION.txt</a>.</sub>
