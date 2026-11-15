---
title: "YOLF — adaptive small-object detection"
description: "YOLF is a training-free inference layer for high-resolution imagery. Keep your detector, change where it looks."
---

<p align="center">
  <img src="assets/logo-wordmark.svg#only-light" alt="YOLF - You Only Look Focused" width="100%" style="max-width:460px">
  <img src="assets/logo-wordmark-dark.svg#only-dark" alt="YOLF - You Only Look Focused" width="100%" style="max-width:460px">
</p>

<h1 align="center">Keep the detector. Change where it looks.</h1>

<p align="center"><b>Training-free adaptive inference for high-resolution imagery.</b></p>

<p align="center">
  <a href="https://github.com/auraflaa/yolf/releases"><img src="https://img.shields.io/github/v/tag/auraflaa/yolf?style=flat-square&amp;label=version" alt="Latest release version"></a>
  <a href="https://github.com/auraflaa/yolf/stargazers"><img src="https://img.shields.io/github/stars/auraflaa/yolf?style=flat-square&amp;label=stars" alt="GitHub stars"></a>
  <a href="https://github.com/auraflaa/yolf/forks"><img src="https://img.shields.io/github/forks/auraflaa/yolf?style=flat-square&amp;label=forks" alt="GitHub forks"></a>
</p>

<p align="center">
  <img src="assets/yolf-banner.jpg" alt="YOLF detections on a VisDrone street scene" width="100%" style="max-width:900px">
</p>

<p align="center"><sub>YOLF on high-resolution imagery. Source: <a href="https://github.com/VisDrone/VisDrone-Dataset">VisDrone dataset</a>; consult its terms before redistribution. <a href="assets/ATTRIBUTION.txt">Media attribution</a>.</sub></p>

YOLF wraps an existing frozen detector and changes where it is applied. It
finds small objects on large images without retraining the detector: a global
pass, a coverage grid, targeted zoom crops, and one cross-tile fusion step.

It is model-agnostic and hardware-agnostic by design. Use your detector library
for the model and its local post-processing; YOLF owns coverage, resolution,
and global reconciliation.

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
  <img src="assets/yolf-demo.gif" alt="Animated YOLF pipeline on a VisDrone aerial street scene: a sliding active window, dynamic refinement crops, static coverage tiles, and fusion" width="100%" style="max-width:880px" loading="lazy" decoding="async">
</p>

<p align="center"><sub>YOLF pipeline illustration: dynamic refinement crops, static coverage tiles, and final fusion. Detections and animation by YOLF with YOLO26s; illustration only. Source: <a href="https://github.com/VisDrone/VisDrone-Dataset">VisDrone dataset</a>; see <a href="assets/ATTRIBUTION.txt">media attribution</a>.</sub></p>

## Runtime support

**CPU** and **OpenVINO CPU** are supported today. CUDA, ROCm, MPS, XPU,
DirectML, OpenVINO GPU, ONNX Runtime providers, TensorRT, and RKNN are in
preview. Check your environment before deploying:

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

<sub>YOLF is released under the Apache-2.0 License. Media attribution lives in <a href="assets/ATTRIBUTION.txt">docs-src/assets/ATTRIBUTION.txt</a>.</sub>
