---
title: "YOLF vs. SAHI and scaled single-pass inference"
description: "Factual comparison of YOLF adaptive inference, uniform slicing (SAHI), and scaled single-pass YOLO inference across small-object benchmarks and large-object controls."
---

# YOLF vs. SAHI and Scaled Single-Pass Inference

YOLF, uniform slicing (such as SAHI), and scaled single-pass inference (`SP-1280`–`SP-2560`) all tackle high-resolution object detection without retraining the detector weights, but they make different compute and geometry trade-offs.

## Architectural comparison

| Capability | YOLF (`YOLF` / `YOLFA` / `YOLFS`) | Uniform Slicing (SAHI) | Scaled Single-Pass (`SP-1280`+) |
|---|---|---|---|
| **Global context pass** | Yes (discovery pass at full-image scale) | Optional full-image pass | Single full-image pass |
| **Tile / crop allocation** | Coverage grid + targeted zoom on dense/uncertain regions | Uniform fixed-size grid across entire image | None |
| **Cross-tile fusion** | Geometry-aware NMS (`centrality`, `super_gaussian`, etc.) | Standard NMS / NMM / IOS | Standard single-pass NMS |
| **Large-object preservation** | Preserved via global pass + boundary-aware fusion | Can fragment large objects across tile seams | Preserved |
| **Training required** | No (frozen weights) | No (frozen weights) | No (frozen weights) |

## Measured benchmark comparison

With fixed `640 px` detector inputs (`YOLOv8x`, `FP32`, `conf = 0.01`, `overlap = 0.20`, `K <= 8` zoom crops; see [Benchmarks](../benchmarks.md) for full methodology and CIs):

- **VisDrone-val:** YOLF reaches **26.00** AP@500 vs. **21.64** for SAHI-NMS (`+4.36`).
- **MOT17Det:** YOLF reaches **33.76** AP@500 vs. **22.10** for SAHI-NMS (`+11.66`), avoiding uniform-slicing collapse on larger pedestrians.
- **FLIR Thermal:** YOLF reaches **26.32** AP@500 vs. **24.66** for SAHI-NMS (`+1.66`).
- **KITTI:** YOLF reaches **30.38** AP@500 vs. **27.93** for SAHI-NMS (`+2.45`).
- **AI-TOD v2:** YOLF reaches **2.55** AP@500 vs. **1.86** for SAHI-NMS (`+0.69`).
- **COCO val2017 (large-object control):** YOLF holds **50.61** AP@500 (`+0.31` over single-pass `640 px`).
- **Tile-seam fragmentation:** On identical frozen SAHI proposals, YOLF's geometry-aware fusion cuts Fragment Survival Rate by **2.6×** (`24.2%` to `9.3%`).

## When to use each approach

- **Use scaled single-pass (`SP-1280`+)** when your GPU has enough memory to raise input resolution directly and your targets are already resolved at that scale with lower latency.
- **Use uniform slicing (SAHI)** when you want a simple, fixed-grid baseline and every region of the frame has uniform small-object density.
- **Use YOLF (`YOLF`, `YOLFA`, `YOLFS`)** when you need small-object recall on high-resolution imagery without sacrificing large-object integrity or cutting targets at tile seams.

## Quickstart

```python
from yolf import YOLF

detector = YOLF(model="yolo26s.pt", device="cuda")
result = detector.predict("high_resolution_image.jpg")
print(result.count, result.small_object_ratio, result.latency_ms)
```

```bash
yolf predict --model yolo26s.pt high_resolution_image.jpg --variant base --device cuda
```

See [Benchmarks](../benchmarks.md), [Choose a variant](../variants/index.md), or run the [Quickstart notebook on Kaggle](https://www.kaggle.com/code/priyangshumukherjee/yolf-quickstart-adaptive-small-object-detection) or [Google Colab](https://colab.research.google.com/github/auraflaa/yolf/blob/main/notebooks/yolf_quickstart.ipynb).
