---
title: Training-free adaptive small-object detection
description: YOLF (You Look Only Focused) wraps a frozen detector and changes where it looks, so small objects in high-resolution aerial, satellite, maritime, and surveillance imagery survive inference. pip install yolf.
---

<p align="center">
  <img src="assets/logo-wordmark.svg#only-light" alt="YOLF" width="100%" style="max-width:380px">
  <img src="assets/logo-wordmark-dark.svg#only-dark" alt="YOLF" width="100%" style="max-width:380px">
</p>

<h1 align="center">Small objects, without retraining.</h1>

<p align="center"><b>YOLF changes where a detector looks, not what it learned.</b></p>

<p align="center">
  <img src="assets/yolf-demo.gif" alt="YOLF pipeline on a VisDrone aerial street scene: a sliding active window, dynamic refinement crops, static coverage tiles, and fusion" width="100%" style="max-width:720px">
</p>

High-resolution images break fixed-resolution detectors. A car, boat, or person can be only a handful of pixels wide after a 4K or 12K frame is squeezed into a 640 × 640 network input. Uniform sliding windows recover some of that detail, but they waste compute on empty background and cut objects across tile boundaries.

**YOLF (You Look Only Focused)** wraps an existing frozen detector in an adaptive inference loop. It discovers candidates at full-image scale, evaluates a coverage grid, spends extra resolution on uncertain or dense regions, then fuses every detection with geometry-aware NMS.

```python
from yolf import YOLF

detector = YOLF(model="yolov8x.pt", device="cuda")
results = detector.predict("high_resolution_image.jpg")

results.save("annotated.jpg")
print(results.count, results.small_object_ratio, results.latency_ms)
```

## What you can do with it

<div class="grid cards" markdown>

- **Aerial and satellite imagery**

    Find vehicles, buildings, vessels, and infrastructure without retraining a domain-specific model. Start with the [YOLF-S preset](yolf_s_spec.md).

    `yolf predict scene.tif --variant s`

- **Maritime and port monitoring**

    Separate boats from docks, cranes, and shoreline clutter with scale-aware zoom filtering and fragment suppression.

    `yolf predict harbour.jpg --zoom-filter`

- **Surveillance and inspection**

    Bring small distant targets into the detector's effective resolution while keeping the full frame in context.

    `yolf predict frame.jpg --target-select uncertain`

- **Mixed-scale scenes**

    Keep large foreground objects and tiny background targets in one pass with base YOLF's balanced coverage grid.

    `yolf predict mixed.jpg --variant base`

</div>

<p align="center">
  <img src="assets/yolf-banner.jpg" alt="YOLF detections at a VisDrone intersection with cars, pedestrians, and a tricycle" width="100%">
</p>

<p align="center"><sub>YOLF detections at a VisDrone intersection: cars, pedestrians, and a tricycle. Source: <a href="https://github.com/VisDrone/VisDrone-Dataset">VisDrone dataset</a>; consult its terms before redistribution. Detections by YOLF with YOLO26s. <a href="assets/ATTRIBUTION.txt">Media attribution</a>.</sub></p>

## Why YOLF

| | |
|---|---|
| **Training-free** | Works with frozen Ultralytics YOLO/RT-DETR, Torchvision, Hugging Face, and custom PyTorch detectors. No labels, fine-tuning, or new heads. |
| **Model-agnostic core** | Coverage, routing, centrality, and global GNMS are detector-independent. The adapter owns local decode/NMS, so custom heads can be integrated without rewriting YOLF. |
| **Adaptive, not uniform** | Discovery priors decide which regions deserve expensive 320 px zoom crops. The coarse coverage grid still guarantees no silent gaps. |
| **Boundary-aware fusion** | Centrality NMS, grid-edge dropping, and fragment containment handle the partial boxes that tiling creates. |
| **Honest telemetry** | Counts, confidence statistics, COCO size buckets, density per megapixel, tiles, zoom crops, pixels processed, and latency on every result. |
| **Deploy anywhere** | Python API, CLI, REST server, CPU/CUDA/ROCm/MPS/XPU/OpenVINO/DirectML, ONNX Runtime, TensorRT, Rockchip RKNN, and Docker images. |

## Three variants, one interface

<div class="grid cards" markdown>

- **Base YOLF**

    Balanced discovery + coverage grid + uncertainty-driven zoom + Centrality NMS. The default for general mixed-scale imagery.

    [Base YOLF guide](quickstart.md)

- **YOLF-A**

    Refinement-first allocation for crowded scenes, followed by adaptive residual coverage filling.

    [YOLF-A quickstart](quickstart.md)

- **YOLF-S**

    Full static grid, tile-level radius routing, dynamic zoom, and one shared NMS pass for dedicated small-object domains.

    [YOLF-S specification](yolf_s_spec.md)

</div>

## Install and run

=== "pip"

    ```bash
    pip install "yolf[detect]"
    ```

=== "Server"

    ```bash
    pip install "yolf[detect,server]"
    yolf serve --port 8000 --device cuda
    ```

=== "Docker"

    ```bash
    docker pull auraflaa/yolf:0.0.1
    docker run -p 5000:5000 -v ./weights:/app/weights auraflaa/yolf:0.0.1
    ```

=== "From source"

    ```bash
    git clone https://github.com/auraflaa/yolf.git
    cd yolf
    pip install -e ".[detect,server,dev]"
    ```

The core package is import-light; `pip install yolf` gives you the CLI, configuration system, and evaluation library without PyTorch. The detector stack is the `[detect]` extra.

## How it works

| Stage | What happens | Why it matters |
|---|---|---|
| **1. Discovery** | One full-image detector pass at a low discovery confidence. | Finds large objects and seeds refinement without paying fine-grained cost everywhere. |
| **2. Coverage** | Native-resolution tiles, optionally overlapping. | Guarantees the whole image is inspected. |
| **3. Refinement** | Up to `max_targets` 320 px zoom crops around uncertain or dense priors. | Recovers small objects that disappear at full-image scale. |
| **4. Fusion** | Centrality NMS + grid-edge dropping + fragment containment. | Resolves duplicates and boxes cut by tile boundaries. |

[Read the architecture guide →](architecture.md){ .md-button }

## Explore the docs

<div class="grid cards" markdown>

- **Getting started**

    Install, run your first image, and learn the CLI in five minutes.

    [Installation](installation.md) · [Quickstart](quickstart.md) · [CLI](cli.md)

- **Hyperparameters**

    Every threshold, tiling knob, fusion mode, preset, and per-variant default.

    [Cheat sheet](cheatsheet.md) · [API reference](api.md)

- **Hardware**

    CUDA, ROCm, Apple MPS, Intel XPU, OpenVINO, Qualcomm DirectML, ONNX
    Runtime, TensorRT, Rockchip RKNN, and CPU.

    [Hardware matrix](guide/hardware.md) · [Troubleshooting](troubleshooting.md)

- **Benchmarks**

    Protocols, provenance, result ledgers, and reproducibility caveats.

    [Benchmarking](benchmarking.md) · [Errors](errors.md)

</div>

## Works with

| Detector family | Examples |
|---|---|
| **Ultralytics** | YOLOv5, YOLOv8, YOLOv9, YOLOv10, YOLO11, YOLO-World, RT-DETR |
| **Torchvision** | Faster R-CNN, RetinaNet, SSD/SSDlite, FCOS |
| **Hugging Face** | DETR, Deformable DETR, YOLOS |
| **Custom** | Any `torch.nn.Module` detection model or YOLF `BaseDetectionModel` |

YOLF does not bundle weights. It resolves local checkpoints, `YOLF_WEIGHTS_DIR`, `./weights`, `~/.cache/yolf/weights`, or recognized Ultralytics names.

Local tile suppression is model-specific. If your detector's head, NMS, or
query selection differs from the shipped adapters, clone the repository and
adapt that layer while keeping YOLF's coverage geometry, centrality, routing,
and global GNMS. See [Adapting YOLF to a detector](guide/adapting-detectors.md)
for the keep/replace map, adapter contract, recipes, and validation checklist.

---

<sub>YOLF's pipeline on a VisDrone aerial street scene: a sliding active window reveals dynamic refinement crops and static coverage tiles, then fusion highlights the actual NMS/GNMS-suppressed duplicates. Detections and animation by YOLF with YOLO26s. Illustration only — not a literal inference replay. Source: <a href="https://github.com/VisDrone/VisDrone-Dataset">VisDrone dataset</a>; consult its terms before redistribution. YOLF is released under the Apache-2.0 License.</sub>
