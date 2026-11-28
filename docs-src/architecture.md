---
title: "How YOLF works"
description: "The YOLF inference pipeline: global discovery, native-resolution coverage, targeted zoom refinement, scale-aware filtering, and geometry-aware fusion."
---

# System Architecture & Pipeline Guide

This guide provides a functional overview of the **YOLF (You Only Look Focused)** inference pipeline, its core stages, and operational presets.

---

## 1. Overview & Motivation

Standard deep-learning object detectors (such as YOLOv8 or YOLO26) are typically trained on fixed image resolutions (e.g. `640 × 640`). When applied directly to large, multi-megapixel images:
- **Small objects** lose critical spatial features due to downsampling.
- **Uniform grid slicing** evaluates every tile equally, expending excessive compute on empty background regions.

YOLF provides an **evidence-driven adaptive inference pipeline** that focuses
computation on candidate regions instead of evaluating every region at the same
resolution, without retraining the underlying detector.

```mermaid
graph TD
    A["Input Image (High-Resolution)"] --> B["Stage 1: Global Discovery Pass"]
    B --> C["Stage 2: High-Resolution Tile Coverage"]
    B --> D["Stage 3: Targeted Zoom Refinement"]
    C & D --> E["Stage 4: Boundary & Scale Filtering"]
    E --> F["Stage 5: Spatial Consensus Merging"]
    F --> G["Stage 6: Output Detections & Analytics"]
```

---

## 2. The Three Operational Presets

YOLF offers three built-in pipeline presets configured for different operational scenarios:

| Preset | Key | Recommended Application |
|---|---|---|
| **Base YOLF** | `variant="base"` | **General Multi-Scale Scenes**: Balanced pipeline where small, medium, and large objects coexist across the image. |
| **YOLF-A** | `variant="a"` | **Dense Crowds**: Aggressive refinement pipeline that prioritizes high-density object regions before background coverage. |
| **YOLF-S** | `variant="s"` | **Aerial & Satellite Imagery**: Specialized small-object preset that uses native tile coverage and targeted refinement for tiny objects. |

---

## 3. Pipeline Stages

### Stage 1: Global Context Discovery
Base YOLF and YOLF-A evaluate a scaled view of the whole image to detect prominent foreground objects and identify candidate regions containing small, low-confidence objects that require higher resolution. YOLF-S skips this downscaled pass and starts directly from native-resolution tiles.

### Stage 2: High-Resolution Tile Coverage
The input image is partitioned into native-resolution tiles (default: 640 px) to resolve fine-grained details that are invisible in the downscaled global pass.

### Stage 3: Targeted Zoom Refinement
For areas with high detection uncertainty or concentrated small objects, YOLF automatically allocates high-magnification zoom windows (default: 320 px) centered on candidate groups.

### Stage 4: Boundary & Scale Filtering
To prevent duplicate and fragmented detections:
- **Border Filtering**: Drops partial detections cut off by the inner margins of zoom crops. Base YOLF additionally drops boxes cut by inner coverage-grid seams.
- **Scale Verification**: Discards oversized boxes from zoom crops, ensuring large objects are handled by wider-context passes.

### Stage 5: Global Fusion
Detections from all passes (global, tile, and zoom) are merged with a single
global suppression pass:
- Candidates are ranked by confidence and a geometric reliability kernel
  (`centrality`, `projection`, `corridor`, `gaussian`, `inner_edge_cdf`, or the
  paper-selected flat-top `super_gaussian`).
- Cross-tile duplicates are suppressed at the configured global IoU threshold.
- Base-pass objects above `base_trust_px` keep elevated trust (`1.1`) so a large
  object is not replaced by a high-scoring tile fragment.

![YOLF geometric reliability GNMS kernels light](assets/yolf-kernels.png#only-light)
![YOLF geometric reliability GNMS kernels dark](assets/yolf-kernels-dark.png#only-dark)

### Stage 6: Fragment Containment
Base YOLF applies a post-merging containment filter that removes minor sub-detections falling almost entirely inside larger, trusted objects of the same class. YOLF-A and YOLF-S do not apply this filter.

---

## 4. Parameter Configuration Guide

Parameters can be adjusted in Python or via CLI arguments to fine-tune the pipeline for specific cameras and environments:

| Parameter | Default | Description |
|---|---|---|
| `confidence` | `0.25` | Minimum confidence threshold for candidate detections. |
| `iou_threshold` | `0.40` | Detector NMS IoU for per-tile candidates (not the global fusion threshold). |
| `grid_size` | `640` | Tile dimension in pixels for high-resolution coverage. |
| `zoom_size` | `320` | Dynamic crop dimension in pixels for uncertainty refinement. |
| `enable_zoom` | `true` | Master toggle to enable or disable targeted zoom passes. |
| `max_targets` | `6` | Maximum number of targeted zoom crops per image. |

---

## 5. Model-Agnostic Integration

YOLF keeps the orchestration, coverage geometry, spatial trust, tile routing,
and global fusion detector-independent. The detector adapter and its
**local tile suppression** are not universal: YOLO NMS, DETR query selection,
segmentation mask NMS, and custom heads all behave differently.

If your detector is not covered by the shipped adapters, wrap it with its own
library's inference and post-processing and pass normalized detections to YOLF.
See [Custom models](guide/custom-models.md) for the keep/replace boundary and
validation checklist.

---

## 6. Next Steps

- [Benchmarks](benchmarks.md) — Multi-domain accuracy, single-pass scaling, T4 latency/VRAM, cross-architecture CIs, and reconciliation ablations.
- [Hyperparameters](hyperparameters.md) — Full canonical parameter reference, aliases, and named presets.
- [Custom models](guide/custom-models.md) — Keep the library's decode and NMS; YOLF owns coverage and global fusion.
- [Quickstart Guide](quickstart.md) — Get up and running in 5 minutes.
- [Python API Reference](api.md) — Comprehensive SDK reference.
- [CLI Reference](cli.md) — Command-line interface and flags.
- [Hardware Acceleration Guide](guide/hardware.md) — Setting up GPU, MPS, or CPU runtimes.
