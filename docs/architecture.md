---
title: "How YOLF works"
description: "The YOLF inference pipeline: global discovery, native-resolution coverage, targeted zoom refinement, scale-aware filtering, and geometry-aware fusion."
---

﻿# System Architecture & Pipeline Guide

This guide provides a functional overview of the **YOLF (You Look Only Focused)** inference pipeline, its core stages, and operational presets.

---

## 1. Overview & Motivation

Standard deep-learning object detectors (such as YOLOv8) are typically trained on fixed image resolutions (e.g. $640\times 640$). When applied directly to large, multi-megapixel images:
- **Small objects** lose critical spatial features due to downsampling.
- **Uniform grid slicing** evaluates every tile equally, expending excessive compute on empty background regions.

YOLF provides an **evidence-driven adaptive inference pipeline** that inspects high-resolution images efficiently by focusing computational effort where it matters most, without retraining the underlying detector.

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
| **YOLF-A** | `variant="a"` | **Dense Crowds & Clusters**: Aggressive refinement pipeline that prioritizes high-density object clusters before background coverage. |
| **YOLF-S** | `variant="s"` | **Aerial & Satellite Imagery**: Specialized small-object preset that uses native tile coverage and targeted refinement for tiny objects. |

---

## 3. Pipeline Stages

### Stage 1: Global Context Discovery
The detector evaluates a scaled view of the whole image to detect prominent foreground objects and identify candidate regions containing small, low-confidence objects that require higher resolution.

### Stage 2: High-Resolution Tile Coverage
The input image is partitioned into native-resolution tiles (default: 640 px) to resolve fine-grained details that are invisible in the downscaled global pass.

### Stage 3: Targeted Zoom Refinement
For areas with high detection uncertainty or concentrated small objects, YOLF automatically allocates high-magnification zoom windows (default: 320 px) centered on candidate clusters.

### Stage 4: Boundary & Scale Filtering
To prevent duplicate and fragmented detections:
- **Border Filtering**: Drops partial detections cut off by the inner margins of zoom and grid tiles.
- **Scale Verification**: Discards oversized boxes from zoom crops, ensuring large objects are handled by wider-context passes.

### Stage 5: Spatial Consensus Merging
Detections from all passes (global, tile, and zoom) are merged using spatial consensus weighting:
- Detections near the center of their respective crop are assigned higher reliability than those near the boundary.
- Overlapping predictions across different scales are reconciled into a single, high-confidence bounding box.

### Stage 6: Fragment Containment
A post-merging containment filter removes minor sub-detections that fall almost entirely inside larger, verified objects of the same class.

---

## 4. Parameter Configuration Guide

Parameters can be adjusted in Python or via CLI arguments to fine-tune the pipeline for specific cameras and environments:

| Parameter | Default | Description |
|---|---|---|
| `confidence` | `0.25` | Minimum confidence threshold for candidate detections. |
| `iou_threshold` | `0.40` | IoU threshold for merging overlapping detections. |
| `grid_size` | `640` | Tile dimension in pixels for high-resolution coverage. |
| `zoom_size` | `320` | Dynamic crop dimension in pixels for uncertainty refinement. |
| `enable_zoom` | `true` | Master toggle to enable or disable targeted zoom passes. |
| `max_targets` | `6` | Maximum number of targeted zoom crops per image. |

---

## 5. Next Steps

- [Quickstart Guide](quickstart.md) — Get up and running in 5 minutes.
- [Python API Reference](api.md) — Comprehensive SDK reference.
- [CLI Reference](cli.md) — Command-line interface and flags.
- [Hardware Acceleration Guide](guide/hardware.md) — Setting up GPU, MPS, or CPU runtimes.
