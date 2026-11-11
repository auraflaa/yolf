---
title: "How YOLF works"
description: "The YOLF inference pipeline: global discovery, native-resolution coverage, targeted zoom refinement, scale-aware filtering, and geometry-aware fusion."
---

# System Architecture & Pipeline Guide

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

### Stage 5: Global Fusion (Centrality NMS / GNMS)
Detections from all passes (global, tile, and zoom) are merged with a single
global suppression pass:
- Each candidate receives a centrality score from the `centrality`,
  `projection`, or `gaussian` kernel.
- `centrality_nms` ranks candidates by confidence weighted by centrality, then
  suppresses cross-tile duplicates with the configured global IoU threshold.
- The legacy `legacy_gnms` path is available for reproducing older runs.
- Base-pass objects above `base_trust_px` keep their `1.1` trust sentinel so a
  large object is not replaced by a high-scoring tile fragment.

### Stage 6: Fragment Containment
Base YOLF applies a post-merging containment filter that removes minor sub-detections falling almost entirely inside larger, verified objects of the same class. YOLF-A and YOLF-S do not apply this filter.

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

YOLF keeps the orchestration, coverage geometry, centrality, effective-radius
routing, and global fusion detector-independent. The detector adapter and its
**local tile suppression** are not universal: YOLO NMS, DETR query selection,
segmentation mask NMS, and custom heads all behave differently.

If your detector is not covered by the shipped adapters, clone the repository
and adapt the adapter + local post-processing while keeping the global YOLF
components. See [Adapting YOLF to a detector](guide/adapting-detectors.md) for
the keep/replace map, adapter contract, recipes, and validation checklist.

---

## 6. Next Steps

- [Adapting detectors](guide/adapting-detectors.md) — Swap the detector and local tile inference without losing global GNMS.
- [Quickstart Guide](quickstart.md) — Get up and running in 5 minutes.
- [Python API Reference](api.md) — Comprehensive SDK reference.
- [CLI Reference](cli.md) — Command-line interface and flags.
- [Hardware Acceleration Guide](guide/hardware.md) — Setting up GPU, MPS, or CPU runtimes.
