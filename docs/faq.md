---
title: "FAQ"
description: "Frequently asked questions about YOLF variants, training-free inference, supported detectors, hardware, performance, and outputs."
---

# Frequently Asked Questions (FAQ)

### How is YOLF different from uniform sliding windows?
Uniform tiling scans every region at the same resolution. YOLF keeps a coverage grid for safety but adds **evidence-driven zoom windows**, **Centrality NMS**, and **fragment suppression**, so fine-grained work is concentrated where discovery found candidates.

### How is YOLF different from fixed overlapping tiles?
Fixed tiling has one resolution and one allocation policy. YOLF provides adaptive multi-layer allocation, zero retraining requirements, and modern PyTorch / Ultralytics integration.

### What is the difference between Base YOLF and YOLF-S?
- **Base YOLF** is the standard balanced approach for multi-scale imagery where small and large objects coexist.
- **YOLF-S** is a specialized small-object domain variant for satellite/aerial imagery where all objects are tiny ($< 16\text{ px}$) and skipping the base pass avoids downsampling collapse.

### Does YOLF work with any object detector?
YOLF's orchestration is model-agnostic, but a detector is only truly integrated
when its **local tile post-processing** is handled correctly. YOLO NMS, DETR
query selection, segmentation mask NMS, and custom heads behave differently.
The shipped adapters cover common runtimes; for a new head or suppression
method, clone the repository and adapt the adapter while keeping YOLF's
coverage geometry, centrality, routing, and global GNMS. See [Adapting YOLF to
a detector](guide/adapting-detectors.md).

### Can I use my own NMS or an end-to-end detector?
Yes. Keep your local suppression or selection inside the detector adapter,
then let global GNMS resolve cross-tile duplicates. Avoid applying the same
suppression twice with conflicting thresholds. See the [adaptation
recipes](guide/adapting-detectors.md#recipes-by-detector-type).
