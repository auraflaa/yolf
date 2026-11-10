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
