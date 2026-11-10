---
title: "FAQ"
description: "Frequently asked questions about YOLF variants, training-free inference, supported detectors, hardware, performance, and outputs."
---

# Frequently Asked Questions (FAQ)

### How is YOLF different from SAHI?
SAHI computes uniform sliding windows across the full image without considering object distribution or boundary fragmentation. YOLF introduces **evidence-driven zoom windows**, **Centrality NMS**, and **fragment suppression**, achieving higher AP with reduced redundant inference.

### How is YOLF different from YOLT?
YOLT relies on fixed overlapping tiles. YOLF provides adaptive multi-layer allocation, zero retraining requirements, and modern PyTorch / Ultralytics integration.

### What is the difference between Base YOLF and YOLF-S?
- **Base YOLF** is the standard balanced approach for multi-scale imagery where small and large objects coexist.
- **YOLF-S** is a specialized small-object domain variant for satellite/aerial imagery where all objects are tiny ($< 16\text{ px}$) and skipping the base pass avoids downsampling collapse.
