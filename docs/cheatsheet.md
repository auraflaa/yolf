---
title: "Cheat sheet"
description: "Copy-paste YOLF snippets and the most-used hyperparameters, presets, variants, and hardware device strings."
---

# YOLF Cheatsheet & Parameter Reference

## Quick API Usage

```python
from yolf import YOLF, YOLFA, YOLFS, detect

# 1. Base YOLF (Standard Multi-scale)
model = YOLF("yolov8x.pt", device="cuda", confidence=0.25)
res = model.predict("aerial.jpg")

# 2. YOLF-A (Aggressive Refinement for Crowds)
model = YOLFA("yolov8x.pt")
res = model.predict("crowd.jpg")

# 3. YOLF-S (Small-Object Domain Variant)
model = YOLFS("yolov8x.pt")
res = model.predict("satellite.tif")
```

## Parameter Guide

| Parameter | Default | Description |
|---|---|---|
| `confidence` | `0.25` | Minimum prediction confidence threshold. |
| `iou_threshold` | `0.4` | Detector NMS IoU threshold (per-patch candidate suppression). |
| `base_pass_iou` | `0.25` | NMS IoU for the global base pass. |
| `base_pass_conf` | `0.05` | Discovery confidence; low-score priors seed zoom only. |
| `global_nms_threshold` | `0.4` | Fusion/global NMS IoU threshold (alias `fusion_iou_threshold`). |
| `grid_size` | `640` | Coverage grid native slice size in pixels. |
| `tile_size` | `640` | YOLF-S static tile size; `cell` uses grid-cell dimensions. |
| `zoom_size` | `320` | High-resolution uncertainty zoom window size. |
| `overlap` | `0.2` | Overlap between adjacent grid tiles (alias `overlap_ratio`). |
| `alpha_c` | `1.0` | Weighting coefficient for tile-local centrality scoring. |
| `centrality_mode` | `"gaussian"` | Centrality kernel (`gaussian` default; also `corridor`, `projection`, `corridor_raw`, `projection_raw`, `projection_soft`, `distance`). Friendly aliases: `co`, `pe`, `centrality`. |
| `fragment_contain` | `0.8` | Suppresses fused boxes contained >= 80% inside trusted base boxes. |
| `base_trust_px` | `160` | Minimum bounding box dimension (px) to qualify as a trusted base box. |
