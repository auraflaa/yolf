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
| `iou_threshold` | `0.4` | Fusion IoU threshold for Centrality NMS. |
| `grid_size` | `640` | Coverage grid native slice size in pixels. |
| `zoom_size` | `320` | High-resolution uncertainty zoom window size. |
| `overlap_ratio` | `0.2` | Tiling overlap ratio between adjacent grid tiles. |
| `alpha_c` | `1.0` | Weighting coefficient for tile-local centrality scoring. |
| `centrality_mode` | `"v4"` | Centrality calculation formula (v4 strict monotonicity). |
| `fragment_contain` | `0.8` | Suppresses fused boxes contained >= 80% inside trusted base boxes. |
| `base_trust_px` | `160` | Minimum bounding box dimension (px) to qualify as a trusted base box. |
