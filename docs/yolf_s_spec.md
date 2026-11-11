---
title: "YOLF-S small-object preset"
description: "The static-first YOLF-S pipeline for aerial, satellite, maritime, and drone imagery: static grid, tile routing, dynamic zoom, and shared NMS."
---

﻿# Small-Object Preset Guide (YOLF-S)

This guide describes how to configure and deploy the **YOLF-S (Small-Object Preset)** for aerial, satellite, and maritime imagery.

---

## 1. Overview & Use Case

In aerial surveillance, drone footage, and satellite imagery, targets often measure fewer than 16 pixels across. When large multi-megapixel images are downscaled into a standard detector input (such as $640\times 640$), tiny objects lose their visual features and can disappear entirely.

The **YOLF-S preset** is optimized specifically for these environments:
- **Avoids Downscaling Loss**: Bypasses the downscaled global pass, processing the image directly through native-resolution tiles.
- **Targeted Sub-Region Refinement**: Analyzes tile detections and automatically applies high-resolution zoom windows over dense or small-object clusters.
- **Global GNMS**: Combines detections across overlapping crops with a single centrality-weighted suppression pass, then removes contained fragments.

> **Classification Note**: YOLF-S is a specialized domain preset tailored for aerial and small-object imagery. For general scenes containing a mix of large, medium, and small objects, use **Base YOLF** (`variant="base"`).

---

## 2. Python API Usage

To use the small-object preset in Python, import `YOLFS` or pass `variant="s"` to `YOLF`:

```python
from yolf import YOLFS

# Initialize detector with the small-object preset
detector = YOLFS(
    model="yolov8n.pt",           # Pretrained checkpoint or custom model
    confidence=0.25,              # Detection confidence threshold
    tile_size=640,                # Base tile size in pixels (alias: static_tile_size)
    target_tile_size=320,         # Zoom refinement crop dimension
    dynamic=True,                 # Enable targeted zoom refinement
    overlap=0.0,                  # Static grid overlap (alias: static_overlap)
    device="cuda",                # "cuda", "rocm", "mps", "xpu", "cpu", or auto
)

# Run inference on high-resolution aerial imagery
results = detector.predict("aerial_survey.jpg")

# Access detections
print(f"Detected {results.count} objects")
print(f"Small objects count: {results.small_objects}")
print(f"Density per megapixel: {results.density_per_mp:.1f}")

# Export or visualize
results.save("annotated_aerial.jpg")
df = results.to_pandas()
```

---

## 3. Command-Line Interface (CLI)

Run inference with the small-object preset directly from your terminal:

```bash
# Predict on an aerial image and save annotated output
yolf predict aerial_survey.jpg --variant s --conf 0.25 --output annotated.jpg

# Launch a dedicated server configured for small-object imagery
yolf serve --variant s --port 5002 --model yolov8n.pt --device cuda
```

---

## 4. Recommended Configuration Tips

1. **Confidence Threshold (`confidence`)**:
   For aerial and drone surveys with small objects, setting confidence between `0.15` and `0.25` often improves small-target recall.
2. **Tile Size (`tile_size`)**:
   The default 640 px tile matches standard YOLO training resolution. For ultra-high resolution aerial cameras (e.g. 4K to 8K), the default tile size provides a solid balance of resolution and throughput.
3. **Hardware Acceleration**:
   Because YOLF-S processes multiple native tiles, using GPU acceleration (`device="cuda"` or `device="mps"`) significantly increases processing speed.

---

## 5. Next Steps

- [Adapting detectors](guide/adapting-detectors.md) — Replace the detector or local tile NMS while keeping global GNMS.
- [System Architecture](architecture.md) — High-level functional pipeline details.
- [Python API Reference](api.md) — Full parameter and method documentation.
- [Hardware Acceleration](guide/hardware.md) — Optimizing throughput across devices.
