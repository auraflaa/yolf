# YOLF Quickstart Guide

Get up and running with YOLF in minutes.

---

## 1. Installation

```bash
git clone https://github.com/auraflaa/yolf.git
cd yolf
pip install -e .
```

Verify your installation:
```bash
python -c "import src.yolf; print('YOLF successfully imported!')"
```

---

## 2. Python Library Usage

### Basic Inference

```python
from src.yolf.pipeline import run_pipeline

payload = {
    "image_path": "tests/sample.jpg", # Path to your image
    "confidence": 0.25,               # Minimum detection confidence
    "threshold": 0.45,                # Internal detector NMS threshold
    "model": "yolov8x.pt",            # Ultralytics model weights
}

result = run_pipeline(payload)

# Access results
boxes = result["bounding_boxes"]
metrics = result["stage_metrics"]

for box in boxes:
    cls_name = box["class_name"]
    score = box["confidence"]
    x1, y1, x2, y2 = box["box"]
    print(f"[{cls_name}] {score:.2f} at ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})")

print(f"Inference complete: {len(boxes)} detections across {metrics['total_tiles']} tiles.")
```

### Running YOLF-S (Small-Object Aerial Variant)

```python
from src.yolf_s.pipeline import run_pipeline as run_yolf_s

payload = {
    "image_path": "aerial_scene.jpg",
    "confidence": 0.25,
    "tile_size": 640,
    "target_tile_size": 320,
    "max_targets": 6,
    "model": "yolov8x.pt"
}

result = run_yolf_s(payload)
```

---

## 3. Serving via REST API

Each YOLF framework includes a high-performance Flask REST server:

```bash
# Serve Base YOLF on port 8000
python -m src.yolf.runner --port 8000 --model yolov8x.pt

# Serve YOLF-A Aggressive on port 8001
python -m src.yolf_a.runner --port 8001 --model yolov8x.pt

# Serve YOLF-S Small-Object Variant on port 8033
python -m src.yolf_s.runner --port 8033 --model yolov8x.pt
```

Query the server:
```bash
curl -X POST http://localhost:8000/predict_yolt \
  -H "Content-Type: application/json" \
  -d '{"image_path": "path/to/image.jpg", "confidence": 0.25}'
```

---

## 4. Running Tests

```bash
python -m unittest discover -s tests -p "test_*.py"
```
