---
title: "Examples"
description: "Practical YOLF recipes for aerial imagery, maritime scenes, batch inference, REST serving, JSON automation, and model exporters."
---

# Examples

These recipes use the public Python API and CLI. They are intentionally short;
the [API reference](api.md) and [hyperparameter guide](hyperparameters.md) cover every
knob.

## Aerial and satellite imagery

YOLF-S evaluates a full static grid and routes tiles to direct or refinement
processing. It is the right starting point for drone, satellite, and high-altitude
frames where most targets are tiny.

```python
from yolf import YOLFS

detector = YOLFS(
    model="yolo26s.pt",
    confidence=0.2,
    device="cuda",
    tile_size=640,
    target_tile_size=320,
    overlap=0.0,
    dynamic=True,
)

result = detector.predict("dota_scene.tif")
print(result.count, result.small_objects, result.density_per_mp)
result.save("dota_scene_yolf.jpg")
```

```bash
yolf predict --model yolo26s.pt dota_scene.tif --variant s --confidence 0.2 --device cuda
```

## Maritime and port scenes

Boats and docks create many partial boxes at tile boundaries. Enable the
scale-aware zoom filter and fragment suppression to keep the output clean.

```python
from yolf import YOLF

detector = YOLF(
    model="yolo26s.pt",
    confidence=0.2,
    zoom_filter=True,
    grid_edge_drop=True,
    fragment_contain=0.8,
)
result = detector.predict("harbour.jpg")
```

## Compare the three variants

The best variant depends on the scene, not on a universal ranking. Run the same
image through base, A, and S, then compare counts, small-object ratio, and latency.

```python
from yolf import YOLF

for variant in ("base", "a", "s"):
    detector = YOLF(model="yolo26s.pt", variant=variant, device="cuda")
    result = detector.predict("scene.jpg")
    print(
        variant,
        result.count,
        f"small={result.small_object_ratio:.2%}",
        f"{result.latency_ms:.0f} ms",
    )
```

## Batch inference without reloading the model

`detect()` constructs a new detector each call. Reuse one `YOLF` instance when
processing a directory.

```python
from pathlib import Path
from yolf import YOLF

detector = YOLF(model="yolo26s.pt", variant="s", device="cuda")
for image in Path("scenes").glob("*.jpg"):
    result = detector.predict(image)
    result.save(Path("out") / f"{image.stem}_yolf.jpg")
    print(image.name, result.count, result.latency_ms)
```

## JSON automation

```bash
yolf predict scene.jpg --model yolo26s.pt --json > result.json
jq '.detections[] | {label, score, box}' result.json
```

The CLI writes exactly one JSON envelope to stdout in `--json` mode. Backend
progress and log output go to stderr.

## REST server

```bash
yolf serve --host 127.0.0.1 --port 8000 \
  --model yolo26s.pt --variant s --device cuda \
  --api-key "$YOLF_SERVER_API_KEY"
```

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Authorization: Bearer $YOLF_SERVER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"image_base64": "...", "confidence": 0.2}'
```

## Export detections

```python
result.save("annotated.jpg")
df = result.to_pandas()             # requires pandas
coco = result.to_coco()             # COCO-style prediction records
records = result.to_dict()          # box + bbox + score + label + class_id + area
```

See [Outputs and telemetry](api.md#class-detectionresult) for the full result
schema.

## Use a preset

```python
from yolf import YOLF

detector = YOLF("yolo26s.pt", preset="fast")
result = detector.predict("scene.jpg")
```

```bash
yolf predict --model yolo26s.pt scene.jpg --preset fast
```

Presets provide starting points; explicit API, CLI, or request values still
win. See [Named presets](hyperparameters.md#named-presets).

## Run the server

```bash
pip install "yolf[detect,server]"
yolf serve --model yolo26s.pt --host 127.0.0.1 --port 8000 --device cpu
```

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"image_base64": "..."}'
```

Set `YOLF_SERVER_API_KEY` to require authentication before exposing the
service beyond localhost, and review the
[server security controls](https://github.com/auraflaa/yolf/blob/main/SECURITY.md#built-in-server-security-controls).

## Run in Docker

The manual Release workflow can publish versioned runtime images when
`publish_docker: true` is selected. To work from source, build the CPU image
locally:

```bash
docker build -f docker/Dockerfile.cpu -t yolf:cpu .
docker run -d \
  -p 5000:5000 \
  -v /path/to/weights:/app/weights \
  -e YOLF_MODEL=yolo26s.pt \
  yolf:cpu
```

Use `docker/Dockerfile.openvino` for OpenVINO CPU, or
`docker/Dockerfile.gpu`, `docker/Dockerfile.rocm`, and `docker/Dockerfile.xpu`
for accelerator images (preview; CUDA and XPU package runtimes are supported).
`docker/docker-compose.yml` provides a multi-service layout.

## Inspect diagnostics

```bash
yolf predict --model yolo26s.pt scene.jpg --variant s --diagnostics --json > routing.json
```

YOLF-S `--diagnostics` includes per-tile routing provenance and fusion metadata.
To capture a literal multi-stage Base YOLF trace for rendering the animated
pipeline GIF, use `scripts/media/make_assets.py capture` (see
[`scripts/media/README.md`](https://github.com/auraflaa/yolf/blob/main/scripts/media/README.md)).

## Custom detector

YOLF's orchestration is detector-independent; the adapter owns local decode and
suppression. For a new head, NMS, or set-prediction model, see
[Custom models](guide/custom-models.md).

## Interactive Notebooks

Run these notebooks directly on **Kaggle** or **Google Colab**:

| Notebook | Focus | Hardware | Kaggle | Colab |
|---|---|---|---|---|
| `yolf_quickstart.ipynb` | Variants, Python/CLI API, presets & kernels | GPU (T4) | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/priyangshumukherjee/yolf-quickstart-adaptive-small-object-detection) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/auraflaa/yolf/blob/main/notebooks/yolf_quickstart.ipynb) |
| `high_res_detection_analysis.ipynb` | Slicing tradeoffs, Pareto plots & failure analysis | GPU (T4) | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/priyangshumukherjee/high-res-detection-tradeoffs-and-failure-analysis) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/auraflaa/yolf/blob/main/notebooks/high_res_detection_analysis.ipynb) |
| `yolf_production_guide.ipynb` | CPU/GPU/ONNX/OpenVINO, batching & REST serving | GPU (T4) | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/priyangshumukherjee/yolf-in-production-runtimes-and-rest-serving) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/auraflaa/yolf/blob/main/notebooks/yolf_production_guide.ipynb) |
| `yolf_cpu_edge_guide.ipynb` | CPU-only ONNX, OpenVINO & latency tuning | CPU | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/priyangshumukherjee/yolf-on-cpu-and-edge-onnx-and-openvino-guide) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/auraflaa/yolf/blob/main/notebooks/yolf_cpu_edge_guide.ipynb) |
