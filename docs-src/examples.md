---
title: "Examples"
description: "Practical YOLF recipes for aerial imagery, maritime scenes, batch inference, REST serving, JSON automation, and model exporters."
---

# Examples

These recipes use the public Python API and CLI. They are intentionally short;
the [API reference](api.md) and [hyperparameter guide](cheatsheet.md) cover every
knob.

## Aerial and satellite imagery

YOLF-S evaluates a full static grid and routes tiles to direct or refinement
processing. It is the right starting point for drone, satellite, and high-altitude
frames where most targets are tiny.

!!! note "Accelerator status"
    The CUDA examples on this page are under review and testing. CPU and
    OpenVINO CPU are verified. If you run CUDA, open a
    [Backend Validation Report](https://github.com/auraflaa/yolf/issues/new?template=backend_validation.yml).

```python
from yolf import YOLFS

detector = YOLFS(
    model="yolov8x.pt",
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
yolf predict dota_scene.tif --variant s --confidence 0.2 --device cuda
```

## Maritime and port scenes

Boats and docks create many partial boxes at tile boundaries. Enable the
scale-aware zoom filter and fragment suppression to keep the output clean.

```python
from yolf import YOLF

detector = YOLF(
    model="yolov8x.pt",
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
    detector = YOLF(model="yolov8x.pt", variant=variant, device="cuda")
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

detector = YOLF(model="yolov8x.pt", variant="s", device="cuda")
for image in Path("scenes").glob("*.jpg"):
    result = detector.predict(image)
    result.save(Path("out") / f"{image.stem}_yolf.jpg")
    print(image.name, result.count, result.latency_ms)
```

## JSON automation

```bash
yolf predict scene.jpg --model yolov8x.pt --json > result.json
jq '.detections[] | {label, score, box}' result.json
```

The CLI writes exactly one JSON envelope to stdout in `--json` mode. Backend
progress and log output go to stderr.

## REST server

```bash
yolf serve --host 0.0.0.0 --port 8000 \
  --model yolov8x.pt --variant s --device cuda \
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
df = result.to_pandas()             # pip install "yolf[bench]"
coco = result.to_coco()             # COCO-style prediction records
records = result.to_dict()          # box + bbox + score + label + class_id + area
```

See [Outputs and telemetry](api.md#class-detectionresult) for the full result
schema.

## Use a preset

```python
from yolf import YOLF

detector = YOLF("yolov8x.pt", preset="campaign_v3")
result = detector.predict("scene.jpg")
```

```bash
yolf predict scene.jpg --preset campaign_v3
```

Presets provide reproducible starting points. Explicit API, CLI, or request
values still win. See [Named presets](hyperparameters.md#named-presets).

## Run the server

```bash
pip install "yolf[detect,server]"
yolf serve --host 0.0.0.0 --port 8000 --device cpu
```

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"image_base64": "..."}'
```

Set `YOLF_SERVER_API_KEY` to require authentication, and review the
[server security controls](security.md#built-in-server-security-controls).

## Run in Docker

```bash
# CPU (verified)
docker pull auraflaa/yolf:cpu
docker run -d \
  -p 5000:5000 \
  -v /path/to/weights:/app/weights \
  -e YOLF_MODEL=yolov8x.pt \
  -e YOLF_DEVICE=cpu \
  auraflaa/yolf:cpu
```

Use `docker/Dockerfile.gpu` or `docker/Dockerfile.rocm` for accelerator
builds (both under review and testing), and `docker/docker-compose.yml` for a
multi-service layout.

## Inspect diagnostics

```bash
yolf predict scene.jpg --variant s --diagnostics --json > capture.json
```

The capture contains the per-tile candidates and the global fusion trace. It
is also the input used by `scripts/media/make_assets.py` to rebuild the demo
without re-running inference.

## Custom detector

YOLF's orchestration is detector-independent; the adapter owns local decode and
suppression. For a new head, NMS, or set-prediction model, see
[Adapting detectors](guide/adapting-detectors.md).
