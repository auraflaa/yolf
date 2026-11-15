---
title: "Cheat sheet"
description: "Copy-paste YOLF snippets for the Python API, CLI, server, Docker, configuration, outputs, devices, and diagnostics."
---

# YOLF Cheatsheet

## Install

```bash
pip install yolf                      # core CLI/config/evaluation
pip install "yolf[detect]"            # detector inference
pip install "yolf[server]"            # Flask/gunicorn only
pip install "yolf[detect,server]"     # REST inference server
pip install "yolf[dev,docs]"          # development + documentation
```

## Python API

```python
from yolf import YOLF, YOLFA, YOLFS, detect

# Base, A, and S profiles share the same interface.
# "yolov8x.pt" is an example checkpoint.
model = YOLF("yolov8x.pt", device="cpu", confidence=0.25)
result = model.predict("aerial.jpg")

# One-line helper (constructs a detector for the call).
result = detect("image.jpg", model="yolov8n.pt", variant="s")

print(result.count)
result.save("annotated.jpg")
```

## CLI

```bash
yolf predict image.jpg --output annotated.jpg
yolf predict image.jpg --json > result.json
yolf serve --host 0.0.0.0 --port 8000
yolf env
yolf docs
yolf update --check
```

## REST server

```bash
pip install "yolf[detect,server]"
yolf serve --host 0.0.0.0 --port 8000 --device cpu
```

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"image_base64": "...", "confidence": 0.2}'
```

Add `YOLF_SERVER_API_KEY` or `--api-key` to require bearer authentication.
See the [server API](api.md#http-rest-server-api-precedence-hierarchy).

## Docker

```bash
# CPU (verified)
docker pull auraflaa/yolf:cpu
# CUDA (under review and testing)
docker pull auraflaa/yolf:gpu

docker run -d \
  -p 5000:5000 \
  -v /path/to/weights:/app/weights \
  -e YOLF_MODEL=yolov8x.pt \
  -e YOLF_DEVICE=cpu \
  --name yolf \
  auraflaa/yolf:cpu
```

The CPU image is verified. CUDA and ROCm remain under review and testing; the
repository includes the corresponding Dockerfiles.

## Variants and presets

```python
base = YOLF("yolov8x.pt", variant="base")
aggressive = YOLFA("yolov8x.pt")
small = YOLFS("yolov8x.pt")

paper = YOLF("yolov8x.pt", preset="campaign_v3")
fast = YOLF("yolov8x.pt", preset="fast")
```

## Common parameters

| Parameter | Default | Purpose |
|---|---|---|
| `confidence` | `0.25` | Final confidence threshold. |
| `iou_threshold` | `0.4` (API) / `0.45` (YAML) | Detector NMS IoU. |
| `base_pass_iou` | `0.25` | Discovery-pass NMS IoU. |
| `base_pass_conf` | `0.05` | Discovery confidence. |
| `global_nms_threshold` | `0.4` | Global fusion IoU. |
| `fusion_centrality_weight` | `0.5` | Centrality weight in the fusion rank. |
| `grid_size` | `640` | Coverage tile size in pixels. |
| `target_tile_size` | `320` | Dynamic crop size in pixels. |
| `max_targets` | `6` | Maximum dynamic crops. |
| `overlap` | `0.2` base / `0.0` A/S | Tile overlap. |
| `centrality_mode` | `"centrality"` | `centrality`, `projection`, or `gaussian`. |
| `base_trust_px` | `160` | Size above which base boxes receive elevated trust. |
| `fragment_contain` | `0.8` base / off A/S | Fragment containment threshold. |
| `frs` | `true` | Foveated Redundancy Suppression. |
| `diagnostics` | `false` | Emit candidate/fusion trace. |

Full tables: [README hyperparameters](https://github.com/auraflaa/yolf#hyperparameters)
and [CLI reference](cli.md).

## Devices

!!! note "Accelerator status"
    Only CPU and OpenVINO CPU are verified. CUDA, MPS, XPU, and OpenVINO GPU
    are under review and testing. If you run one, open a
    [Backend Validation Report](https://github.com/auraflaa/yolf/issues/new?template=backend_validation.yml).

```bash
yolf env
yolf predict image.jpg --device cpu
yolf predict image.jpg --device cuda          # under review and testing
yolf predict image.jpg --device mps           # under review and testing
yolf predict image.jpg --device xpu           # under review and testing
yolf predict image.jpg --device openvino      # CPU verified; GPU under review
yolf predict image.jpg --device intel:gpu     # under review and testing
```

See [Hardware acceleration](guide/hardware.md), [Edge deployment](guide/edge-deployment.md),
and [Backend validation](guide/backend-validation.md).

## Outputs

```python
result.boxes
result.scores
result.labels
result.to_dict()
result.to_coco()
result.to_pandas()      # requires the bench extra
result.plot()
result.save("annotated.jpg")
```

## Diagnostics and media

```bash
yolf predict scene.jpg --variant s --diagnostics --json > capture.json
python scripts/media/make_assets.py gif \
  --image scene.jpg --detections capture.json \
  --output docs-src/assets/yolf-demo.gif
```

Diagnostics include the candidate/fusion trace used by the media generator.

## Custom detectors

YOLF's core is detector-agnostic; local tile decode/NMS belongs in the adapter.
See [Adapting detectors](guide/adapting-detectors.md).

## Documentation

- [Installation](installation.md)
- [Quickstart](quickstart.md)
- [Architecture](architecture.md)
- [API](api.md)
- [CLI](cli.md)
- [Troubleshooting](troubleshooting.md)
