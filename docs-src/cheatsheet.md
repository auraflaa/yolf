---
title: "Cheat sheet"
description: "Copy-paste YOLF snippets for the Python API, CLI, server, Docker, configuration, outputs, devices, and diagnostics."
---

# YOLF Cheatsheet

!!! note "Pre-release"
    Until `v0.1.0` is published, install from a checkout or a local wheel. The
    PyPI and Docker Hub commands below assume the release artifacts exist.

## Install

```bash
pip install yolf                         # core CLI/config/evaluation
pip install "yolf[detect]"               # detector inference
pip install "yolf[server]"               # Flask/gunicorn only
pip install "yolf[detect,server]"        # REST inference server
```

Agent skill (repository checkout or published GitHub repository):

```bash
npx skills add auraflaa/yolf@yolf
```

## Python API

```python
from yolf import YOLF, YOLFA, YOLFS, detect

# Base, A, and S profiles share the same interface.
# "yolo26s.pt" is an example checkpoint.
model = YOLF("yolo26s.pt", device="cpu", confidence=0.25)
result = model.predict("aerial.jpg")

# One-line helper (constructs a detector for the call).
result = detect("image.jpg", model="yolo26s.pt", variant="s")

print(result.count)
result.save("annotated.jpg")
```

## CLI

```bash
yolf predict --model yolo26s.pt image.jpg --output annotated.jpg
yolf predict --model yolo26s.pt image.jpg --json > result.json
yolf serve --model yolo26s.pt --host 127.0.0.1 --port 8000
yolf env
yolf docs
yolf update --check
```

The server default host is `127.0.0.1`; pass `--host 0.0.0.0` only for remote
access and add `--api-key` before exposing it.

## REST server

```bash
pip install "yolf[detect,server]"
yolf serve --model yolo26s.pt --host 127.0.0.1 --port 8000 --device cpu
```

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"image_base64": "...", "confidence": 0.2}'
```

Add `YOLF_SERVER_API_KEY` or `--api-key` to require bearer authentication.
See the [server API](api.md#http-rest-server-api-precedence-hierarchy).

## Docker

The manual Release workflow can publish versioned runtime images when
`publish_docker: true` is selected. To build locally:

```bash
# CPU (supported)
docker build -f docker/Dockerfile.cpu -t yolf:cpu .
# OpenVINO CPU (supported)
docker build -f docker/Dockerfile.openvino -t yolf:openvino .

docker run -d \
  -p 5000:5000 \
  -v /path/to/weights:/app/weights \
  -e YOLF_MODEL=yolo26s.pt \
  --name yolf \
  yolf:cpu
```

CPU, OpenVINO CPU/GPU, Intel XPU, NVIDIA CUDA, ONNX Runtime, and native
TensorRT are supported. ROCm, Apple MPS, DirectML, Core ML, QNN, and RKNN are
in preview; the repository includes Dockerfiles for CPU, CUDA, ROCm, OpenVINO,
and XPU.

## Variants and presets

```python
base = YOLF("yolo26s.pt", variant="base")
aggressive = YOLFA("yolo26s.pt")
small = YOLFS("yolo26s.pt")
fast = YOLF("yolo26s.pt", preset="fast")
er = YOLF("yolo26s.pt", preset="effective_radius")
```

## Common parameters

| Parameter | Default | Purpose |
|---|---|---|
| `confidence` | `0.25` | Final confidence threshold. |
| `iou_threshold` | `0.4` (API) / `0.45` (YAML) | Detector NMS IoU. |
| `base_pass_iou` | `0.25` | Discovery-pass NMS IoU. |
| `base_pass_conf` | `0.05` | Discovery confidence. |
| `global_nms_threshold` | `0.4` | Global fusion IoU. |
| `fusion_centrality_weight` | `0.5` | Spatial-trust weight in fusion ranking. |
| `grid_size` | `640` | Coverage tile size in pixels. |
| `target_tile_size` | `320` | Dynamic crop size in pixels. |
| `max_targets` | `6` | Maximum dynamic crops. |
| `overlap` | `0.2` base / `0.0` A/S | Tile overlap. |
| `base_trust_px` | `160` | Size above which base boxes receive elevated trust. |
| `fragment_contain` | `0.8` base / off A/S | Fragment containment threshold. |
| `frs` | `true` | Avoid redundant refinement windows in covered areas. |
| `diagnostics` | `false` | Emit candidate/fusion trace. |

Full tables: [README hyperparameters](https://github.com/auraflaa/yolf#hyperparameters)
and [CLI reference](cli.md).

## Devices

```bash
yolf env
yolf predict --model yolo26s.pt image.jpg --device cpu
yolf predict --model yolo26s.pt image.jpg --device cuda          # supported
yolf predict --model yolo26s.pt image.jpg --device mps           # preview
yolf predict --model yolo26s.pt image.jpg --device xpu           # supported
yolf predict --model yolo26s.pt image.jpg --device intel:cpu     # supported
yolf predict --model yolo26s.pt image.jpg --device intel:gpu     # supported
```

See [Hardware acceleration](guide/hardware.md), [Edge deployment](guide/edge-deployment.md),
and [Runtime support](guide/backend-validation.md).

## Outputs

```python
result.boxes
result.scores
result.labels
result.to_dict()
result.to_coco()
result.to_pandas()      # requires pandas
result.plot()
result.save("annotated.jpg")
```

## Diagnostics and media

```bash
# Capture a literal Base YOLF pipeline trace and render the demo GIF
python scripts/media/make_assets.py capture \
  --image scene.jpg --model yolo26s.pt --variant base --output capture.json
python scripts/media/make_assets.py gif \
  --image scene.jpg --detections capture.json \
  --output docs-src/assets/yolf-demo.gif

# YOLF-S per-tile routing diagnostics
yolf predict --model yolo26s.pt scene.jpg --variant s --diagnostics --json > routing.json
```

See [`scripts/media/README.md`](https://github.com/auraflaa/yolf/blob/main/scripts/media/README.md) for banner and benchmark graphic regeneration commands.

## Custom detectors

YOLF's core is detector-agnostic; local tile decode/NMS belongs in the adapter.
See [Custom models](guide/custom-models.md).

## Documentation

- [Installation](installation.md)
- [Quickstart](quickstart.md)
- [Benchmarks](benchmarks.md)
- [Architecture](architecture.md)
- [Hyperparameters](hyperparameters.md)
- [API](api.md)
- [CLI](cli.md)
- [Troubleshooting](troubleshooting.md)
