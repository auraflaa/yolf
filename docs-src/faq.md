---
title: "FAQ"
description: "Frequently asked questions about YOLF installation, detectors, variants, hardware, server, Docker, outputs, updates, and contributions."
---

# Frequently Asked Questions

### What is YOLF?

YOLF is a training-free inference layer for high-resolution imagery. It wraps a
frozen detector and changes where that detector looks, adding adaptive focus
around dense, uncertain, or small-object regions while keeping a coverage
safety net and a global fusion step.

### Do I need to retrain my detector?

No. YOLF does not modify the detector's weights or architecture. It only
changes the context and resolution at which the detector is evaluated.

### Which package extra should I install?

From a source checkout:

- `pip install .` — core CLI, configuration, and evaluation surface without
  the detector stack.
- `pip install ".[detect]"` — detector inference.
- `pip install ".[server]"` — Flask/gunicorn server dependencies only.
- `pip install ".[detect,server]"` — REST inference server.

Once the first release is published, replace `.[` with `"yolf[`, for example
`pip install "yolf[detect]"`.

### Which Python versions are supported?

Python 3.9 through 3.13 are supported. CI covers the oldest supported release
and current Python versions.

### Does YOLF work on CPU?

Yes. CPU is a first-class fallback and is often the right choice for small
batches, development, and CI. The `auto` device policy selects an accelerator
only when one is available.

### Which devices and runtimes are supported?

CPU and **OpenVINO CPU** are supported today. CUDA, ROCm, Apple MPS, Intel XPU,
Windows DirectML/Qualcomm, ONNX Runtime providers, TensorRT engines, CoreML,
QNN, and Rockchip RKNN are in preview. See
[Runtime support](guide/backend-validation.md), [Hardware acceleration](guide/hardware.md),
and [Edge deployment](guide/edge-deployment.md).

### Does YOLF work with any object detector?

YOLF's orchestration is model-agnostic, but a detector is only truly integrated
when its **local tile post-processing** is handled correctly. YOLO NMS, DETR
query selection, segmentation mask NMS, and custom heads behave differently.
The shipped adapters cover common runtimes. For a new head or suppression
method, keep the library's local post-processing in the adapter while YOLF
retains coverage geometry, spatial trust, routing, and global fusion. See
[Custom models](guide/custom-models.md).

### Can I use my own NMS or an end-to-end detector?

Yes, when the detector library owns the local suppression or selection. Keep it
inside the adapter, then let global fusion resolve cross-tile duplicates. Avoid
applying the same suppression twice with conflicting thresholds. If the library
does not expose the model's post-processing, YOLF cannot safely fuse its outputs
yet. See the [custom models guide](guide/custom-models.md).

### What is the difference between Base YOLF, YOLF-A, and YOLF-S?

- **Base YOLF** is the balanced general-purpose profile for mixed-scale scenes.
- **YOLF-A** prioritizes targeted refinement before residual coverage, for
  crowded scenes.
- **YOLF-S** starts from a static grid and tile-level routing, for dedicated
  small-object domains such as aerial and satellite imagery.

All three share the same public API and deployment surfaces.

### How do I run the REST server?

```bash
pip install ".[detect,server]"
yolf serve --model yolo26s.pt --host 0.0.0.0 --port 8000 --device cpu
```

The server exposes prediction, health, runtime information, and metrics
endpoints. See [CLI: serve](cli.md) and the [server API](api.md#http-rest-server-api-precedence-hierarchy).

### How do I run YOLF in Docker?

No images are published to a registry yet. Build the runtime you need from the
repository. `YOLF_MODEL` is required; there is no default checkpoint:

```bash
# CPU (supported)
docker build -f docker/Dockerfile.cpu -t yolf:cpu .
docker run -p 5000:5000 -e YOLF_MODEL=yolo26s.pt -v ./weights:/app/weights yolf:cpu

# OpenVINO CPU (supported)
docker build -f docker/Dockerfile.openvino -t yolf:openvino .
docker run -p 5000:5000 -e YOLF_MODEL=yolo26s.pt -v ./weights:/app/weights yolf:openvino
```

The repository also contains CUDA, ROCm, and Intel XPU Dockerfiles plus a
Compose file with runtime-specific profiles. See [Installation](installation.md)
and [Quickstart](quickstart.md#3-modality-2-containerized-docker-server-volume-weights).

### Where are model weights stored?

YOLF resolves checkpoints from local paths, `YOLF_WEIGHTS_DIR`, `./weights`,
`~/.cache/yolf/weights`, or recognized Ultralytics model names. The package
does not bundle weights.

### What does `predict()` return?

A `DetectionResult` with boxes, scores, labels, class IDs, metadata, timings,
and analytics helpers such as `to_dict()`, `to_coco()`, `to_pandas()`, `plot()`,
and `save()`. See [Python API](api.md#class-detectionresult).

### How do I update YOLF?

```bash
yolf update --check
yolf update --yes
```

For production, pin an exact version and roll out a new image or environment.
See [Updating YOLF](updating.md).

### Does YOLF send telemetry?

The package does not send image, model, or inference telemetry. The update
check contacts PyPI only for version metadata and stores a local timestamp
cache. See [Security policy](https://github.com/auraflaa/yolf/blob/main/docs-src/security.md) and [Updating](updating.md).

### How do I contribute?

Work on `dev`; open pull requests against `dev`. Maintainers promote tested
changes to `main`. See [Contributing](https://github.com/auraflaa/yolf/blob/main/docs-src/contributing.md).

### Where do I report a bug or security issue?

Use the GitHub issue templates for bugs and feature requests. Report security
issues privately through the repository Security tab or the contact in the
[security policy](https://github.com/auraflaa/yolf/blob/main/docs-src/security.md).
