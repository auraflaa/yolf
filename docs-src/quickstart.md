---
title: "Quickstart"
description: "Run adaptive small-object detection in Python, from the CLI, through the REST server, or in Docker. Includes Python API and JSON output examples."
---

# YOLF Quickstart Guide

Get up and running with YOLF across its 3 distinct execution modalities.

!!! note "Accelerator status"
    Only CPU and OpenVINO CPU are verified. CUDA, ROCm, MPS, XPU, and DirectML
    are under review and testing. If you run one, please open a
    [Backend Validation Report](https://github.com/auraflaa/yolf/issues/new?template=backend_validation.yml).

---

## 1. Installation

```bash
pip install "yolf[detect]"
```

Add the `server` extra for the REST service, or use `"yolf[detect,server]"` for
both:

```bash
pip install "yolf[detect,server]"
```

The bare `pip install yolf` installs only the core package: the CLI starts, but
detector construction raises `MissingDependencyError` with an install hint.

Verify your installation and GPU acceleration compatibility:
```bash
yolf --env
yolf --version
```

---

## 2. Modality 1: Python Package & Framework

Use YOLF directly inside your Python codebase, notebooks, and pipelines with zero server overhead.

```python
from yolf import YOLF, YOLFA, YOLFS, detect

# 1. Initialize detector with desired framework variant
detector = YOLF(
    model="yolov8x.pt",           # Checkpoint path, name, or HF ID
    variant="base",               # 'base', 'a', or 's'
    confidence=0.25,
    iou_threshold=0.4,
    grid_size=640,
    zoom_size=320,
    enable_zoom=True,
    device="cuda",                # under review and testing; "cpu" is verified
)

# 2. Run inference on file paths, NumPy arrays (BGR), or PIL Images
result = detector.predict("aerial_recon.jpg")
# Or callable shorthand: result = detector(image_array)

# 3. Print formatted telemetry & timing summary
print(result.summary())

# 4. Access detections and export to standard formats
boxes   = result.boxes            # np.ndarray shape (N, 4) in [x1, y1, x2, y2]
scores  = result.scores           # np.ndarray shape (N,)
labels  = result.labels           # List[str] class names
df      = result.to_pandas()      # Pandas DataFrame (requires the bench extra)
coco    = result.to_coco()        # COCO prediction format
dict_res= result.to_dict()        # List of detection dicts

# 5. Save visual annotations
result.save("detections.jpg")
annotated_bgr = result.plot()

# 6. Direct one-line detection
res = detect("image.png", model="yolov8n.pt", variant="s", enable_zoom=True)
```

---

## 3. Modality 2: Containerized Docker Server (Volume Weights)

Deploy YOLF as an isolated microservice container with local model checkpoints attached via volume mounts.

### Released CPU and CUDA Images (Docker Hub)

CPU and CUDA server images are published on Docker Hub with the same version as
the PyPI release. Pin an exact tag in production; `latest` tracks the newest
CPU release. The CUDA image is published for evaluation and remains **under
review and testing**.

```bash
# CPU (verified) — any x86_64 Docker host
docker pull auraflaa/yolf:cpu

docker run -d \
  -p 5000:5000 \
  -v /path/to/local/weights:/app/weights \
  -e YOLF_VARIANT=s \
  -e YOLF_MODEL=yolov8n.pt \
  -e YOLF_DEVICE=cpu \
  --name yolf-cpu-server \
  auraflaa/yolf:cpu
```

```bash
# CUDA (under review and testing) — NVIDIA GPU + NVIDIA Container Toolkit
docker pull auraflaa/yolf:gpu

docker run -d --gpus all \
  -p 5000:5000 \
  -v /path/to/local/weights:/app/weights \
  -e YOLF_VARIANT=base \
  -e YOLF_MODEL=yolov8x.pt \
  -e YOLF_DEVICE=cuda \
  --name yolf-gpu-server \
  auraflaa/yolf:gpu
```

Tags `:0.0.1`, `:latest`, `:cpu`, and `:cpu-0.0.1` are CPU. CUDA tags `:gpu`,
`:cuda`, `:gpu-0.0.1`, and `:cuda-0.0.1` are under review and testing. The
CUDA image can run on a CPU-only host with `-e YOLF_DEVICE=cpu`, but the CPU
tag is the correct choice there.

If the weights volume is empty, the server downloads `YOLF_MODEL` on first
start and reuses the cached file afterwards. Set `YOLF_SERVER_API_KEY` to
require bearer authentication. The available tags and the Docker Hub secret
setup are documented in [Releasing & Versioning](releasing.md#docker-hub-tags).

### Build the GPU Container Locally

The CUDA image is built from source at the tagged commit (under review and
testing). Pass the same version so the installed package and OCI labels stay
aligned with PyPI:

```bash
docker build \
  --build-arg YOLF_BUILD_VERSION=0.0.1 \
  -t yolf:0.0.1-gpu -f docker/Dockerfile.gpu .

docker run -d --gpus all \
  -p 5000:5000 \
  -v /path/to/local/weights:/app/weights \
  -e YOLF_VARIANT=base \
  -e YOLF_MODEL=yolov8x.pt \
  -e YOLF_DEVICE=cuda \
  --name yolf-gpu-server \
  yolf:0.0.1-gpu
```

### Build the CPU Container Locally

```bash
docker build -t yolf:0.0.1-cpu -f docker/Dockerfile.cpu .

docker run -d \
  -p 5000:5000 \
  -v /path/to/local/weights:/app/weights \
  -e YOLF_VARIANT=s \
  -e YOLF_MODEL=yolov8n.pt \
  -e YOLF_DEVICE=cpu \
  --name yolf-cpu-server \
  yolf:0.0.1-cpu
```

### Multi-Variant Orchestration via Docker Compose

The CPU and GPU profiles are separate so the two base servers cannot bind the
same host port:

```bash
docker compose -f docker/docker-compose.yml --profile cpu up -d
docker compose -f docker/docker-compose.yml --profile gpu up -d
```

---

## 4. Modality 3: Standalone Host System Endpoint Server

Run YOLF directly as a service on your workstation or host system:

```bash
# Launch server via unified CLI
yolf serve --variant base --port 5000 --model weights/yolov8x.pt --device cuda

# Or run via Python module
python -m yolf.server --variant s --port 5000 --model weights/yolov8x.pt
```

### REST API Usage:

#### Health & Diagnostics
```bash
# Liveness probe
curl http://localhost:5000/health

# Diagnostic info (GPU status, parameters, version)
curl http://localhost:5000/info
```

#### Running Predictions
```bash
# 1. Multipart file upload:
curl -X POST http://localhost:5000/predict \
  -F "file=@aerial.jpg" \
  -F "confidence=0.3" \
  -F "enable_zoom=true"

# 2. JSON payload with image path (requires --allow-local-paths):
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"image_path": "aerial.jpg", "confidence": 0.25, "grid_size": 640}'

# 3. JSON payload with Base64:
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"image_base64": "<base64_string>", "variant": "a"}'
```

---

## 5. CLI Quick Commands

```bash
# Run prediction and save annotated image
yolf predict aerial.jpg --variant base --conf 0.25 --output output.jpg

# Print JSON detection output
yolf predict aerial.jpg --variant s --json

# Run without Layer 2 zoom refinement
yolf predict aerial.jpg --variant base --no-zoom

# Explore help without reading a wall of flags
yolf
yolf help detect

# Check for a newer release
yolf update --check
```
