---
title: "Quickstart"
description: "Run adaptive small-object detection in Python, from the CLI, through the REST server, or in Docker. Includes Python API and JSON output examples."
---

# YOLF Quickstart Guide

Get up and running with YOLF across its 3 distinct execution modalities.

---

## 1. Installation

YOLF is pre-release and not on PyPI yet. Install from a clone:

```bash
git clone https://github.com/auraflaa/yolf.git
cd yolf
pip install ".[detect]"
```

Add the `server` extra for the REST service:

```bash
pip install ".[detect,server]"
```

The core package alone installs with `pip install .`: the CLI starts, but
detector construction raises `MissingDependencyError` with an install hint.
Once the first release is published, the same extras will be available from
PyPI, for example `pip install "yolf[detect]"`.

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
    model="yolo26s.pt",           # Checkpoint path, name, or HF ID
    variant="base",               # 'base', 'a', or 's'
    confidence=0.25,
    iou_threshold=0.4,
    grid_size=640,
    zoom_size=320,
    enable_zoom=True,
    device="cpu",                 # "intel:cpu" also supported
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
df      = result.to_pandas()      # Pandas DataFrame (requires pandas)
coco    = result.to_coco()        # COCO prediction format
dict_res= result.to_dict()        # List of detection dicts

# 5. Save visual annotations
result.save("detections.jpg")
annotated_bgr = result.plot()

# 6. Direct one-line detection
res = detect("image.png", model="yolo26s.pt", variant="s", enable_zoom=True)
```

`model` is required in every API call; YOLF does not pick a checkpoint for you.
The same applies to `--model` in the CLI and `YOLF_MODEL` in containers.

---

## 3. Modality 2: Containerized Docker Server (Volume Weights)

Deploy YOLF as an isolated microservice container with local model checkpoints attached via volume mounts.

### Build a runtime container

No server images are published to a public registry yet. Build the runtime your
host can execute from the included Dockerfiles. Every image requires
`YOLF_MODEL`; there is no bundled or default checkpoint. The server downloads
the requested checkpoint into `/app/weights` on first start.

CPU (supported) — any x86_64 Docker host:

```bash
docker build -t yolf:cpu -f docker/Dockerfile.cpu .
docker run -d \
  -p 5000:5000 \
  -v /path/to/local/weights:/app/weights \
  -e YOLF_VARIANT=s \
  -e YOLF_MODEL=yolo26s.pt \
  --name yolf-cpu-server \
  yolf:cpu
```

OpenVINO CPU (supported) — installs the OpenVINO runtime and defaults to
`YOLF_DEVICE=intel:cpu`:

```bash
docker build -t yolf:openvino -f docker/Dockerfile.openvino .
docker run -d \
  -p 5000:5000 \
  -v /path/to/local/weights:/app/weights \
  -e YOLF_VARIANT=base \
  -e YOLF_MODEL=yolo26s.pt \
  --name yolf-openvino-server \
  yolf:openvino
```

For an Intel GPU, add `--device=/dev/dri -e YOLF_DEVICE=intel:gpu` and a
non-conflicting host port such as `-p 5003:5000`.

CUDA (in preview) — NVIDIA GPU plus the NVIDIA Container Toolkit:

```bash
docker build -t yolf:gpu -f docker/Dockerfile.gpu .
docker run -d --gpus all \
  -p 5000:5000 \
  -v /path/to/local/weights:/app/weights \
  -e YOLF_VARIANT=base \
  -e YOLF_MODEL=yolo26s.pt \
  --name yolf-gpu-server \
  yolf:gpu
```

Intel XPU (in preview) — Intel GPU with the host Level Zero runtime and
`/dev/dri` exposed:

```bash
docker build -t yolf:xpu -f docker/Dockerfile.xpu .
docker run -d --device=/dev/dri \
  -p 5004:5000 \
  -v /path/to/local/weights:/app/weights \
  -e YOLF_MODEL=yolo26s.pt \
  --name yolf-xpu-server \
  yolf:xpu
```

The AMD ROCm image builds from `docker/Dockerfile.rocm` and needs
`--device=/dev/kfd --device=/dev/dri --group-add video --ipc=host`.

If the weights volume is empty, the server downloads the checkpoint named by
`YOLF_MODEL` on first start and reuses the cached file afterwards. Set
`YOLF_SERVER_API_KEY` to require bearer authentication. When images are
published, tags will follow the same version as the package release.

### Multi-Variant Orchestration via Docker Compose

Each runtime has its own profile. Compose requires `YOLF_MODEL`; no checkpoint
is defaulted. Run one at a time unless you change the host port, because the
CPU and OpenVINO profiles both bind host port `5000`:

```bash
export YOLF_MODEL=yolo26s.pt
docker compose -f docker/docker-compose.yml --profile cpu up -d
docker compose -f docker/docker-compose.yml --profile gpu up -d
docker compose -f docker/docker-compose.yml --profile openvino up -d
docker compose -f docker/docker-compose.yml --profile openvino-gpu up -d
docker compose -f docker/docker-compose.yml --profile xpu up -d
```

The GPU profile starts Base, A, and S servers on ports `5000`-`5002`. The
OpenVINO GPU and XPU profiles use ports `5003` and `5004`.

---

## 4. Modality 3: Standalone Host System Endpoint Server

Run YOLF directly as a service on your workstation or host system:

```bash
# Launch server via unified CLI
yolf serve --variant base --port 5000 --model weights/yolo26s.pt --device cuda

# Or run via Python module
python -m yolf.server --variant s --port 5000 --model weights/yolo26s.pt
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
yolf predict --model yolo26s.pt aerial.jpg --variant base --conf 0.25 --output output.jpg

# Print JSON detection output
yolf predict --model yolo26s.pt aerial.jpg --variant s --json

# Run without Layer 2 zoom refinement
yolf predict --model yolo26s.pt aerial.jpg --variant base --no-zoom

# Explore help without reading a wall of flags
yolf
yolf help detect

# Check for a newer release
yolf update --check
```
