<div align="center">

# YOLF — You Look Only Focused

**Adaptive Small-Object Detection for High-Resolution Imagery**

<p align="center">
  <a href="https://github.com/auraflaa/yolf/actions/workflows/tests.yml"><img src="https://github.com/auraflaa/yolf/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <a href="https://auraflaa.github.io/yolf/"><img src="https://img.shields.io/badge/docs-GitHub_Pages-blue.svg" alt="Documentation"></a>
  <a href="https://pypi.org/project/yolf/"><img src="https://img.shields.io/pypi/v/yolf?color=black" alt="PyPI"></a>
  <a href="https://pypi.org/project/yolf/"><img src="https://img.shields.io/badge/python-3.9+-blue.svg" alt="Python 3.9+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License"></a>
</p>

[Overview](#overview) •
[Key Features](#key-features) •
[Installation](#installation) •
[Quickstart](#quickstart) •
[Paradigms](#paradigms) •
[Execution Modes](#execution-modes) •
[Supported Formats](#supported-formats--integrations) •
[Documentation](#documentation)

</div>

<p align="center">
  <img src="docs/assets/yolf-banner.jpg" alt="YOLF boat detections overlaid on an aerial marina image" width="100%">
</p>

---

## Overview

Standard object detectors are trained on fixed input resolutions (e.g., $640 \times 640$). When applied to high-resolution aerial, satellite, surveillance, or maritime imagery, small and distant objects lose critical pixel details or are missed entirely. Uniform sliding window techniques waste compute scanning empty backgrounds and frequently slice targets across tile boundaries.

**YOLF (You Look Only Focused)** provides an **evidence-driven adaptive inference framework**:
- **Focus where it matters**: Discovers candidate regions dynamically and allocates fine-grained inspection only where small objects are likely present.
- **Zero retraining**: Works out-of-the-box with existing, frozen model weights (Ultralytics YOLOv8/v10/v11, RT-DETR, and Hugging Face Transformers).
- **Intelligent multi-scale fusion**: Harmonizes global scene context with localized high-resolution detections while filtering boundary artifacts.

<p align="center">
  <img src="docs/assets/yolf-demo.gif" alt="Animated YOLF focus window sweeping across a motorway and revealing vehicle detections" width="100%">
</p>

<p align="center">
  <sub>An adaptive focus window reveals YOLF detections as it sweeps a 1068 &times; 580 frame. Aerial and motorway demo imagery from <a href="https://github.com/obss/sahi">SAHI</a> (MIT); detections from YOLF with YOLOv8x. <a href="docs/assets/ATTRIBUTION.txt">Media attribution</a>.</sub>
</p>

---

## Key Features

- **Training-Free**: Plug-and-play with pre-trained PyTorch and Ultralytics models. No fine-tuning, annotations, or retraining required.
- **Adaptive Region Allocation**: Dynamically prioritizes compute on dense and ambiguous regions rather than uniform grid slicing.
- **Boundary-Aware Merging**: Multi-scale fusion resolves cross-tile boundaries and eliminates duplicate partial detections.
- **Flexible Execution**: Use it as a Python library, a direct CLI utility, or a containerized REST microservice.
- **Rich Telemetry**: Provides instant post-run statistics including small-object ratios, object density per megapixel, and execution latency.
- **Standard Exports**: Export detections directly to Pandas DataFrames, COCO JSON, or NumPy arrays.

---

## Installation

The core package is import-light and installs the CLI, configuration system, and
evaluation library:

```bash
pip install yolf
```

Pin an exact release in production (`pip install "yolf==0.0.1"`); the package
version is derived from the Git release tag, so the PyPI version and the Docker
image tag always match. See [Releasing & Versioning](https://auraflaa.github.io/yolf/releasing/).

The detector stack (PyTorch, Torchvision, Ultralytics, OpenCV, Pillow) is an
optional extra because it is large and platform-specific:

```bash
# Detector + Python API + CLI inference
pip install "yolf[detect]"

# REST inference server
pip install "yolf[server]"

# Detector and server together
pip install "yolf[detect,server]"
```

CUDA, ROCm, Apple MPS, and CPU execution are selected by the installed PyTorch
build; there is no separate GPU extra. Install the PyTorch build that matches
your hardware first if you need a specific accelerator, then install
`"yolf[detect]"`.

For Intel hardware, `pip install "yolf[openvino]"` enables OpenVINO execution:
`--device openvino` selects the Intel GPU when one is present and otherwise
OpenVINO CPU, while `--device intel:gpu` fails fast with an actionable error if
no GPU plugin exists. Auto-detection never selects OpenVINO CPU, since PyTorch
CPU is the better default there.

### Optional Extras

```bash
# Benchmark export helpers (pandas, matplotlib)
pip install "yolf[bench]"

# Hugging Face model adapters
pip install "yolf[hf]"

# OpenVINO execution
pip install "yolf[openvino]"

# Documentation dependencies
pip install "yolf[docs]"

# Full bundle with development and testing tools
pip install "yolf[all]"
```

Calling `YOLF(...)` without the detector extra raises
`MissingDependencyError` with the exact install command instead of an import
traceback.

---

## Quickstart

### Python API

Run adaptive inference in just a few lines of code:

```python
from yolf import YOLF

# 1. Initialize detector with pre-trained weights
detector = YOLF(model="yolov8x.pt")

# 2. Run adaptive inference on an image
results = detector.predict("high_resolution_image.jpg")

# 3. Access detections and telemetry
print(f"Total detections: {results.count}")
print(f"Small object ratio: {results.small_object_ratio:.2%}")
print(f"Latency: {results.latency_ms:.1f} ms")

# 4. Save visualization or export data
results.save("annotated_output.jpg")
df = results.to_pandas()
coco_results = results.to_coco()
```

Convenience one-liner:
```python
from yolf import detect

results = detect("high_resolution_image.jpg", model="yolov8n.pt")
```

### Command Line Interface (CLI)

Run inference on one image, pipe structured JSON into scripts, or start the REST
server:

```bash
# Run prediction and save an annotated visualization
yolf predict image.jpg --model yolov8x.pt --output output.jpg

# Machine-readable JSON envelope (logs stay on stderr)
yolf predict image.jpg --json | jq '.detections'

# Small-object aerial preset on Intel OpenVINO (GPU when available)
yolf predict aerial.tif --variant s --device openvino

# Launch the HTTP inference server
yolf serve --port 8000 --variant base --device cuda
```

`yolf predict --quiet` suppresses the summary table for scripts; `yolf --help`,
`yolf predict --help`, and `yolf serve --help` list every flag.

---

## Paradigms

YOLF provides three specialized paradigms to match your target domain:

| Paradigm | Focus | Best For |
|---|---|---|
| **Base YOLF (`yolf`)** | **Balanced Global & Focused Local** | General imagery containing both large contextual elements and small targets. |
| **YOLF-A (`yolf_a`)** | **Density-Prioritized Refinement** | Crowded scenes where small targets congregate in dense clusters. |
| **YOLF-S (`yolf_s`)** | **High-Resolution Static Tiling** | Dedicated small-object domains (aerial, satellite, maritime) with extreme scale variations. |

To switch paradigms, pass the `variant` parameter:
```python
detector = YOLF(model="yolov8x.pt", variant="s")
```
Or via CLI:
```bash
yolf predict aerial.jpg --variant s
```

---

## Execution Modes

YOLF is designed for flexibility across research and production environments:

1. **Python Library**: Seamless integration into Jupyter notebooks, PyTorch pipelines, and custom computer vision applications.
2. **CLI Utility**: Fast terminal workflow for scripting, batch jobs, and dataset inspections.
3. **REST API Microservice**: Serve inference via HTTP endpoints for production architectures:
   ```bash
   yolf serve --model yolov8x.pt --port 5000
   ```
4. **Docker Deployment**: Pull the released CPU server image from Docker Hub and mount a weights volume. Pin the same version you use on PyPI:
   ```bash
   docker pull auraflaa/yolf:0.0.1
   docker run -p 5000:5000 -v ./weights:/app/weights auraflaa/yolf:0.0.1
   ```
   The container auto-downloads `YOLF_MODEL` into the weights volume on first
   start. See [Docker deployment](https://auraflaa.github.io/yolf/quickstart/#3-modality-2-containerized-docker-server-volume-weights) and [Docker Hub tags](https://auraflaa.github.io/yolf/releasing/#docker-hub-tags).
   Build the GPU image from source with `docker/Dockerfile.gpu` when needed.

---

## Supported Formats & Integrations

- **Input Types**: File paths, PIL Images, OpenCV BGR NumPy arrays, image URLs, and Base64 strings.
- **Model Checkpoints**: Ultralytics YOLO (`yolov8*.pt`, `yolov10*.pt`, `yolov11*.pt`, `rtdetr*.pt`), custom local checkpoints, and Hugging Face vision models.
- **Output Formats**: Bounding boxes (`[x1, y1, x2, y2]`), confidence scores, class labels, Pandas DataFrame, COCO JSON, and annotated images.

---

## Documentation

Comprehensive guides, API references, and deployment manuals are available on GitHub Pages:

👉 **[https://auraflaa.github.io/yolf/](https://auraflaa.github.io/yolf/)**

- [Quickstart Guide](https://auraflaa.github.io/yolf/quickstart/)
- [Python API Reference](https://auraflaa.github.io/yolf/api/)
- [CLI Reference](https://auraflaa.github.io/yolf/cli/)
- [System Architecture](https://auraflaa.github.io/yolf/architecture/)
- [Hardware Acceleration](https://auraflaa.github.io/yolf/guide/hardware/)
- [Troubleshooting & Errors](https://auraflaa.github.io/yolf/errors/)

---

## Contributing

We welcome community contributions, bug reports, and suggestions!
Please read our [Contributing Guidelines](CONTRIBUTING.md) and [Code of Conduct](CODE_OF_CONDUCT.md) before submitting pull requests.

---

## License

YOLF is open-source software licensed under the [Apache 2.0 License](LICENSE).
