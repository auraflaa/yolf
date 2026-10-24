<div align="center">

# YOLF — You Look Only Focused

**Training-free adaptive small-object detection for high-resolution imagery**

<p align="center">
  <a href="https://github.com/auraflaa/yolf/actions/workflows/tests.yml"><img src="https://github.com/auraflaa/yolf/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <a href="https://auraflaa.github.io/yolf/"><img src="https://img.shields.io/badge/docs-GitHub_Pages-blue.svg" alt="Documentation"></a>
  <a href="https://pypi.org/project/yolf/"><img src="https://img.shields.io/pypi/v/yolf?color=black" alt="PyPI"></a>
  <a href="https://pypi.org/project/yolf/"><img src="https://img.shields.io/badge/python-3.9+-blue.svg" alt="Python 3.9+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License"></a>
  <a href="https://github.com/auraflaa/yolf/stargazers"><img src="https://img.shields.io/github/stars/auraflaa/yolf?style=social" alt="GitHub stars"></a>
</p>

</div>

---

## What is YOLF?

Standard object detectors trained on $640\times 640$ pixel inputs miss small and distant objects in high-resolution, multi-megapixel imagery. Brute-force sliding windows (such as uniform grid tiling) waste immense computational budgets running detectors over empty backgrounds and cause severe boundary fragmentation.

**YOLF** wraps frozen, off-the-shelf object detectors (such as YOLOv8, YOLOv10, or RT-DETR) and provides an **evidence-driven adaptive inference pipeline**:
1. **Global Discovery (Base Pass):** Inspects the full image once to establish scene context, detect large objects, and surface low-confidence small-object candidate priors.
2. **Coverage Grid (Layer 1):** Covers the image with native-resolution 640 px tiles.
3. **Uncertainty Windows (Layer 2):** Clusters small, low-confidence base detections and allocates high-resolution 320 px (2x zoom) windows only where the detector is unsure.
4. **Boundary & Fragment Filtering:** Rejects truncated detections cut by inner tile/window borders (`grid_edge_drop: true`, `zoom_filter: true`).
5. **Centrality NMS Fusion:** Merges multi-scale detections weighted by tile-local centrality, preserving large base detections (`base_trust_px: 160`) at fusion IoU 0.4.
6. **Fragment Containment:** Drops fused boxes lying $\ge 80\%$ inside trusted base boxes (`fragment_contain: 0.8`).

**Zero retraining required:** Plug-and-play with standard PyTorch or Ultralytics model weights.

---

## The Three YOLF Paradigms

| Framework | Architecture & Flow | Ideal Scenario |
|---|---|---|
| **Base YOLF (`yolf`)** | **Standard Balanced Approach**: Global base pass $\rightarrow$ 640 px coverage grid $\rightarrow$ 320 px uncertainty zoom $\rightarrow$ Centrality NMS + Containment. | General multi-scale scenes where small, medium, and large objects coexist. |
| **YOLF-A (`yolf_a`)** | **Aggressive Refinement Approach**: Refinement-first targeted allocation prioritizing high-uncertainty / high-density regions before allocating residual coverage. | Crowded, dense scenes where object clustering priors dominate over uniform tiling. |
| **YOLF-S (`yolf_s`)** | **Small-Object Variant (NOT a successor)**: Static-first adaptive inference that skips the initial base pass to prevent downsampling collapse on $< 16\text{ px}$ objects, routing via tile Effective Radius. | Pure small-object aerial, satellite, and maritime imagery. |

> [!IMPORTANT]
> **YOLF-S is an architectural variant, NOT a successor to Base YOLF.** Skipping the global base pass protects tiny objects ($< 16\text{ px}$) from downsampling collapse, but creates vulnerability when large objects span tile boundaries without a global anchor.

---

## Package Management & Installation

YOLF complies with modern PEP 517 / PEP 621 packaging standards via `pyproject.toml`.

### Basic Installation

```bash
pip install yolf
```

### Installation with Optional Extras

```bash
# GPU support (PyTorch + CUDA)
pip install yolf[gpu]

# Documentation dependencies (MkDocs Material + MkDocstrings)
pip install yolf[docs]

# Development & testing tooling (pytest, ruff, build, twine)
pip install yolf[dev]

# Full bundle
pip install yolf[all]
```

### Building from Source

```bash
git clone https://github.com/auraflaa/yolf.git
cd yolf
pip install -e .

# Or build wheel & sdist distributions
python -m build
```

---

## Model Weights Management & Download Pre-Checks

YOLF uses a strict, deterministic resolution hierarchy for model weights to guarantee reproducibility and prevent unexpected network calls.

### Resolution Hierarchy

```mermaid
graph TD
    A["model parameter"] --> B{"Is Model Object\nor Existing File?"}
    B -- Yes --> C["Load Directly (No Network)"]
    B -- No --> D{"Search Directory\nHierarchy"}
    D --> E["1. ./weights/<name>"]
    D --> F["2. ~/.cache/yolf/weights/<name>"]
    D --> G["3. $YOLF_WEIGHTS_DIR/<name>"]
    E & F & G --> H{"File Exists\nLocally?"}
    H -- Yes --> C
    H -- No --> I{"Is Known Ultralytics\nModel (yolov8*.pt)?"}
    I -- Yes --> J["Download from Official CDN to weights/"]
    I -- No --> K["Raise ModelNotFoundError with Remediation"]
```

1. **In-Memory Instances:** Passing an instantiated detector (e.g. `ultralytics.YOLO` or PyTorch `nn.Module`) uses the model directly with zero filesystem lookups.
2. **Explicit Filepath:** Passing an absolute or relative path (e.g. `./weights/custom_yolo.pt`) loads the file directly.
3. **Directory Search:** YOLF searches in:
   - Current project directory: `./weights/<model_name>`
   - User home cache: `~/.cache/yolf/weights/<model_name>`
   - Custom environment variable: `$YOLF_WEIGHTS_DIR/<model_name>`
4. **Pre-Check Download Rule:** Automatic downloading is **only** attempted if the checkpoint is absent locally **and** the model name matches an official Ultralytics checkpoint (`yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`, `yolov8l.pt`, `yolov8x.pt`). Custom weights are never downloaded blindly; missing custom weights raise an immediate `ModelNotFoundError` with actionable remediation.

---

## The Three Execution Modalities

YOLF supports three distinct, non-conflicting execution modalities sharing the exact same underlying algorithmic core, model adapters, and hyperparameter options:

```
                            +---------------------------------------+
                            |             YOLF Core API             |
                            |      (Unified Engine / Adapters)      |
                            |  YOLF / YOLFA / YOLFS / detect()      |
                            |  Models: Ultralytics (YOLO+RT-DETR)   |
                            |  Models: HF Transformers (DETR, etc.) |
                            |  Global Centrality NMS v4             |
                            +---------------------------------------+
                                                |
              +---------------------------------+---------------------------------+
              |                                 |                                 |
              v                                 v                                 v
     +------------------+             +-------------------+             +-------------------+
     |   MODALITY 1:    |             |    MODALITY 2:    |             |    MODALITY 3:    |
     |  Python Package  |             |  Docker Container |             |  Endpoint Server  |
     |   & Framework    |             |    (with Volume   |             |   (Direct Host    |
     | (like SAHI/Torch)|             |  Attached Weights)|             |     Service)      |
     +------------------+             +-------------------+             +-------------------+
     | from yolf import |             | docker run ...    |             | yolf serve        |
     |   YOLF, detect   |             | -v ./weights:/app |             | --port 5000       |
     | res = detector() |             | -p 5000:5000      |             | --variant base    |
     | res.to_pandas()  |             | yolf:latest-gpu   |             | REST Endpoints:   |
     | res.to_coco()    |             | Auto-loads mounted|             | POST /predict     |
     | res.plot()       |             | checkpoint weights|             | GET /health       |
     | res.summary()    |             | Docker Compose    |             | GET /info         |
     +------------------+             +-------------------+             +-------------------+
```

### Modality 1: Python Package & Framework (like SAHI & Synapse)

Use YOLF directly inside Python scripts, Jupyter notebooks, automated training loops, and robotics pipelines without running background servers.

```python
from yolf import YOLF, YOLFA, YOLFS, detect

# 1. Initialize detector with automatic hardware acceleration (CUDA, MPS, XPU, CPU)
detector = YOLF(
    model="yolov8x.pt",           # Checkpoint name, file path, or instantiated model
    variant="base",               # 'base', 'a' (aggressive), or 's' (small-object)
    confidence=0.25,              # Detection confidence threshold
    iou_threshold=0.4,            # Centrality NMS fusion threshold
    grid_size=640,                # Slice coverage dimension (px)
    zoom_size=320,                # Layer 2 zoom crop size (px)
    enable_zoom=True,             # Adaptive zoom refinement toggle
    device="cuda",                # Auto-detects CUDA / MPS / XPU / CPU
)

# 2. Run inference on filepaths, OpenCV BGR arrays, PIL Images, or URLs
results = detector.predict("aerial_recon.jpg")
# Or call directly as a callable: results = detector(image_array)

# 3. Access detections and export to standard formats
print(results.summary())          # Telemetry and patch processing summary
boxes   = results.boxes           # np.ndarray shape (N, 4) in [x1, y1, x2, y2]
scores  = results.scores          # np.ndarray shape (N,)
labels  = results.labels          # List[str] class names
df      = results.to_pandas()     # Pandas DataFrame
coco    = results.to_coco()       # COCO-compliant JSON dictionary
records = results.to_dict()       # List[dict] records

# 4. Save annotated visualization
results.save("annotated.jpg")
annotated_bgr = results.plot()

# 5. One-line convenience helper
res = detect("aerial_recon.jpg", model="yolov8n.pt", variant="s", enable_zoom=True)
```

### Modality 2: Containerized Docker Image as a Server (Volume-Mounted Weights)

Deploy YOLF as an isolated containerized microservice. Model weights are mounted into `/app/weights` so containers start instantly without downloading checkpoints.

#### Run with GPU Acceleration (NVIDIA CUDA):
```bash
# Build GPU image
docker build -t yolf:latest-gpu -f docker/Dockerfile.gpu .

# Run container with volume-mounted model checkpoints
docker run -d --gpus all \
  -p 5000:5000 \
  -v /path/to/local/weights:/app/weights \
  -e YOLF_VARIANT=base \
  -e YOLF_MODEL=yolov8x.pt \
  -e YOLF_DEVICE=cuda \
  --name yolf-server \
  yolf:latest-gpu
```

#### Run with CPU / OpenVINO:
```bash
# Build CPU image
docker build -t yolf:latest-cpu -f docker/Dockerfile.cpu .

docker run -d \
  -p 5000:5000 \
  -v /path/to/local/weights:/app/weights \
  -e YOLF_VARIANT=s \
  -e YOLF_MODEL=yolov8n.pt \
  -e YOLF_DEVICE=cpu \
  --name yolf-cpu-server \
  yolf:latest-cpu
```

#### Multi-Variant Orchestration via Docker Compose:
The provided `docker/docker-compose.yml` spins up all three variants on separate ports with shared volume-mounted weights:
- Base YOLF on port `5000`
- YOLF-A on port `5001`
- YOLF-S on port `5002`

```bash
docker compose -f docker/docker-compose.yml up -d
```

### Modality 3: Standalone Host System Endpoint Server

Run YOLF directly as a system service or developer server on your workstation or VM. All algorithmic and fusion hyperparameters can be supplied directly as CLI arguments to configure server defaults:

```bash
# Launch server via unified CLI with custom hyperparameters
yolf serve --variant base --port 5000 --model yolov8x.pt --device cuda \
  --confidence 0.3 \
  --iou-threshold 0.4 \
  --grid-size 640 \
  --zoom-size 320 \
  --enable-zoom \
  --alpha-c 1.0 \
  --centrality-mode v4 \
  --fusion centrality_nms

# Or run via Python module
python -m yolf.server --variant s --port 5000 --model yolov8x.pt
```

#### REST API Endpoints:
- `GET /health` — Liveness & readiness check probe:
  ```bash
  curl http://localhost:5000/health
  # {"device":"cuda:0","model":"yolov8x.pt","status":"healthy","variant":"base","version":"0.1.0"}
  ```
- `GET /info` — Hardware acceleration and active configuration diagnostics:
  ```bash
  curl http://localhost:5000/info
  ```
- `POST /predict` — High-resolution inference (supports multipart uploads, JSON local paths, URLs, or Base64):
  ```bash
  # 1. Multipart file upload:
  curl -X POST http://localhost:5000/predict \
    -F "file=@aerial.jpg" \
    -F "confidence=0.3" \
    -F "enable_zoom=true"

  # 2. JSON with image path or URL:
  curl -X POST http://localhost:5000/predict \
    -H "Content-Type: application/json" \
    -d '{"image_path": "aerial.jpg", "confidence": 0.25, "grid_size": 640}'

  # 3. JSON with Base64 payload:
  curl -X POST http://localhost:5000/predict \
    -H "Content-Type: application/json" \
    -d '{"image_base64": "<base64_string>", "variant": "a"}'
  ```

---

## Post-Run Analytics & Grounded Metrics (No Falsification)

YOLF stores all analytical findings directly as **exact numerical variables on the result object post-run**. There are no synthetic charts, fake metrics, or estimated mock numbers.

```python
results = detector.predict("aerial.jpg")

# Grounded numerical properties:
print(results.count)               # Total detections kept (int, e.g. 14)
print(results.class_counts)        # Class frequency dictionary (Dict[str, int])
print(results.mean_confidence)     # Arithmetic mean confidence (float, e.g. 0.7421)
print(results.small_objects)       # Small detections (< 32x32 px COCO standard) (int, e.g. 10)
print(results.small_object_ratio)  # Ratio of small detections to total (float, e.g. 0.7143)
print(results.density_per_mp)      # Detections per megapixel: N / (H * W / 1e6) (float)
print(results.coverage_ratio)      # Sum of bounding box areas / Image area (float)
print(results.latency_ms)          # Pipeline execution time in milliseconds (float)
print(results.fps)                 # Inferred frames-per-second throughput (float)
print(results.analytics)           # Full dictionary of all numerical telemetry variables
```

---

## Error Handling & Failure Responses

YOLF provides a robust exception hierarchy, RFC 7807 Problem Details REST error envelopes, and standardized CLI exit codes to ensure reliable integration in production environments.

### Exception Hierarchy

```
YOLFError (Base exception with code, details, remediation, status_code)
├── InvalidImageError      (HTTP 400: Image missing, unreadable, corrupted, or unsupported)
├── ConfigurationError     (HTTP 400: Invalid hyperparameters, invalid variant)
├── ModelNotFoundError     (HTTP 404: Model checkpoint missing from search paths)
├── ModelLoadError         (HTTP 500: Framework weights corruption or weight mismatch)
├── InferenceError         (HTTP 500: CUDA OOM or detector forward pass failure)
├── HardwareDeviceError    (HTTP 500: Requested device unavailable or misconfigured)
└── ServerRuntimeError     (HTTP 500: Internal server failure)
```

### Python API Error Handling

Every exception includes actionable remediation steps:

```python
from yolf import YOLF
from common.exceptions import YOLFError, InvalidImageError, ModelNotFoundError

try:
    detector = YOLF(model="custom_model.pt", variant="base")
    results = detector.predict("corrupted_image.png")
except ModelNotFoundError as e:
    print(f"Model error [{e.code}]: {e.message}")
    print(f"Searched paths: {e.details.get('search_paths')}")
    print(f"Fix: {e.remediation}")
except InvalidImageError as e:
    print(f"Image error [{e.code}]: {e.message}")
    print(f"Fix: {e.remediation}")
except YOLFError as e:
    print(f"YOLF failure [{e.code}]: {e.message} (HTTP {e.status_code})")
```

### REST API RFC 7807 Error Responses

When an error occurs during an HTTP request, the server returns an RFC 7807 compliant JSON problem details envelope:

```json
{
  "error": {
    "code": "INVALID_IMAGE",
    "message": "Failed to decode base64 image data.",
    "details": {
      "base64_length": 42
    },
    "remediation": "Verify that the base64 string is properly encoded and not truncated."
  },
  "status": 400
}
```

### CLI Exit Codes

| Exit Code | Classification | Cause |
| :---: | :--- | :--- |
| **0** | Success | Command executed without errors. |
| **1** | Runtime / Inference Failure | Image read error, detector inference crash, or CUDA OOM. |
| **2** | Configuration Error | Invalid CLI arguments, unrecognized variant, or out-of-range hyperparameter. |
| **130** | Interrupted | User cancelled execution (SIGINT / Ctrl+C). |

Run with `--debug` to print complete Python tracebacks on error:
```bash
yolf predict missing.jpg --debug
```

---

## Scientific Findings & Disclosures (Strictly No Falsification)

From pre-registered benchmark campaigns across 21 citable datasets (`results/benchmarks.json`):

### Verified Strengths
- **Rankings:** YOLF-v2 ranks **1st on 5 datasets** (VisDrone test-dev, KITTI, FLIR RGB, FLIR thermal, DroneVehicle) and **top 3 on 11 datasets** against 12 competitive baselines.
- **Matched Compute:** On VisDrone dev, YOLF beats Uniform Cropping (UC) at fewer detector passes, and adaptive uncertainty windows outperform uniform grid slicing (EXP-001).
- **Zero Retraining:** Delivers these improvements using frozen, off-the-shelf COCO YOLOv8x weights without any fine-tuning.

### Honest Scientific Trade-offs & Limitations
- **Compute Cost:** Adaptive multi-resolution requires 1.7–14$\times$ the detector passes of single-pass full-image inference.
- **Known Loss Scenarios:** YOLF incurs losses on MOT17 ($-0.086$ with v2; partially recovered by $+0.063$ in v3), SeaDronesSee, MOT20, and DOTA due to heavy occlusions and extreme aspect ratios where sliding window boundaries create ambiguity.
- **Floor Datasets:** On 8 of the 21 benchmark datasets, the zero-shot detector achieves near-zero mAP across all methods.
- **YOLF-S Domain Specificity:** YOLF-S eliminates the full-image base pass to prevent downsampling collapse on tiny objects ($< 16\text{ px}$). However, without a global anchor, large objects bisected by $640\text{ px}$ static tile borders experience boundary collapse (e.g. MOT17 $-0.0808$ mAP drop). YOLF-S is strictly a **small-object specialized variant**, not a general successor to Base YOLF.
- **Audit Findings:** The v2 campaign identified an experimental defect where pass counts were unrecorded on certain runs; this was audited and corrected in the v3 campaign.

---

## Testing & Quality Assurance

Run the comprehensive unit test suite:

```bash
python -m unittest discover -s tests -p "test_*.py"
```

---

## Documentation

Full documentation is available on [GitHub Pages](https://auraflaa.github.io/yolf/):

- [Quickstart Guide](docs/quickstart.md)
- [CLI Reference](docs/cli.md)
- [Python API Reference](docs/api.md)
- [Error Handling & Troubleshooting](docs/errors.md)
- [Architecture & Flow Specification](docs/architecture.md)
- [YOLF-S Small-Object Specification](docs/yolf_s_spec.md)
- [Developer Operations Manual (AGENT.md)](AGENT.md)

---

## Contributing

We welcome contributions! Please review our [Contributing Guidelines](CONTRIBUTING.md) and [Code of Conduct](CODE_OF_CONDUCT.md) before submitting pull requests.

---

## License

YOLF is open-source software licensed under the [Apache 2.0 License](LICENSE).
