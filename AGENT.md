# AGENT.md — Developer & AI Agent Operations Manual

Welcome to **YOLF (You Only Look Focused)**. This document serves as the single source of truth for human engineers and autonomous AI agents working in this repository. It documents the core architecture, algorithmic variants, hyperparameter interfaces, benchmark rules, and testing standards.

---

## 1. Project Overview & Core Vision

**YOLF** is an adaptive, detector-guided inference framework designed for high-resolution visual analysis and small-object detection without modifying or retraining the underlying object detector.

Traditional tiling methods (such as uniform grid slicing or brute-force sliding windows) spend equal computational effort across all image regions, leading to excessive FLOPs, high latency, and high false-positive rates on empty backgrounds. YOLF introduces an evidence-driven paradigm:

1. **Adaptive Inference**: Use detections from an initial full-image base pass or coarse static grid to locate regions with high visual uncertainty or high object density.
2. **Spatial Refinement (Zooming)**: Extract high-resolution crops centered on uncertain regions, feed them back into the detector at full resolution (e.g. $320\text{ px}$ crops scaled to $640\text{ px}$ detector input), and filter out boundary-truncated or oversized detections.
3. **Geometry-Aware Fusion (Centrality NMS)**: Fuse base-pass and zoom-pass detections by weighting confidence by centrality relative to tile centroids, ensuring that well-centered, high-resolution observations supersede ambiguous wide-angle detections while respecting large, well-resolved objects.

---

## 2. Repository Layout

```text
YOLF-You-Look-Only-Focused/
├── AGENT.md                          # This operational manual
├── README.md                         # Public overview and quickstart
├── LICENSE                           # Apache 2.0 license
├── requirements.txt                  # Python dependencies
├── .gitignore                        # Git exclusion rules (Statistics, DatasetPipline, logs, weights)
│
├── configs/                          # Dataset & benchmark configurations
│   ├── cctv_1k_sliced_dataset.yaml   # 1K CCTV person detection config
│   ├── cleaned_multiclass_dataset.yaml
│   └── curated_master_dataset.yaml   # 80-class curated master dataset config
│
├── src/                              # Framework source code
│   ├── common/                       # Shared foundational utilities
│   │   ├── __init__.py               # Package exports (Logger, DEFAULT_DEVICE, load_image, etc.)
│   │   ├── device.py                 # Automated hardware discovery (CUDA -> OpenVINO -> XPU -> CPU)
│   │   ├── image_loader.py           # Format-agnostic image loading (file paths, URLs, Base64, bytes)
│   │   ├── logger.py                 # Structured logging with Windows file-lock protection (delay=True)
│   │   ├── model_guards.py           # Hard fail-fast model loading guards (raise_load_failure)
│   │   ├── runtime.py                # Layered runtime resolution and parameter overrides
│   │   └── weights.py                # Automated weights resolution and caching
│   │
│   ├── yolf/                         # Standard Balanced YOLF Pipeline
│   │   ├── config.yaml               # Default hyperparameters
│   │   ├── config.py                 # Layered config merging (Defaults -> CLI -> Request)
│   │   ├── predictor.py              # Native BGR Ultralytics YOLO handler
│   │   ├── pipeline.py               # 6-stage adaptive pipeline with zoom clustering
│   │   ├── runner.py                 # Flask server (port 8000) with CLI hyperparameter flags
│   │   └── utils.py                  # Geometry, foveal zones, zoom filtering, Centrality NMS
│   │
│   ├── yolf_a/                       # Aggressive / Utility-Driven YOLF Pipeline
│   │   ├── config.yaml               # High-density prioritization config
│   │   ├── config.py                 # Layered configuration manager
│   │   ├── predictor.py              # Native BGR Ultralytics YOLO handler
│   │   ├── pipeline.py               # Utility-prioritized zoom allocation & residual fill
│   │   ├── runner.py                 # Flask server (port 8000) with CLI flags
│   │   └── utils.py                  # Geometric utilities and Centrality NMS
│   │
│   ├── yolf_s/                       # Static-First YOLF Pipeline
│   │   ├── config.yaml               # 640px static grid -> tile-level routing -> 320px zoom
│   │   ├── config.py                 # Layered configuration manager
│   │   ├── predictor.py              # Native BGR Ultralytics YOLO handler
│   │   ├── pipeline.py               # 6-stage static-first pipeline
│   │   ├── runner.py                 # Flask server (port 8033) with full CLI flags
│   │   └── utils.py                  # Effective radius, static grid, zoom filter, Centrality NMS
│   │
│   ├── yolo/                         # Standard Full-Image YOLO Baseline
│   │   ├── config.yaml, config.py    # Baseline defaults
│   │   ├── predictor.py              # Single full-image pass wrapper
│   │   └── runner.py                 # Flask server (port 5001)
│   │
│   ├── yolt/                         # Uniform Sliding Window Baseline (You Only Look Twice)
│   │   ├── predictor.py, pipeline.py # Static tile slicing and global NMS
│   │   └── runner.py                 # Flask server (port 8000)
│   │
│   ├── dahi/                         # Dynamic Density-Aware Hierarchical Inference
│   │   ├── dacs.py, rde.py, cma_nms.py
│   │   ├── predictor.py, pipeline.py
│   │   └── runner.py                 # Flask server (port 8000)
│   │
│   ├── gois/                         # Guided Object-Informed Slicing
│   │   ├── predictor.py, pipeline.py, utils.py
│   │   └── runner.py                 # Flask server (port 8000)
│   │
│   ├── uc/                           # Uniform Cropping Baseline (Fixed grid, no overlap)
│   ├── yolov10/                      # YOLOv10 End-to-End NMS-Free Baseline
│   ├── sahi/                         # Slicing Aided Hyper Inference Baseline
│   ├── mmdet/                        # MMDetection Baseline (Faster R-CNN, RetinaNet, FSAF, GFL)
│   ├── crenet/                       # Clustered Region Extraction Network Baseline (DBSCAN)
│   ├── glsan/                        # Global-Local Saliency Attention Network Baseline (k-means)
│   ├── dmnet/                        # Density Map Guided Network Baseline
│   ├── cz/                           # Cascaded Zoom Baseline (Cluster top detections)
│   └── _shared/                      # Shared predictor and image loading helpers
├── DatasetPipline/                   # Multi-source dataset downloader and standardizer (Git-ignored)
├── Statistics/                       # Benchmark data profiling and metadata catalogs (Git-ignored)
├── scripts/                          # Dataset curation and experiment scripts
│   └── data_prep/                    # Master dataset assembly, class balancing, negative filtering
├── tests/                            # Comprehensive unittest suite (140+ unit tests)
└── weights/                          # Model checkpoints (e.g. yolov8n.pt, yolov8x.pt)
```

---

## 3. The Three YOLF Framework Variants

The YOLF repository implements three distinct operational frameworks designed for different performance, hardware, and scene characteristics. **Crucially, YOLF-S is an architectural variant specialized for small objects, NOT a successor to Base YOLF.**

```mermaid
graph TD
    subgraph Base_YOLF["1. Base YOLF (src/yolf) — Balanced Baseline"]
        B1["1 Full-Image Base Pass (640x640)"] --> B2["Uncertainty Clustering (conf < 0.5, size <= 64)"]
        B2 --> B3["Dynamic Zoom Crops (320px)"]
        B3 --> B4["Scale-Aware Filter (drop edge & > 160px)"]
        B4 --> B5["Centrality NMS (Base Trust Gating: C=1.1 for >= 160px)"]
    end

    subgraph YOLF_A["2. YOLF-A (src/yolf_a) — Aggressive Utility-First"]
        A1["1 Full-Image Base Pass (640x640)"] --> A2["Density x Uncertainty Ranking"]
        A2 --> A3["Aggressive Multi-Layer Zoom & Residual Fill"]
        A3 --> A4["Scale-Aware Filter & Base Trust Gating"]
        A4 --> A5["Centrality NMS (Maximum Recall in Crowds)"]
    end

    subgraph YOLF_S["3. YOLF-S (src/yolf_s) — Small-Object Variant (No Base Pass)"]
        S1["Uniform Static Grid (640x640 Tiles)"] --> S2["Tile-Level Effective Radius Routing (R_eff <= 48px)"]
        S2 --> S3["Dynamic Sub-Region Refinement (320px)"]
        S3 --> S4["Scale-Aware Filter (edge & size rejection)"]
        S4 --> S5["Centrality NMS (Optimized for Small Objects)"]
    end
```

### 3.1. Variant Taxonomy & Trade-off Profile

| Dimension | Base YOLF (`src/yolf/`) | Aggressive `yolf_a` (`src/yolf_a/`) | Small-Object `yolf_s` (`src/yolf_s/`) |
| :--- | :--- | :--- | :--- |
| **Architectural Role** | **Main Reference Baseline** | **High-Density Recall Variant** | **Small-Object Specialized Variant** (NOT a successor) |
| **Initial Pass** | Full-image base pass ($640\times 640$) | Full-image base pass ($640\times 640$) | Uniform static grid ($640\times 640$ tiles, 0% overlap) |
| **Base Pass Anchor** | Yes ($C=1.1$ for large objects $\ge 160\text{ px}$) | Yes ($C=1.1$ for large objects $\ge 160\text{ px}$) | **None** (no full-image base pass) |
| **Zoom Trigger** | Detection uncertainty ($0.05 \le \text{conf} \le 0.50$, $\le 64\text{ px}$) | Utility ranking (density $\times$ uncertainty) | Tile-level Effective Radius ($R_{\text{eff}} \le 48\text{ px}$) |
| **Zoom Crop Dimension**| $320\text{ px}$ dynamic crops ($2\times$ magnification) | $320\text{ px}$ dynamic crops ($2\times$ magnification) | $320\text{ px}$ dynamic crops ($2\times$ magnification) |
| **Max Zoom Budget** | 6 crops (`max_targets: 6`) | 6 crops (`max_targets: 6`) | 6 crops (`max_targets: 6`) |
| **Scale-Aware Filter** | Drops edge-touching and boxes $> 160\text{ px}$ | Drops edge-touching and boxes $> 160\text{ px}$ | Drops edge-touching and boxes $> 160\text{ px}$ |
| **Large-Object Handling**| **Robust**: Base pass guarantees global context | **Robust**: Base pass guarantees global context | **Vulnerable**: Objects bisected by tile borders lack global anchor (e.g. MOT17 $-0.0808$ mAP collapse) |
| **Small-Object Handling**| Strong (zoom refinement on clustered targets) | Strongest in clusters | **Exceptional** (full native resolution tiles + zoom) |
| **Hardware Predictability**| Variable (depends on candidate count) | Variable (depends on candidate count) | **High** (fixed static tile batch size) |
| **Default Service Port**| `8000` | `8001` (or `8000`) | `8033` |

---

### 3.2. Comprehensive Parameter Accounting Matrix

Every parameter across Base YOLF, YOLF-A, and YOLF-S can be configured via three layers with strict precedence:
$$\text{config.yaml defaults} \longrightarrow \text{Server CLI arguments} \longrightarrow \text{Per-request JSON payload}$$

| Parameter Key | CLI Flag | Default | Base YOLF | YOLF-A | YOLF-S | Description & Algorithmic Role |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `model` / `model_name` | `--model` | `yolov8x.pt` | Yes | Yes | Yes | Model weights file path. Strict fail-fast loading guard (`raise_load_failure`) prevents silent fallbacks. |
| `confidence` | `--confidence` | `0.25` (0.01 bench) | Yes | Yes | Yes | Minimum confidence threshold for candidate detection bounding boxes. |
| `threshold` | `--threshold` | `0.45` | Yes | Yes | Yes | Internal detector NMS IoU threshold. |
| `grid_size` | `--grid_size` | `null` (auto) | Yes | Yes | Yes | Static/coverage grid `[cols, rows]`. Defaults to $\lceil W/640 \rceil, \lceil H/640 \rceil$. |
| `grid` | `--grid` | `true` | Yes | Yes | — | Enables Layer 1 dynamic coverage grid generation. |
| `tile_size` | `--tile_size` | `640` | — | — | Yes | Dimension ($W_T, H_T$) of initial uniform static tiles. |
| `overlap` | `--overlap` | `0.0` | — | — | Yes | Overlap ratio $[0.0, 0.5]$ between adjacent static grid tiles. |
| `target_tile_size` | `--target_tile_size` | `320` | Yes | Yes | Yes | Dynamic zoom refinement crop dimension in pixels ($2\times$ magnification into $640\text{ px}$ detector input). |
| `max_targets` | `--max_targets` | `6` | Yes | Yes | Yes | Maximum dynamic zoom refinement crop budget per image/frame. |
| `max_patch` / `patches` | `--max_patch` | `null` | Yes | Yes | — | Total tile budget ceiling ($N_{\text{grid}} + N_{\text{targets}}$). |
| `target_select` | `--target_select` | `'uncertain'` | Yes | Yes | — | Zoom placement strategy: `'uncertain'` (DBSCAN-like centroid clustering) or `'score'` (prior confidence ranking). |
| `dynamic_select` | `--dynamic_select` | `'uncertain'` | — | — | Yes | YOLF-S dynamic window placement policy: `'uncertain'`, `'score'`, or `'density'`. |
| `target_min_count` | `--target_min_count` | `2` | Yes | Yes | — | Minimum candidate uncertain priors required to anchor a dynamic zoom window. |
| `uncertain_max_score` | `--uncertain_max_score` | `0.5` | Yes | Yes | — | Upper confidence bound for a base detection to qualify as an uncertain prior. |
| `uncertain_max_size` | `--uncertain_max_size` | `64` | Yes | Yes | — | Maximum bounding box dimension (px) for a base detection to qualify as an uncertain prior. |
| `routing` | `--routing` | `true` | — | — | Yes | Enables tile-level Effective Radius routing to trigger dynamic zoom passes. |
| `route_conf` | `--route_conf` | `0.05` | — | — | Yes | Minimum confidence threshold for detections evaluated during tile Effective Radius computation. |
| `alpha_c` | `--alpha_c` | `1.0` | Yes | Yes | Yes | Effective Radius density scaling factor: $\alpha = \alpha_c \cdot \log_{10}(10 + N)$. |
| `alpha` | `--alpha` | `null` ('auto') | Yes | Yes | Yes | Manual override for density sensitivity $\alpha$. |
| `radius` | `--radius` | `null` ('auto') | Yes | Yes | Yes | Manual override for foveal/routing radius $R$. |
| `ocl` | `--ocl` | `'image'` / `'tile'` | Yes | Yes | Yes | Operation Calculation Level: `'tile'` evaluates radius per tile; `'image'` evaluates globally. |
| `dynamic` | `--dynamic` | `true` | — | — | Yes | Master toggle for Stage 4 dynamic zoom crop generation in YOLF-S. |
| `zoom_filter` | `--zoom_filter` | `true` | Yes | Yes | Yes | Scale-aware filter: drops truncated edge fragments and oversized detections from zoom crops. |
| `zoom_max_box` | `--zoom_max_box` | `160` | Yes | Yes | Yes | Maximum allowed dimension (px in full-image space) for boxes originating from zoom crops. |
| `edge_px` | `--edge_px` | `2` (or `8`) | Yes | Yes | Yes | Margin (px) to reject detections touching within `edge_px` of zoom crop borders. |
| `zoom_skip_large` | `--zoom_skip_large` | `0` | Yes | Yes | — | If $> 0$, skips placing zoom windows over regions containing large confident detections. |
| `zoom_skip_score` | `--zoom_skip_score` | `0.25` | Yes | Yes | — | Confidence threshold for detections triggering `zoom_skip_large`. |
| `base_trust_px` | `--base_trust_px` | `160` | Yes | Yes | — | Base detections $\ge \text{base\_trust\_px}$ receive supreme centrality ($C=1.1$) so they are never suppressed by zoom fragments. |
| `base_centrality_scale`| `--base_centrality_scale`| `0.5` | Yes | Yes | — | Centrality scaling multiplier for base pass detections smaller than `base_trust_px` ($C = Q \cdot 0.5$). |
| `fusion` | `--fusion` | `'centrality_nms'` | Yes | Yes | — | Global fusion algorithm: `'centrality_nms'` or `'legacy_gnms'`. |
| `fusion_centrality_weight`| `--fusion_centrality_weight`| `0.5` | Yes | Yes | Yes | Weight $w_{\text{cent}}$ in ranking score: $\text{Rank} = \text{score} \cdot ((1 - w) + w \cdot C)$. |
| `global_nms_threshold` | `--global_nms_threshold`| `0.4` | Yes | Yes | Yes | Global IoU suppression threshold for multi-view consensus fusion. |
| `gnms_mode` | `--gnms_mode` | `'co_v4'` | Yes | Yes | Yes | Centrality kernel formulation: `'co_v4'` (Gaussian ellipse), `'pe_v2'`, `'pe_v4'`, `'co_v2'`, or `'original'`. |
| `sigma_scale` | `--sigma_scale` | `0.25` | Yes | Yes | Yes | Gaussian kernel standard deviation scale for `co_v4`: $\sigma = \sigma_{\text{scale}} \cdot \text{dim}$. |
| `tau_scale` | `--tau_scale` | `0.3333` | Yes | Yes | Yes | Sigmoid temperature scale for `pe_v4`: $\tau = \tau_{\text{scale}} \cdot R_{\text{max}}$. |
| `beta` | `--beta` | `0.5` | Yes | Yes | Yes | Scale exponent parameter for `co_v2` / `pe_v2`. |
| `s_min` | `--s_min` | `0.05` | Yes | Yes | Yes | Scale floor parameter for `co_v2` / `pe_v2`. |
| `lambda_pe` | `--lambda_pe` | `1.0` | Yes | Yes | Yes | Penalty scale for `pe_v2`. |
| `class_aware` | `--class_aware` | `true` | — | — | Yes | Whether Centrality NMS suppresses across identical classes only (`true`) or class-agnostic (`false`). |
| `sort_by_centrality` | `--sort_by_centrality` | `false` | Yes | Yes | — | Sort initial discovery queue by centrality rather than raw score. |
| `diagnostics` | `--diagnostics` | `false` | — | — | Yes | Enables detailed stage-by-stage timing and count diagnostics in response dictionary. |
| `grid_edge_drop` | `--grid_edge_drop` | `true` (v3) | Yes | — | — | Drop boxes cut by inner grid tile borders; keeps boxes at outer image boundaries. |
| `fragment_contain` | `--fragment_contain` | `0.8` (v3) | Yes | — | — | Post-fusion containment filter: drops boxes $\ge 80\%$ contained inside a trusted base box ($\ge 160\text{ px}$). |
| `trace_fragments` | `--trace_fragments` | `false` | Yes | — | — | Diagnostics toggle recording detection origin (grid/zoom/base) to stage metrics. |

---

## 3.3. The Three Execution Modalities

YOLF is engineered to support three distinct, non-conflicting execution modalities sharing the exact same underlying algorithmic core, model adapters, and hyperparameter options:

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
Use YOLF directly inside Python scripts, Jupyter notebooks, automated training loops, and robotics pipelines without running servers or binding network ports.

```python
from yolf import YOLF, YOLFA, YOLFS, detect

# 1. Initialize Base YOLF (Standard Balanced 2-Layer)
detector = YOLF(
    model="yolov8x.pt",           # Checkpoint path, name, or HF ID
    variant="base",               # 'base', 'a', or 's'
    confidence=0.25,              # Detection threshold
    iou_threshold=0.4,            # Centrality NMS fusion IoU
    grid_size=640,                # Slice coverage dimension (px)
    zoom_size=320,                # Layer 2 zoom crop size (px)
    enable_zoom=True,             # Zoom toggle switch
    device="cuda",                # Auto-detects CUDA / ROCm / MPS / XPU / CPU
)

# 2. Run inference on NumPy arrays (BGR), PIL Images, filepaths, or URLs
result = detector.predict("aerial_recon.jpg")
# Or call directly as a model object: result = detector(image_array)

# 3. Access detections and export to standard formats
print(result.summary())           # Formatted telemetry summary (pure numeric metrics)
boxes   = result.boxes            # np.ndarray shape (N, 4) in [x1, y1, x2, y2]
scores  = result.scores           # np.ndarray shape (N,)
labels  = result.labels           # List[str] class names
df      = result.to_pandas()      # Pandas DataFrame
coco    = result.to_coco()        # COCO-compliant JSON format
dict_res= result.to_dict()        # List[dict] records

# 4. Post-run numeric analysis variables (Stored directly on object - NO charts)
print(result.count)               # Total detections kept (e.g. 14)
print(result.class_counts)        # Class frequency dict (e.g. {'drone': 10, 'car': 4})
print(result.mean_confidence)     # Mean confidence (e.g. 0.7421)
print(result.small_objects)       # Small objects (< 32px / 1024 px² COCO standard) (e.g. 10)
print(result.small_object_ratio)  # Ratio of small objects (e.g. 0.7143)
print(result.density_per_mp)      # Detections per megapixel (e.g. 14.0)
print(result.latency_ms)          # Total pipeline latency in ms (e.g. 42.1)
print(result.fps)                 # Inferred FPS throughput (e.g. 23.75)
print(result.analytics)           # Complete numeric metrics dictionary (int, float, Dict)

# 5. Detector-level historical telemetry
print(detector.last_run_stats)    # Numerical variables from most recent run
print(detector.get_analytics())   # Aggregated numbers across all processed images (avg FPS, total dets)

# 6. Save or visualize
result.save("detections.jpg")
annotated_bgr = result.plot()

# 7. Direct one-line detection helper
res = detect("image.png", model="yolov8n.pt", variant="s", enable_zoom=True)
```

### Modality 2: Containerized Docker Image as a Server (Volume-Mounted Weights)
Deploy YOLF as a containerized microservice with isolated system dependencies. Model weights are mounted into `/app/weights` so containers start instantly without downloading checkpoints.

#### Run with GPU Acceleration (NVIDIA CUDA / ROCm):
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

# Launch YOLF-S server with custom Effective Radius routing
yolf serve --variant s --port 5002 --model yolov8n.pt \
  --grid-size 800 \
  --r-eff-threshold 0.4 \
  --routing \
  --device cuda

# Or run via Python module
python -m yolf.server --variant s --port 5000 --model yolov8x.pt --confidence 0.2
```

#### REST API Endpoints:
- `GET /health` — Liveness & readiness check probe:
  ```bash
  curl http://localhost:5000/health
  # {"device":"cuda:0","model":"yolov8x.pt","status":"healthy","variant":"base","version":"0.1.0"}
  ```

- `GET /info` — Hardware acceleration, active configuration, and aggregate server analytics:
  ```bash
  curl http://localhost:5000/info
  # Returns active hyperparameters config, GPU info, and {"server_analytics": {"average_fps": 23.5, "total_images": 42, ...}}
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

  Response payload includes full post-run numerical analytics without charts:
  ```json
  {
    "status": "success",
    "variant": "base",
    "image_shape": [1000, 1000],
    "total_detections": 14,
    "bounding_boxes": [...],
    "analytics": {
      "count": 14,
      "class_counts": {"drone": 10, "car": 4},
      "mean_confidence": 0.7421,
      "small_objects": 10,
      "small_object_ratio": 0.7143,
      "density_per_mp": 14.0,
      "latency_ms": 42.1,
      "fps": 23.75,
      "tiles_evaluated": 4,
      "zoom_crops": 2,
      "total_patches": 7,
      "pixel_amplification": 2.87
    },
    "timings": {"total_latency_ms": 42.1, ...},
    "stats": {"num_tiles": 4, "num_zoom_windows": 2, ...}
  }
  ```

---

## 4. The Modern Zooming & Fusion Mechanism

Across all YOLF variants, the zoom refinement mechanism implements strict mathematical and geometric constraints:

### 4.1. Effective Radius
For any bounding box $[x_1, y_1, x_2, y_2]$ with width $w = x_2 - x_1$ and height $h = y_2 - y_1$:
$$R_{\text{eff}} = \sqrt{\frac{w^2 + h^2}{2}}$$
Objects with $R_{\text{eff}} \le R_{\text{route}}$ (e.g. $48\text{ px}$) represent small or partially resolved instances eligible for zoom routing.

### 4.2. Foveal Suppression Zone
When an image or crop is processed, the detector exhibits peak spatial accuracy within the central region. Detections whose centroids lie inside the foveal zone of the base image are considered sufficiently resolved:
$$X_{\text{min}} = \rho \cdot \frac{W}{2}, \quad X_{\text{max}} = W - \rho \cdot \frac{W}{2}$$
$$Y_{\text{min}} = \rho \cdot \frac{H}{2}, \quad Y_{\text{max}} = H - \rho \cdot \frac{H}{2}$$
where $\rho = 0.5$ by default. Zoom crops are prioritized for objects outside the foveal zone or with ambiguous confidence.

### 4.3. Scale-Aware Zoom Filtering
When $320\text{ px}$ zoom crops are inferred at the detector's native input size ($640\text{ px}$), the effective magnification is $2\times$. To prevent false positives and duplicate large objects:
1. **Edge Rejection**: Reject detections within `edge_px` (default: 2 or 8 px) of the crop border to eliminate truncated objects.
2. **Max Dimension Filter**: Reject detections with $\max(w, h) > \text{zoom\_max\_box}$ (default: 160 px), as large objects must be detected in the wider base pass.

### 4.4. Base Pass Trust Gating (Base YOLF & YOLF-A)
Base-pass detections with $\max(w, h) \ge \text{base\_trust\_px}$ (default: 160 px) are assigned a supreme centrality value of $1.1$, ensuring they always dominate overlapping zoom-crop artifacts during fusion. Smaller base-pass detections are scaled by `base_centrality_scale` (default: 0.5) so that genuine zoomed detections take precedence.

### 4.5. Centrality NMS Fusion
Centrality NMS calculates a fused ranking score:
$$S = \text{confidence} \cdot \left( (1 - w_{\text{cent}}) + w_{\text{cent}} \cdot C \right)$$
where $C \in [0, 1]$ represents the normalized geometric centrality relative to the processing tile's center. Modes supported:
- `co_v4` (Gaussian decay — Default): $C = \exp\left(-\frac{d^2}{2 \sigma^2}\right)$ with $\sigma = \sigma_{\text{scale}} \cdot \text{dim}$
- `pe_v2` (Normalized Euclidean decay): $C = 1 - \frac{d}{R_{\text{max}}}$
- `pe_v4` (Sigmoid decay): $C = \frac{1}{1 + \exp\left(\frac{d - R_0}{\tau}\right)}$

---

## 5. Model Loading, BGR Passing & Benchmark Integrity

### 5.1. Native BGR NumPy Passing
Ultralytics YOLO assumes that incoming NumPy image arrays are in **BGR format** (OpenCV default) and internally executes RGB conversion before tensor normalization.
- **Rule**: Never call `cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)` prior to passing NumPy images to Ultralytics. Doing so triggers a double-inversion, passing inverted BGR to the model and degrading relative mAP by ~5%.
- All predictors in `src/` pass native BGR images directly.

### 5.2. Fail-Fast Model Loading Guards
- **Rule**: If a requested model checkpoint fails to load, the system **must raise a `RuntimeError`** via `yolf.common.model_guards.raise_load_failure(requested_model, resolved_path, cause)`.
- **Prohibited**: Under no circumstances should a predictor catch a loading failure and silently substitute `yolov8x.pt` or `yolov8n.pt`. Silent fallbacks invalidate benchmark reproducibility and corrupt cross-framework comparisons.

### 5.3. Hardware Acceleration Fallback Order
Hardware target resolution is automated in `src/yolf/common/device.py`:
1. CUDA/ROCm GPU (`torch.cuda.is_available()`)
2. Apple MPS (`torch.backends.mps.is_available()`)
3. Intel XPU (`torch.xpu.is_available()`)
4. Intel OpenVINO GPU (`openvino.Core().available_devices` contains `"GPU"`; select with `device="openvino"` / `"intel:gpu"`)
5. CPU Fallback

### 5.4. Model Weights Management & Download Pre-Checks
YOLF implements a deterministic, multi-tier resolution hierarchy for detector checkpoints:
1. **In-Memory Objects**: An instantiated model (e.g. `ultralytics.YOLO` or PyTorch `nn.Module`) is utilized immediately with zero filesystem lookups.
2. **Explicit File Paths**: If a string path to an existing local file is passed, it is directly resolved.
3. **Directory Search Order**:
   - Project weights directory: `./weights/<model_name>`
   - User home cache: `~/.cache/yolf/weights/<model_name>`
   - Environment override: `$YOLF_WEIGHTS_DIR/<model_name>`
4. **Pre-Check Rule Before Download**: Network downloads are NEVER triggered if a local file exists. Furthermore, automatic downloading is strictly restricted to recognized Ultralytics checkpoints (`yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`, `yolov8l.pt`, `yolov8x.pt`). Unrecognized model names that do not exist locally raise an immediate `ModelNotFoundError` with search paths and remediation instructions.

### 5.5. Structured Error Handling & RFC 7807 Problem Details
The framework strictly avoids unhandled 500 crashes and generic string errors by providing a machine-readable exception hierarchy (canonical module `yolf.errors`; `src/yolf/common/exceptions.py` re-exports it for compatibility):
- `YOLFError`: Base class providing `.code`, `.message`, `.details`, `.remediation`, and `.status_code`.
- `InvalidImageError` (HTTP 400, `code="INVALID_IMAGE"`): Missing, empty, corrupted, or unsupported images.
- `ConfigurationError` (HTTP 400, `code="CONFIG_ERROR"`): Invalid hyperparameters or unrecognized variants.
- `ModelNotFoundError` (HTTP 404, `code="MODEL_NOT_FOUND"`): Checkpoint file missing across all search paths.
- `ModelLoadError` (HTTP 500, `code="MODEL_LOAD_FAILED"`): Framework corruptions or model initialization errors.
- `InferenceError` (HTTP 500, `code="INFERENCE_FAILED"`): CUDA OOM or detector forward pass crashes.
- `HardwareDeviceError` (HTTP 500, `code="DEVICE_UNAVAILABLE"`): Requested acceleration device unavailable.
- `ServerRuntimeError` (HTTP 500, `code="SERVER_ERROR"`): Internal unhandled server exceptions.

On failure, the REST server converts all errors to RFC 7807 Problem Details JSON format:
```json
{
  "error": {
    "code": "INVALID_IMAGE",
    "message": "Failed to decode base64 image data.",
    "details": {"base64_length": 42},
    "remediation": "Verify the base64 string is correctly encoded."
  },
  "status": 400
}
```

CLI commands handle failures cleanly, printing concise human-actionable error messages with exit codes:
- `0`: Success
- `1`: Runtime / Inference failure
- `2`: Configuration / CLI argument error
- `130`: Cancelled / SIGINT

Passing `--debug` outputs the full Python traceback for development debugging.

### 5.6. Modern Package Management (PEP 517 / PEP 621)
The package is managed via `pyproject.toml` using `setuptools>=61.0`:
- **Source layout**: `src/` directory with package data bundling `*.yaml`, `*.yml`, and `*.json`.
- **Script entry points**: `yolf = "yolf.cli:main"`.
- **Optional dependency bundles**:
  - `pip install "yolf[detect]"`: Detector stack — PyTorch, Torchvision, Ultralytics, OpenCV. CUDA/ROCm/MPS speed comes from the installed PyTorch build; there is no separate GPU extra.
  - `pip install "yolf[server]"`: REST inference server (Flask).
  - `pip install "yolf[docs]"`: MkDocs Material documentation toolchain.
  - `pip install "yolf[dev]"`: pytest, ruff, build, and twine for developers.
  - `pip install "yolf[all]"`: Complete installation bundle.
- **Build verification**: `python -m build --wheel --sdist` produces standalone wheels without packaging test suites or internal docs.

---

## 6. CLI Arguments & REST API Specifications

### 6.1. CLI Flags Reference (Runners)

Each runner (`src/yolf/runner.py`, `src/yolf_a/runner.py`, `src/yolf_s/runner.py`, `src/yolo/runner.py`, etc.) supports command-line configuration:

```bash
python src/yolf_s/runner.py \
  --port 8033 \
  --host 0.0.0.0 \
  --model weights/yolov8x.pt \
  --tile_size 640 \
  --target_tile_size 320 \
  --max_targets 6 \
  --route_conf 0.05 \
  --zoom_filter true \
  --zoom_max_box 160 \
  --edge_px 2 \
  --fusion centrality_nms \
  --fusion_centrality_weight 0.5 \
  --gnms_mode co_v4 \
  --global_nms_threshold 0.4
```

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--port` | int | 8000 / 8033 | Service port to bind |
| `--host` | str | `0.0.0.0` | Host interface |
| `--model` | str | `yolov8x.pt` | Model checkpoint path |
| `--confidence` | float | 0.25 | Minimum detection confidence |
| `--threshold` | float | 0.45 | Match IoU threshold |
| `--global_nms_threshold` | float | 0.40 | Final global NMS IoU threshold |
| `--tile_size` | int | 640 | Static tile size (YOLF-S) |
| `--target_tile_size` | int | 320 | Zoom crop dimension |
| `--max_targets` | int | 6 | Maximum zoom crop budget |
| `--zoom_filter` | bool | `true` | Enable border rejection & size gating |
| `--zoom_max_box` | float | 160.0 | Maximum allowed dimension for zoom-pass detections |
| `--edge_px` | int | 2 | Margin in px to reject border-truncated detections |
| `--base_trust_px` | float | 160.0 | Dimension threshold above which base pass gets $C=1.1$ (Base & A) |
| `--base_centrality_scale` | float | 0.5 | Centrality scale for standard base-pass detections (Base & A) |
| `--fusion` | str | `centrality_nms` | Fusion method (`centrality_nms` or `legacy_gnms`) |
| `--fusion_centrality_weight`| float | 0.5 | Centrality weight in ranking score ($w_{\text{cent}}$) |
| `--gnms_mode` | str | `co_v4` | Centrality formula (`co_v4`, `pe_v2`, `pe_v4`, `original`) |

### 6.2. REST Endpoints

| Endpoint | Method | Supported Frameworks | Description |
| :--- | :--- | :--- | :--- |
| `/predict` | `POST` | All runners | Universal inference endpoint |
| `/predict_yolf` | `POST` | `src/yolf/` | Standard YOLF pipeline |
| `/predict_yolf_a` | `POST` | `src/yolf_a/` | Aggressive YOLF-A pipeline |
| `/predict_yolf_s` | `POST` | `src/yolf_s/` | Static-First YOLF-S pipeline |
| `/predict_yolo` | `POST` | `src/yolo/` | Full-image baseline |
| `/predict_yolt` | `POST` | All runners | Backward-compatible test/bench endpoint |
| `/health` | `GET` | All runners | Health check & hardware diagnostics |
| `/sample` | `GET` | All runners | Lightweight liveness probe |

### 6.3. JSON Request Payload Schema

```json
{
  "image_path": "data/samples/sample_01.jpg",
  "models": {
    "person": {
      "confidence": "0.25",
      "threshold": "0.45"
    }
  },
  "tile_size": 640,
  "target_tile_size": 320,
  "max_targets": 6,
  "zoom_filter": true,
  "zoom_max_box": 160,
  "edge_px": 8,
  "base_trust_px": 160,
  "fusion": "centrality_nms",
  "fusion_centrality_weight": 0.5,
  "gnms_mode": "co_v4",
  "global_nms_threshold": 0.4
}
```

*Note: Per-request payload parameters take highest priority, followed by runner CLI flags, followed by `config.yaml` defaults.*

### 6.4. JSON Response Schema

```json
{
  "status": "success",
  "variant": "yolf_s",
  "predicted": "data/samples/sample_01.jpg",
  "predict_time": 0.082,
  "min_confidence": { "person": 0.25 },
  "bounding_boxes": [
    {
      "x1": 124.5,
      "y1": 340.2,
      "x2": 158.0,
      "y2": 412.8,
      "conf": 0.88,
      "cls": 0,
      "label": "person",
      "box_points": [124.5, 340.2, 158.0, 412.8],
      "normalized_box": [0.065, 0.315, 0.082, 0.382]
    }
  ],
  "stage_metrics": {
    "person": {
      "tiling_ms": 1.2,
      "inference_ms": 78.4,
      "fusion_ms": 2.4
    }
  }
}
```

---

## 7. Development & Quality Assurance

### 7.1. Running the Test Suite
Before committing or creating pull requests, execute the full test suite using the project virtual environment:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

All 140+ unit tests across geometry, centrality modes, DAHI, GOIS, external baselines, YOLF-S, and YOLO servers must pass without errors or regressions.

### 7.2. Code Style & Preserving Confidentiality
- **Confidential Directory**: The `dump/` directory is strictly local and confidential. Never read, modify, or commit files from `dump/`.
- **Comment Integrity**: Preserve all existing comments and mathematical docstrings.
- **Paths**: On Windows PowerShell, format file links using forward slashes (`file:///path/to/file`). Avoid non-native tools such as `head` in PowerShell scripts.

---

## 8. Summary Checklist for AI Agents

- [x] Hyperparameters configurable via CLI flags, `config.yaml`, and per-request JSON payloads.
- [x] Zoom mechanism (uncertainty routing, $320\text{ px}$ crops, scale filter, base trust) integrated across `yolf`, `yolf_a`, and `yolf_s`.
- [x] Native BGR arrays passed to Ultralytics YOLO without double-inversion across all framework predictors.
- [x] Fail-fast model loading (`raise_load_failure`) prevents silent fallbacks to `yolov8x.pt`.
- [x] Windows multi-process file locking handled safely with `delay=True` in loggers.
- [x] `.gitignore` isolates heavy directories (`Statistics/`, `DatasetPipline/`, `.trace/`, weights, local caches).
- [x] 100% unit tests passing (`unittest discover`).

---

## 9. Review Report Findings: Verification & Resolutions

The following table documents the empirical verification and resolution of all findings comparing the codebase against the `claude_organised` experimental reference:

| # | Severity | Reported Issue | Status | Verification & Resolution Analysis |
| :-: | :--- | :--- | :---: | :--- |
| **1** | **Critical** | Dangling `config` reference $\to$ `NameError` in `yolf/pipeline.py` and `yolf_a/pipeline.py` | **RIGHT $\to$ FIXED** | **Verified Right.** After migrating to `Config.merge_params()`, lines 147, 157, 165 referenced undefined variable `config` instead of `merged_cfg`. Fixed by replacing with `merged_cfg.get(...)` and ensuring `json_data` populates from `merged_cfg` when keys are missing or `null`. |
| **2** | **Critical** | `raise_load_failure` called with wrong arity (2 args instead of 3) | **RIGHT $\to$ FIXED** | **Verified Right.** `raise_load_failure(requested_model, resolved_path, cause)` requires 3 positional arguments. `yolf`, `yolf_a`, and `yolf_s` predictors passed 2 arguments, masking model loading failures behind a `TypeError`. Fixed by passing `(model_name_or_path, self.model_path, e)`. |
| **3** | **High** | Top-level `import cv2` breaks headless/numpy-only environments | **RIGHT $\to$ FIXED** | **Verified Right.** Top-level OpenCV imports prevented importing utility modules on machines without `cv2`. Fixed by moving `import cv2` lazily inside `plot_boxes()` in `src/yolf/utils.py`, `src/yolf_a/utils.py`, and `src/yolt/utils.py`, and removing unused `import cv2` in `src/gois/utils.py`. |
| **4** | **High** | `eval(os.getenv('DEBUG', 'False'))` code injection / robustness hazard | **RIGHT $\to$ FIXED** | **Verified Right.** Replaced unsafe `eval()` in `src/yolf/utils.py` with the robust boolean helper `_debug_enabled()`. |
| **5** | **High** | NMS conflict threshold divergence (`thresh - 2e-2`) | **RIGHT $\to$ FIXED** | **Verified Right.** An arbitrary subtraction of `0.02` widened suppression non-deterministically. Fixed by aligning to `conflict_inds = np.where(ovr > thresh)[0]` across `src/yolf/utils.py` and `src/yolf_a/utils.py`. |
| **6** | **Medium** | Server-config layer ignored in `run_pipeline()` | **RIGHT $\to$ FIXED** | **Verified Right.** CLI server flags were not forwarded to `merge_params()` in `yolf` and `yolf_a`. Fixed by accepting `server_config` in `run_pipeline()`, passing it from runners, and populating missing or `null` request parameters. |
| **7** | **Medium** | `gnms_mode` default changed from `pe_v2` to `co_v4` | **RIGHT** | **Verified Right (Intentional).** Empirical testing proved that `co_v4` (Gaussian decay centered on the tile centroid) generates superior bounding box consensus compared to linear Euclidean decay. Default aligned to `co_v4` across all config YAML files. |
| **8** | **Medium** | Redundant duplicate `import openvino as ov` in `device.py` | **RIGHT $\to$ FIXED** | **Verified Right.** Removed duplicate local import inside `get_default_device()`. |
| **9** | **Medium** | `src/yolf/common/weights.py` path resolution and YOLO compatibility | **RIGHT $\to$ FIXED** | **Verified Right.** Unified weights resolution to repo-root `PROJECT_ROOT / "weights"` ensuring deterministic checkpoint discovery while retaining necessary YOLOv7 hub compatibility. |
| **10**| **Medium** | `src/yolf_s` default model and fail-fast arity | **RIGHT $\to$ FIXED** | **Verified Right.** Corrected `raise_load_failure` arity in `src/yolf_s/predictor.py` and validated strict fail-fast semantics without fallback to unverified checkpoints. |
| **11**| **Medium** | External-baselines migration half-staged at git level | **RIGHT $\to$ FIXED** | **Verified Right.** Staged the new `src/` modular baseline directories (`src/crenet`, `src/cz`, `src/dmnet`, `src/glsan`, `src/mmdet`, `src/sahi`, `src/uc`, `src/yolov10`, `src/_shared/`, `src/yolf_s/`) so git tracks renames and working tree is clean. |

### 9.1. Experimental Campaign Flaws Identified in `claude_organised`
An audit of the experimental runs on branch `claude_organised` also revealed critical benchmark integrity defects that must not be replicated:
1. **F-01 (Inference Counts Script Missing)**: On the v2 campaign, `inference_counts.py` was never run, resulting in `0.0/0.0` detector passes recorded in `benchmarks.json` and generating the false report claim: *"On 0 / 12 scored datasets YOLF uses more detector passes than the best other method"*.
2. **F-02 (GPU Contention & OOMs)**: Parallel execution caused 200 CUDA Out-Of-Memory errors on large-image datasets (BigBird, DOTA, DOTA2), invalidating the reported $+0.1046$ mAP win.
3. **F-03 / F-04 (YOLF-S Large-Object Collapse)**: The static-first hypothesis in YOLF-S eliminates the full-image base pass. Because large objects bisected by $640\text{ px}$ static tile borders lack a global anchor, YOLF-S experienced severe degradation on pedestrian tracking datasets (e.g. MOT17 mAP fell by $-0.0808$). This confirms YOLF-S must be treated strictly as a **small-object specialized variant**, not a general successor to Base YOLF.
