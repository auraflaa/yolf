---
title: "Python API reference"
description: "YOLF, YOLFA, YOLFS, DetectionResult, model adapters, configuration helpers, and the complete Python API surface."
---

# Python API Reference

## Framework Classes: `YOLF`, `YOLFA`, `YOLFS`

The primary interface for YOLF when used as a Python package (Modality 1).

```python
from yolf import YOLF, YOLFA, YOLFS, detect

detector = YOLF(
    model="yolo26s.pt",           # Ultralytics checkpoint, PyTorch weights, or Hugging Face ID
    variant="base",               # 'base', 'a' (aggressive), or 's' (small-object)
    confidence=0.25,              # Minimum candidate detection threshold
    iou_threshold=0.4,            # Detector NMS IoU (per-patch candidates)
    base_pass_iou=0.25,           # NMS IoU for the global discovery/base pass
    base_pass_conf=0.05,          # Discovery confidence; low-score priors seed zoom only
    global_nms_threshold=0.4,     # Fusion IoU (alias: fusion_iou_threshold)
    grid_size=640,                # Coverage grid slice dimension in pixels
    target_tile_size=320,         # Dynamic Layer 2 zoom crop size in pixels (alias: zoom_size)
    enable_zoom=True,             # Master toggle for Layer 2 zoom refinement
    max_det=500,                  # Detector cap per crop; benchmark evaluation protocol
    overlap=0.2,                  # Overlap between adjacent grid slices (alias: overlap_ratio)
    alpha_c=1.0,                  # Density scaling factor for centrality scoring
    centrality_mode="centrality",  # GNMS kernel: centrality, projection, corridor, gaussian, inner_edge_cdf, or super_gaussian
    base_trust_px=160,            # Side length (px) above which base detections are trusted (C=1.1)
    fragment_contain=0.8,         # Drops boxes >= 80% contained in trusted base boxes
    frs=True,                     # Foveated Redundancy Suppression
    frs_dynamic=True,             # Dynamic object-scale rho sizing for FRS
    routing=True,                 # Effective Radius routing (YOLF-S only)
    device=None,                  # 'cuda', 'mps', 'xpu', 'cpu', or None (auto-detect)
)
```

`model` is a required argument. It can be a checkpoint path, a supported model
identifier, or a detector instance. YOLF does not choose a checkpoint.

`iou_threshold` is detector NMS. It is not the fusion threshold and not the
evaluation IoU. Use `global_nms_threshold` (or its alias
`fusion_iou_threshold`) for centrality fusion, `base_pass_iou` for the global
discovery pass, and `base_pass_conf` for the low-confidence discovery seed.
`threshold` is accepted as a legacy alias for `iou_threshold` at the API
boundary. `max_history` caps the per-run telemetry list (default `1000`);
`retain_source_image=False` avoids keeping the decoded image on the result.

### Detector Methods

- **`predict(source, **overrides) -> DetectionResult`**:
  Execute inference on an input source (`str` path, `Path`, OpenCV BGR `np.ndarray`, or PIL `Image`). Accepts per-call parameter overrides (`confidence`, `enable_zoom`, `grid_size`, etc.).
- **`__call__(source, **overrides) -> DetectionResult`**:
  Callable alias for `predict`.
- **`get_config() -> Dict[str, Any]`**:
  Returns the active hyperparameter configuration dictionary.
- **`metadata -> Dict[str, Any]`**:
  Returns a JSON-friendly snapshot containing `model`, `model_path`, `variant`, `device`, `backend`, `provider`, `preset`, `class_names`, and `config`.
- **`class_names -> List[str]`**:
  Returns the detector's resolved class-name list.
- **`get_analytics() -> Dict[str, Any]`**:
  Computes aggregated post-run numeric telemetry across all processed images:
  - `total_images`: Total frames processed.
  - `total_detections`: Cumulative count of detected objects.
  - `total_small_objects`: Cumulative count of small objects (< 32px / 1024 px^2).
  - `overall_small_object_ratio`: Cumulative small-object fraction.
  - `average_latency_ms`: Mean pipeline latency across runs.
  - `average_fps`: Mean inferred throughput.
  - `average_detections_per_image`: Mean object density.
- **`reset_analytics()`**:
  Clears history, aggregate counters, and the last result.

### Detector Attributes (Post-Run State)

- **`detector.last_result`**: The `DetectionResult` instance returned by the most recent inference pass.
- **`detector.last_run_stats`**: Pure numeric telemetry dictionary (`result.analytics`) from the most recent run.
- **`detector.history`**: List of the most recent per-run telemetry dictionaries. It retains up to `max_history` entries (default `1000`); pass `max_history=None` for unbounded history or `0` to disable it. `get_analytics()` uses separate cumulative counters, so it still covers every processed image when history is capped or disabled.

---

## Variant Subclasses

### `YOLFA(YOLF)`
Aggressive refinement-first variant. Groups uncertain small priors and dense object regions before allocating residual coverage.

### `YOLFS(YOLF)`
Small-object domain variant. Skips the downscaled base pass, which can lose very
small objects, and routes tiles via Tile Effective Radius.

> **Important**: YOLF-S is a small-object domain variant, NOT a successor to Base YOLF.

---

## Class: `DetectionResult`

Encapsulates all detection coordinates, classifications, latencies, patch allocations, and **post-run numeric analysis variables**. No charts or graphical plotting libraries are invoked during analysis; all telemetry is stored directly on the object.

```python
result = detector.predict("aerial.jpg")
```

### Supported Image Inputs & NumPy Dtypes
`load_image()` accepts file paths (`str` or `pathlib.Path`), URLs (when enabled), base64 strings/data URIs, PIL `Image` objects, and 2D (grayscale) or 3D (BGR/RGBA) NumPy arrays:
- **Supported NumPy dtypes:** `uint8`, `uint16`, and `float32`. Unsupported dtypes (such as `bool`, `object`, `complex64`, `int64`, or `float64`) raise `InvalidImageError` (`IMAGE_UNSUPPORTED_DTYPE`), and floating-point arrays containing `NaN` or `Inf` raise `InvalidImageError` (`IMAGE_ARRAY_NON_FINITE`).
- **Parameter coercion:** Numeric parameters (`_FLOAT_KEYS` and integer parameters such as `grid_size`, `target_tile_size`, `tile_size`, `max_patch`, `max_targets`, `max_det`, etc.) reject booleans and non-finite `NaN`/`Inf` values with `ConfigurationError` (`INVALID_NUMERIC_PARAMETER` / `INVALID_INTEGER_PARAMETER`; `tile_size="cell"` and `max_patch="grid"` remain valid). Boolean parameters reject unrecognized strings and `NaN`/`Inf` consistently across the Python API, CLI, and REST server (`INVALID_BOOLEAN`).
- **Detector output normalization:** `normalize_detection_output()` validates box shapes `(N, 4)`, array/tuple length consistency, finite coordinates/scores, and finite integer class IDs, raising `InferenceError` (`INVALID_DETECTION_SCHEMA`) on malformed outputs.

### Primary Output Attributes
- **`result.boxes`**: `np.ndarray` of shape `(N, 4)` in `[x1, y1, x2, y2]` coordinates (`np.float32`).
- **`result.scores`**: `np.ndarray` of shape `(N,)` with confidence scores in `[0.0, 1.0]` (`np.float32`).
- **`result.labels`**: List of `N` string class labels (`List[str]`).
- **`result.class_ids`**: `np.ndarray` of shape `(N,)` with integer class IDs (`np.int32`).
- **`result.orig_shape`**: Tuple of `(height, width)` of input image.

### Post-Run Numeric Analysis Variables
All statistics are computed post-run and exposed as direct object attributes:

| Variable | Type | Description |
|---|---|---|
| `result.count` / `num_detections` | `int` | Total number of detections kept after fusion. |
| `result.class_counts` | `Dict[str, int]` | Frequency distribution of detected classes (e.g. `{"car": 12}`). |
| `result.mean_confidence` | `float` | Mean confidence score across detections. |
| `result.std_confidence` | `float` | Standard deviation of confidence scores. |
| `result.min_confidence` / `max_confidence` | `float` | Minimum and maximum confidence scores. |
| `result.box_areas` | `np.ndarray` | Array of bounding box areas in px^2 (`(x2 - x1) * (y2 - y1)`). |
| `result.mean_box_area` | `float` | Mean bounding box area (px^2). |
| `result.median_box_area` | `float` | Median bounding box area (px^2). |
| `result.min_box_area` / `max_box_area` | `float` | Area range (px^2). |
| `result.small_objects` | `int` | Count of detections with area < 1024 px^2 (COCO small < 32px). |
| `result.medium_objects` | `int` | Count of detections with 1024 <= area <= 9216 px^2 (COCO medium). |
| `result.large_objects` | `int` | Count of detections with area > 9216 px^2 (COCO large > 96px). |
| `result.small_object_ratio` | `float` | Fraction of detections that are small objects (`small_objects / count`). |
| `result.density_per_mp` | `float` | Detections per 1,000,000 image pixels. |
| `result.coverage_ratio` | `float` | Sum of kept detection bounding-box areas divided by total image pixels (`sum(box_areas) / (W * H)`); overlapping boxes are not pixel-deduplicated and values may exceed `1.0`. |
| `result.latency_ms` | `float` | Total end-to-end pipeline latency in milliseconds. |
| `result.fps` | `float` | Inferred frame rate throughput (1000 / latency). |
| `result.tiles_evaluated` | `int` | Number of native-resolution coverage grid slices processed. |
| `result.zoom_crops` | `int` | Number of Layer 2 adaptive zoom crops processed. |
| `result.total_patches` | `int` | Cumulative image patches submitted to detector. |
| `result.pixels_processed` | `int` | Total cumulative pixels processed across all patches. |
| `result.pixel_amplification` | `float` | Ratio of evaluated pixels to original image pixels. |
| `result.analytics` | `Dict[str, Any]` | Dictionary exporting all above numeric variables in a single object. |
| `result.metadata` | `Dict[str, Any]` | Run metadata: model, variant, device, backend, provider, image ID, schema version, class names, config, diagnostics. |
| `result.variant`, `model`, `device`, `backend`, `provider`, `image_id`, `schema_version`, `class_names`, `config`, `diagnostics` | various | Convenience accessors for the same run metadata. |

### Export & Visualization Methods
- **`result.to_dict() -> List[Dict[str, Any]]`**:
  Returns list of detections with keys `box` (`[x1, y1, x2, y2]`), `bbox`
  (`[x, y, width, height]`, COCO-compatible), `score`, `label`, `class_id`,
  and `area`.
- **`result.to_evaluation(image_id=None) -> Dict[str, Any]`**:
  Returns the `{image_id: {"bounding_boxes": [...]}}` structure expected by
  `yolf.evaluation`.
- **`result.to_pandas() -> pd.DataFrame`**:
  Returns pandas DataFrame with columns `xmin`, `ymin`, `xmax`, `ymax`, `score`, `label`, `class_id`, `area`. Requires pandas (`pip install pandas`).
- **`result.to_coco() -> List[Dict[str, Any]]`**:
  Returns COCO format predictions with `bbox` in `[x, y, w, h]`, `score`, `category_id`, `category_name`, and `area`.
- **`result.summary() -> str`**:
  Returns a clean, formatted text summary of detection counts, scale distribution, latency, and patch efficiency.
- **`result.plot(image=None) -> np.ndarray`**:
  Draws bounding boxes and labels onto image array (BGR).
- **`result.save(output_path, image=None)`**:
  Saves annotated image to disk.

---

## Supported Model Backends & Universal Adapters

YOLF adapts frozen off-the-shelf detectors without retraining. Built-in
adapters normalize varied framework outputs into a standard detection format.
The global YOLF stages are model-agnostic, but **local tile decode/NMS is
detector-specific**; if your head or suppression method differs, see the
[Custom models guide](guide/custom-models.md) for the adapter boundary and
validation checklist.

### 1. Ultralytics Models (`UltralyticsModelAdapter`)
- YOLOv5, YOLOv8, YOLOv9, YOLOv10, YOLO11, YOLO26 (`yolo26s.pt`, `yolo11x.pt`, etc.)
- YOLO-World open-vocabulary detectors (`yolov8x-worldv2.pt`)
- RT-DETR vision transformers (`rtdetr-l.pt`, `rtdetr-x.pt`)
- Supports `.pt`, `.onnx`, `.engine` (TensorRT), and OpenVINO directory formats.

```python
# Load standard Ultralytics YOLO checkpoint
detector = YOLF(model="yolo26s.pt", variant="base")
```

### 2. ONNX Runtime Edge Backend (`ONNXRuntimeAdapter`)

- Portable `.onnx`/`.ort` execution through ONNX Runtime execution providers.
- Providers: `cpu`, `cuda`, `tensorrt`, `openvino`, `dml`, `coreml`, `qnn`, `rocm`.
- `backend="auto"` selects ONNX Runtime for `.onnx` when installed.
- Handles letterboxing, YOLO decoding, class-aware NMS, and coordinate mapping.

```python
detector = YOLF(
    model="yolo26s.onnx",
    backend="onnxruntime",
    provider="cuda",
    variant="s",
)
```

### 3. TensorRT Edge Backend (`TensorRTModelAdapter`)

- Serialized `.engine`/`.plan` files on NVIDIA Jetson and CUDA GPUs.
- Requires a matching TensorRT runtime (JetPack on Jetson, or a compatible TensorRT install on x86).

```python
detector = YOLF(
    model="yolo26s.engine",
    backend="tensorrt",
    device="cuda",
    variant="s",
)
```

### 4. Rockchip RKNN Backend (`RKNNLiteAdapter`)

- `.rknn` models for the RK3588/RK3588S NPU through `rknn-toolkit-lite2`.
- Expects the standard single-output Ultralytics YOLO export.

```python
detector = YOLF(model="yolov8s-rk3588.rknn", backend="rknn", variant="s")
```

### 4b. LiteRT / TFLite & NCNN Edge Microprocessor Backends (`TFLiteAdapter`, `NCNNAdapter`)

- **LiteRT / TFLite (`backend="tflite"` / `"edgetpu"`):** `.tflite` models (FP32, INT8, UINT8) via `ai-edge-litert` or `tflite-runtime`, with optional Coral Edge TPU delegate (`device="edgetpu"`).
- **NCNN (`backend="ncnn"`):** `.param` + `.bin` (or `*_ncnn_model/`) via `ncnn` for ARM NEON / Raspberry Pi CPU or Vulkan.

```python
detector = YOLF(model="yolo26n_int8.tflite", backend="edgetpu", variant="s")
detector = YOLF(model="yolo26n_ncnn_model", backend="ncnn", variant="s")
```

### 5. Torchvision Object Detection Models (`TorchvisionDetectionAdapter`)
- Supported models include: Faster R-CNN, RetinaNet, SSD300, SSDLite, and FCOS.
- Auto-download and load via identifier string: e.g. `"torchvision:fasterrcnn_resnet50_fpn"`, `"torchvision:retinanet_resnet50_fpn"`, `"torchvision:fcos_resnet50_fpn"`.
- Or pass an already instantiated `torch.nn.Module` detector directly.
- Standard COCO 91-category class map is mapped automatically.

```python
# Load Torchvision Faster R-CNN with ResNet-50 FPN backbone
detector = YOLF(model="torchvision:fasterrcnn_resnet50_fpn", variant="s")

# Or pass custom initialized Torchvision detection module directly
import torchvision.models.detection as tv_models
tv_model = tv_models.retinanet_resnet50_fpn(weights="DEFAULT")
detector = YOLF(model=tv_model, variant="base", device="cuda")
```

### 6. Hugging Face Transformers (`HuggingFaceModelAdapter`)
- DETR (`facebook/detr-resnet-50`, `facebook/detr-resnet-101`)
- Deformable DETR (`SenseTime/deformable-detr`)
- YOLOS (`hustvl/yolos-small`, `hustvl/yolos-tiny`)

```python
detector = YOLF(model="facebook/detr-resnet-50", variant="base")
```

### 7. Custom PyTorch Modules & Callables
- **`TorchvisionDetectionAdapter`**: The high-level factory routes an `nn.Module` here. It validates the task and supports torchvision-style detection modules that accept a list of image tensors.
- **`GenericPyTorchDetectionAdapter`**: Available for direct use with a custom module that accepts one stacked `(B, C, H, W)` batch tensor and returns boxes, scores, and class labels.
- **`CallableDetectionAdapter`**: Wraps any Python function or callable conforming to `fn(images, conf=...) -> List[List[Dict[str, Any]]]`.

Custom callables receive an image batch and return normalized detections.
See [Custom models](guide/custom-models.md) for the adapter boundary and
validation steps.

---

## Hardware Acceleration & Device Matrix

!!! note "Runtime support"
    CPU, OpenVINO CPU/GPU, Intel XPU, and NVIDIA CUDA are supported. ROCm,
    Apple MPS, and Windows DirectML are in preview. See
    [Runtime support](guide/backend-validation.md).

YOLF has routing for the following device targets:

| Device Target | Identifier | Status |
|---|---|---|
| **CPU Fallback** | `device="cpu"` | **Supported** |
| **OpenVINO CPU** | `device="intel:cpu"` or `"openvino:cpu"` | **Supported** |
| **OpenVINO GPU** | `device="intel:gpu"` or `"openvino:gpu"` | **Supported** |
| **NVIDIA GPU** | `device="cuda"` or `"cuda:0"` | **Supported** |
| **Intel GPU (XPU)** | `device="xpu"` or `"xpu:0"` | **Supported** |
| **AMD GPU** | `device="rocm"`, `"hip"`, `"amd"`, or `"cuda"` | Preview |
| **Apple Silicon** | `device="mps"` | Preview |
| **Windows DirectML** | `device="qualcomm"`, `"dml"`, `"directml"`, `"adreno"`, or `"privateuseone:0"` | Preview |

The OpenVINO path is Ultralytics-only. `"openvino"` selects the OpenVINO GPU
when the GPU plugin is present and otherwise OpenVINO CPU; explicit
`"intel:gpu"` requests raise `HardwareDeviceError` when no GPU plugin is
available. It requires the OpenVINO extra alongside the detector stack
(`pip install "yolf[detect,openvino]"`). `.pt` checkpoints are
exported to OpenVINO IR on first use and reloaded; export/reload failures raise
instead of silently falling back to CPU.

Runtime selection is independent of the device table:

| Runtime | `backend` | Model | `provider` | Status |
|---|---|---|---|---|
| PyTorch / Ultralytics | `auto`, `ultralytics` | `.pt`, Ultralytics-managed exports | - | **Supported** |
| ONNX Runtime | `onnxruntime` | `.onnx`, `.ort` | `cpu`, `cuda`, `tensorrt`, `openvino`, `dml`, `coreml`, `qnn`, `rocm` | **Supported** for CPU/CUDA/TensorRT; other providers preview |
| TensorRT | `tensorrt` | `.engine`, `.plan` | - | **Supported** |
| Intel OpenVINO | `openvino` | OpenVINO IR directory | - | **Supported** for CPU/GPU |
| Rockchip RKNN | `rknn` | `.rknn` | - | Preview |
| LiteRT / TFLite | `tflite`, `edgetpu` | `.tflite` | - | Preview |
| NCNN | `ncnn` | `.param` + `.bin` | - | Preview |

```python
# Supported GPU paths; verify with scripts/backend_smoke.py first.
YOLF(model="yolo26s.engine", backend="tensorrt", device="cuda")
YOLF(model="yolo26s.onnx", backend="onnxruntime", provider="cuda")
YOLF(model="yolov8s_openvino_model", backend="openvino", device="intel:gpu")
YOLF(model="yolov8s-rk3588.rknn", backend="rknn")
```

See [Edge deployment](guide/edge-deployment.md) for export commands and
Jetson/RK3588 guidance, and [Runtime support](guide/backend-validation.md)
for the supported-versus-preview status.

Device selection is automatic by default (`device=None`), discovering available
hardware in priority order: CUDA/ROCm → MPS → XPU → OpenVINO `intel:gpu` →
DirectML → CPU. Auto-detection is best-effort routing. Pin the device
explicitly when you need a specific runtime; it can still select a preview
target. Auto-detection never selects
OpenVINO CPU because it is an optional dependency; request `device="openvino"`
or `"intel:cpu"` explicitly to use it. Explicit `intel:gpu`, `rocm`, `dml`, and
`qualcomm` requests fail fast instead of silently running on CPU. Torchvision,
Hugging Face, and custom PyTorch adapters reject `intel:*`; OpenVINO is
Ultralytics-only.

---

## Universal Output Normalization

Different detection libraries produce varied output formats: Ultralytics outputs `Results` objects with `.boxes`, Torchvision produces lists of dictionaries `[{"boxes": Tensor, "scores": Tensor, "labels": Tensor}]`, Hugging Face produces dictionary prediction outputs, and custom models may emit raw 2D NumPy/PyTorch tensors of shape `(N, 6)`.

YOLF's `normalize_detection_output()` unifies all detection outputs into a standard normalized format:

```python
List[List[Dict[str, Any]]]
```

Where each detection entry is structured as:
```python
{
    "box": [x1, y1, x2, y2],  # Bounding box in float pixels [xmin, ymin, xmax, ymax]
    "score": 0.8800,           # Confidence score rounded to 4 decimal places
    "label": "airplane",       # String category label
    "class_id": 4              # Integer category class ID
}
```

---

## Non-Detection Task Validation Guard

YOLF is designed specifically for object detection. It enforces an upfront task validation guard across all model adapters:

- **Enforced Task**: Only object detection models (`task='detect'`) are accepted.
- **Unsupported Tasks**: Image classification (e.g. ResNet, ViT), image segmentation (`segment`), pose estimation (`pose`), and oriented bounding box models (`obb`) are rejected.
- **Behavior**: When an unsupported model task is detected, YOLF emits a clear, prominent warning in system logs, halts immediately, and raises `ConfigurationError(code="INVALID_MODEL_TASK")` with remediation advice.

```bash
[WARNING] [yolf.common.models] Model 'resnet50' appears to be an image classifier, not an object detector.
ConfigurationError: Model 'resnet50' has task 'classify', not 'detect'. YOLF only supports object detection models.
Remediation: Please provide an object detection model (e.g. 'yolo26s.pt') instead of a classify model.
```

---

## HTTP REST Server API & Precedence Hierarchy

YOLF provides a small HTTP REST server (Modalities 2 & 3) powered by Flask and
Gunicorn. Install it with `pip install "yolf[detect,server]"`; the detector
extra is required for inference.

### Server Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/predict` | Primary inference endpoint using active server variant. |
| `POST` | `/predict_yolf` | Alias forcing Base YOLF preset (`variant="base"`). |
| `POST` | `/predict_yolf_s` | Alias forcing Small-Object preset (`variant="s"`). |
| `POST` | `/predict_yolf_a` | Alias forcing Aggressive Refinement preset (`variant="a"`). |
| `GET` | `/health` | Public health and readiness check returning `{"status": "healthy"}`. |
| `GET` | `/info` | Detailed telemetry, hardware diagnostics, and active server defaults. |
| `GET` | `/metrics` | Prometheus text-format request and inference metrics. |
| `GET` | `/` | Version, variant, defaults, security posture, and endpoint map. |

When authentication is enabled, only `/health` is public. Rate limiting applies
per client. Authenticate with `Authorization: Bearer <key>` or
`X-API-Key: <key>`.

### Flexible Request Body Acceptance

The server accepts images in multiple formats:

1. **Multipart Form Upload**: Form file field named `file` or `image`.
2. **Raw Binary Image Bytes**: Raw JPEG, PNG, or BMP bytes in the request body
   (`Content-Type: image/jpeg` or `application/octet-stream`).
3. **JSON with `image_base64`**: RFC 4648 Base64-encoded image string. This is
   always available.
4. **JSON with `image_path`**: Local server path. **Disabled by default**;
   enable with `--allow-local-paths` and constrain it with `--input-dir`.
5. **JSON with `image_url`**: HTTP/HTTPS URL. **Disabled by default**; enable
   with `--allow-remote-images`. Private, loopback, link-local, and internal
   hosts are blocked, and `--allowed-hosts` can narrow the allowlist further.

### Built-in server security controls

| Setting | Default | Purpose |
|---|---|---|
| `YOLF_SERVER_API_KEY` / `--api-key` | unset | Require a bearer token on all non-health endpoints. |
| `YOLF_SERVER_RATE_LIMIT` / `--rate-limit` | `120` req/min | Per-client sliding-window limit; `0` disables it. |
| `YOLF_MAX_UPLOAD_BYTES` / `--max-upload-bytes` | 32 MiB | Maximum request-body size. |
| `YOLF_MAX_IMAGE_PIXELS` / `--max-image-pixels` | 100 MP | Maximum decoded image pixels, guarding decompression bombs. |
| `YOLF_ALLOW_LOCAL_PATHS` / `--allow-local-paths` | `false` | Permit `image_path` inputs. |
| `YOLF_SERVER_INPUT_DIR` / `--input-dir` | unset | Root that local paths must stay beneath. |
| `YOLF_ALLOW_REMOTE_IMAGES` / `--allow-remote-images` | `false` | Permit screened `image_url` inputs. |
| `YOLF_ALLOWED_HOSTS` / `--allowed-hosts` | unset | Comma-separated remote-host allowlist. |

### Hyperparameter Overriding & Precedence Hierarchy

When the server is launched, command-line arguments and environment variables establish the **baseline server defaults**:

```bash
yolf serve --model yolo26s.pt --host 127.0.0.1 --variant base --confidence 0.35 --grid-size 800 --no-zoom
```

Per-request arguments strictly **override** server baseline settings. Precedence is evaluated in strict order (priority on what comes last):

1. **Base Framework Defaults** (Lowest priority)
2. **Server Startup Arguments** (`--confidence 0.35`, `--grid-size 800`)
3. **URL Query Parameters** (`/predict?confidence=0.15&enable_zoom=true`)
4. **Form-Data Fields** (Multipart fields overriding query parameters)
5. **JSON Body Parameters** (Highest priority: overrides form, query, and server defaults)

Endpoint aliases (`/predict_yolf_a`, `/predict_yolf_s`) override a
body-supplied `variant` so the alias always runs the advertised preset. All
effective parameters applied to each run are tracked and reported in the JSON
response under `effective_parameters`.

---

## Structured Multi-Level Logging

YOLF provides a unified, thread-safe structured logging facility (`yolf.common.logger`):

- **Timestamped Standard Format**: `[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s`
- **Environment Variable**: Set log level via `YOLF_LOG_LEVEL` (e.g. `export YOLF_LOG_LEVEL=DEBUG`).
- **File Logging**: File logging is enabled by default and writes to a
  user-owned directory: `YOLF_LOG_DIR`, `%LOCALAPPDATA%\yolf\logs` on Windows,
  `$XDG_STATE_HOME/yolf/logs` (or `~/.local/state/yolf/logs`) on Linux, with
  `~/.cache/yolf/logs` as a fallback. Set `YOLF_LOG_TO_FILE=0` to disable it.
- **Programmatic Control**:
  ```python
  from yolf.common.logger import set_log_level, get_logger
  set_log_level("DEBUG")
  logger = get_logger("yolf.custom")
  ```
- **Structured Server Logs**:
  - `log_server_request`: Logs incoming HTTP requests, client IP, source payload type, active variant, and parameter overrides.
  - `log_inference_summary`: Logs completed inference, dimensions, detection counts, small object counts, latency in ms, FPS throughput, and active device.

---

## Domain Exception Hierarchy

All framework errors inherit from `YOLFError` and provide error codes, contextual details, and actionable remediation advice.

```python
from yolf import (
    YOLFError,
    InvalidImageError,
    ConfigurationError,
    ModelNotFoundError,
    ModelLoadError,
    InferenceError,
    HardwareDeviceError,
)
```

| Exception | Base | HTTP | Description |
|---|---|---|---|
| `YOLFError` | `Exception` | 500 | Base exception for all framework errors. Includes `.code`, `.details`, `.remediation`, `.status_code`, and `.to_dict()`. |
| `InvalidImageError` | `YOLFError`, `ValueError` | 400 (413 for the server size cap) | Raised when image is None, empty numpy array, unreadable file, or unsupported format. |
| `ConfigurationError` | `YOLFError`, `ValueError` | 400 | Raised when hyperparameters are invalid (e.g. confidence outside `(0, 1]`, unknown variant name). |
| `ModelNotFoundError` | `YOLFError`, `FileNotFoundError` | 404 | Raised when model checkpoint cannot be found locally and auto-download fails or is disabled. |
| `ModelLoadError` | `YOLFError`, `RuntimeError` | 500 | Raised when weights cannot be loaded into PyTorch or Ultralytics runtime. |
| `InferenceError` | `YOLFError`, `RuntimeError` | 500 | Raised during model forward pass, CUDA Out of Memory, or tiling pipeline failure. |
| `HardwareDeviceError` | `YOLFError`, `RuntimeError` | 500 | Raised when requested hardware acceleration device is unavailable. |
| `ServerRuntimeError` | `YOLFError`, `RuntimeError` | 400/403/500 | Raised when REST API request parsing, payload extraction, or input-policy enforcement fails. |

### `YOLFError` {: #yolferror }
Base class for all errors raised across the YOLF framework. Exposes:
- `err.code`: Unique machine-readable error token (e.g. `"IMAGE_FILE_NOT_FOUND"`).
- `err.message`: Human-readable error description.
- `err.details`: Dictionary containing relevant contextual state and parameters.
- `err.remediation`: Actionable advice detailing how to fix the issue.
- `err.status_code`: Corresponding HTTP REST response code.
- `err.to_dict()`: Structured JSON error envelope (`error`, `status`, `success`) used by the REST server.

### `InvalidImageError` {: #invalidimageerror }
Raised when input image data is invalid, non-existent, empty, or unreadable by OpenCV/PIL.

### `ConfigurationError` {: #configurationerror }
Raised when pipeline hyperparameters (confidence, iou_threshold, grid_size, variant) are invalid or contradictory.

### `ModelNotFoundError` {: #modelnotfounderror }
Raised when model weights cannot be located on disk, in `./weights/`, or cache, and automatic download is disabled or fails.

### `ModelLoadError` {: #modelloaderror }
Raised when a checkpoint file exists but cannot be parsed or loaded into memory.

### `InferenceError` {: #inferenceerror }
Raised during execution if tiling, forward pass, or fusion fails (e.g. CUDA Out of Memory).

### `HardwareDeviceError` {: #hardwaredeviceerror }
Raised when an explicitly requested accelerator device is unavailable on the host system.

### `ServerRuntimeError` {: #serverruntimeerror }
Raised when REST API request parsing or payload extraction fails.
