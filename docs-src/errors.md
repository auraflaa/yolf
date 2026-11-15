---
title: "Error handling"
description: "YOLF exception hierarchy, error codes, HTTP status mapping, CLI exit codes, remediation strings, and debugging guidance."
---

# Error Handling & Troubleshooting Guide

YOLF provides a domain-specific exception hierarchy, structured JSON error envelopes for HTTP REST endpoints, and diagnostic exit codes for CLI operations.

---

## 1. Python Exception Hierarchy

All exceptions in YOLF inherit from [`YOLFError`](api.md#yolferror), which provides machine-readable error codes, structured contextual details, and actionable remediation advice.

```
YOLFError (Base Exception)
├── InvalidImageError (HTTP 400/413, ValueError)
├── ConfigurationError (HTTP 400, ValueError)
├── ModelNotFoundError (HTTP 404, FileNotFoundError)
├── ModelLoadError (HTTP 500, RuntimeError)
├── InferenceError (HTTP 500, RuntimeError)
├── HardwareDeviceError (HTTP 500, RuntimeError)
├── ServerRuntimeError (HTTP 400/403/500, RuntimeError)
└── MissingDependencyError (HTTP 500, ImportError)
```

### Exception Reference Table

| Exception Class | Base Classes | HTTP Code | Common Error Codes | Primary Cause |
|---|---|---|---|---|
| [`YOLFError`](api.md#yolferror) | `Exception` | 500 | `YOLF_GENERAL_ERROR` | Base class for all framework errors. |
| [`InvalidImageError`](api.md#invalidimageerror) | `YOLFError`, `ValueError` | 400 (413 for the server size cap) | `IMAGE_FILE_NOT_FOUND`, `IMAGE_NONE_ERROR`, `IMAGE_DECODE_FAILED`, `IMAGE_ARRAY_EMPTY`, `BASE64_DECODE_FAILED`, `URL_FETCH_FAILED` | Input image file missing, invalid dimensions, empty array, or corrupted binary payload. |
| [`ConfigurationError`](api.md#configurationerror) | `YOLFError`, `ValueError` | 400 | `INVALID_VARIANT`, `INVALID_CONFIDENCE`, `INVALID_IOU`, `INVALID_GRID_SIZE`, `INVALID_MODEL_TASK` | Pipeline hyperparameters out of valid bounds or unsupported model task (e.g. classification/segmentation instead of detection). |
| [`ModelNotFoundError`](api.md#modelnotfounderror) | `YOLFError`, `FileNotFoundError` | 404 | `MODEL_NOT_FOUND` | Model checkpoint not found on disk, in `./weights/`, or cache, and automatic download failed. |
| [`ModelLoadError`](api.md#modelloaderror) | `YOLFError`, `RuntimeError` | 500 | `MODEL_LOAD_FAILED` | Checkpoint file exists but failed to initialize in PyTorch or Ultralytics runtime. |
| [`InferenceError`](api.md#inferenceerror) | `YOLFError`, `RuntimeError` | 500 | `INFERENCE_FAILED`, `PIPELINE_INFERENCE_FAILED` | Detection forward pass failed, out-of-memory (CUDA OOM), or tiling execution error. |
| [`HardwareDeviceError`](api.md#hardwaredeviceerror) | `YOLFError`, `RuntimeError` | 500 | `DEVICE_UNAVAILABLE` | Explicitly requested compute accelerator (CUDA/MPS/XPU) cannot be initialized. |
| [`ServerRuntimeError`](api.md#serverruntimeerror) | `YOLFError`, `RuntimeError` | 400/403/500 | `LOCAL_PATHS_DISABLED`, `REMOTE_IMAGES_DISABLED`, `URL_HOST_NOT_ALLOWED` | REST endpoint payload extraction or input-policy error. |
| `MissingDependencyError` | `YOLFError`, `ImportError` | 500 | `MISSING_OPTIONAL_DEPENDENCY` | An optional detector, server, or edge-runtime dependency is not installed. |

---

## 2. Catching Exceptions in Python

```python
from yolf import YOLF, detect
from yolf.api import YOLFError, InvalidImageError, ConfigurationError, InferenceError

try:
    detector = YOLF(model="yolo26s.pt", variant="base", confidence=0.25)
    result = detector.predict("aerial_recon.jpg")
    print(f"Detected {result.count} objects in {result.latency_ms:.1f} ms.")

except InvalidImageError as e:
    print(f"[Image Error] {e.code}: {e.message}")
    print(f"Action: {e.remediation}")
    print(f"Context: {e.details}")

except ConfigurationError as e:
    print(f"[Config Error] {e.code}: {e.message}")
    print(f"Action: {e.remediation}")

except InferenceError as e:
    print(f"[Inference Failure] {e.code}: {e.message}")
    print(f"Action: {e.remediation}")

except YOLFError as e:
    print(f"[YOLF Error] {e.code}: {e.message}")
```

---

## 3. HTTP REST API Error Format

When running YOLF as an HTTP microservice (`yolf serve` or Docker container), errors are returned in a structured JSON envelope:

### Schema

```json
{
  "error": {
    "type": "InvalidImageError",
    "code": "NO_IMAGE_PROVIDED",
    "message": "No valid image found in request payload.",
    "details": {},
    "remediation": "Provide a multipart file upload ('file'), raw image bytes, or JSON with 'image_base64'."
  },
  "status": "error",
  "success": false
}
```

### Common HTTP Error Status Codes

- **400 Bad Request**:
  - No usable image in the request payload (`NO_IMAGE_PROVIDED`).
  - Corrupted or undecodable image bytes (`IMAGE_DECODE_FAILED`).
  - Invalid Base64 encoding string (`BASE64_DECODE_FAILED`).
  - Malformed or non-object JSON body (`INVALID_JSON`).
  - Out-of-bounds hyperparameter overrides (e.g. `confidence: 1.5`).
- **403 Forbidden** (denied by default; see [security.md](https://github.com/auraflaa/yolf/blob/main/docs-src/security.md)):
  - Server-local image paths disabled (`LOCAL_PATHS_DISABLED`) — enable with `YOLF_ALLOW_LOCAL_PATHS=1` plus `YOLF_SERVER_INPUT_DIR`.
  - Remote image URLs disabled (`REMOTE_IMAGES_DISABLED`) — enable with `YOLF_ALLOW_REMOTE_IMAGES=1`.
  - URL resolves to a private/loopback address (`URL_HOST_NOT_ALLOWED`).
  - Path outside `YOLF_SERVER_INPUT_DIR` (`LOCAL_PATH_OUTSIDE_INPUT_DIR`).
- **401 Unauthorized**:
  - Missing or wrong bearer/API key (`UNAUTHORIZED`) — set `YOLF_SERVER_API_KEY` or `--api-key`.
- **404 Not Found**:
  - Target model checkpoint not found on server (`MODEL_NOT_FOUND`).
  - Requesting an unregistered URL route (`ENDPOINT_NOT_FOUND`).
- **413 Payload Too Large**:
  - Request body over `YOLF_MAX_UPLOAD_BYTES` (`PAYLOAD_TOO_LARGE`).
  - Decoded image over `YOLF_MAX_IMAGE_PIXELS` (`IMAGE_TOO_LARGE`).
- **429 Too Many Requests**:
  - Per-client sliding-window limit over `YOLF_SERVER_RATE_LIMIT` (`RATE_LIMIT_EXCEEDED`); response includes `Retry-After`.
- **500 Internal Server Error**:
  - GPU Out of Memory (CUDA OOM) or runtime inference crash (`INFERENCE_FAILED`).
  - Corrupted PyTorch weights file on disk (`MODEL_LOAD_FAILED`).

Every error response carries a `remediation` field pointing to the relevant
documentation page; the table below maps codes to the same guidance.

| Code | HTTP | Remediation source |
|---|---|---|
| `LOCAL_PATHS_DISABLED`, `REMOTE_IMAGES_DISABLED`, `URL_HOST_NOT_ALLOWED`, `LOCAL_PATH_OUTSIDE_INPUT_DIR` | 403 | [security.md](https://github.com/auraflaa/yolf/blob/main/docs-src/security.md) |
| `UNAUTHORIZED` | 401 | [security.md](https://github.com/auraflaa/yolf/blob/main/docs-src/security.md) |
| `PAYLOAD_TOO_LARGE`, `IMAGE_TOO_LARGE` | 413 | [security.md](https://github.com/auraflaa/yolf/blob/main/docs-src/security.md) |
| `RATE_LIMIT_EXCEEDED` | 429 | [security.md](https://github.com/auraflaa/yolf/blob/main/docs-src/security.md) |
| `INVALID_JSON`, `ENDPOINT_NOT_FOUND` | 400/404 | [api.md](api.md) |
| `OPENVINO_NOT_INSTALLED`, `OPENVINO_GPU_UNAVAILABLE` | - | [installation.md](installation.md), [troubleshooting.md](troubleshooting.md), [guide/hardware.md](guide/hardware.md) |
| `OPENVINO_EXPORT_FAILED`, `OPENVINO_LOAD_FAILED` | - | [api.md](api.md#hardware-acceleration-device-matrix), [troubleshooting.md](troubleshooting.md) |
| `ONNXRUNTIME_NOT_INSTALLED`, `ONNX_PROVIDER_UNAVAILABLE`, `ONNX_PROVIDER_INACTIVE` | - | [guide/edge-deployment.md](guide/edge-deployment.md), [troubleshooting.md](troubleshooting.md) |
| `TENSORRT_NOT_INSTALLED`, `INVALID_TENSORRT_MODEL` | - | [guide/edge-deployment.md](guide/edge-deployment.md), [troubleshooting.md](troubleshooting.md) |
| `RKNN_NOT_INSTALLED`, `RKNN_RUNTIME_FAILED`, `RKNN_UNSUPPORTED_OUTPUT` | - | [guide/edge-deployment.md](guide/edge-deployment.md), [troubleshooting.md](troubleshooting.md) |
| `MISSING_OPTIONAL_DEPENDENCY` | — | [installation.md](installation.md) |

---

## 4. CLI Exit Codes & Error Reporting

The `yolf` command-line utility uses structured POSIX exit codes:

| Exit Code | Meaning | Example Scenario |
|---|---|---|
| `0` | **Success** | Inference completed or diagnostics printed successfully. |
| `1` | **Runtime / Inference Failure** | Image file not found, model weights corrupted, or CUDA OOM. |
| `2` | **Configuration / Argument Error** | Invalid confidence flag (`--conf 2.5`), unrecognized variant, or malformed CLI arguments. |
| `130` | **Process Terminated** | Interrupted by user with `Ctrl+C` (`SIGINT`). |

### CLI Error Output Example

```bash
$ yolf predict missing.jpg --model yolo26s.pt

[ERROR] InvalidImageError (IMAGE_FILE_NOT_FOUND):
  Image file not found: missing.jpg
  Remediation: Check the path or pass an http(s) URL / base64-encoded image.
```

To display full Python stack tracebacks for debugging:

```bash
yolf predict aerial.jpg --debug
```

---

## 5. Troubleshooting Common Scenarios

### Scenario A: CUDA Out of Memory (OOM)
- **Symptom**: `torch.cuda.OutOfMemoryError: CUDA out of memory`.
- **Cause**: Gigapixel images with small `grid_size` generate dozens of simultaneous slice tensors if batch size is too large.
- **Remediation**:
  1. Increase `grid_size` from 640 to 960 or 1280 to reduce total patch count.
  2. Disable zoom refinement if not needed (`--no-zoom` or `enable_zoom=False`).
  3. Force CPU execution if GPU VRAM is under 4 GB (`--device cpu` or `device="cpu"`).

### Scenario B: Model Checkpoint Not Found
- **Symptom**: `[MODEL_NOT_FOUND] Model checkpoint not found at 'custom_weights.pt'`.
- **Remediation**:
  1. Place the `.pt` file into `./weights/custom_weights.pt` or specify the absolute path.
  2. In Docker, mount the host directory: `-v /host/weights:/app/weights` and set `-e YOLF_WEIGHTS_DIR=/app/weights`.

### Scenario C: Image Format Unreadable by OpenCV
- **Symptom**: `[IMAGE_DECODE_FAILED] Failed to load image from path`.
- **Remediation**:
  1. Ensure the file is not 0 bytes: `ls -lh image.jpg`.
  2. Verify format is standard 8-bit RGB/BGR JPEG, PNG, BMP, or TIFF. For 16-bit multi-band satellite GeoTIFFs, convert to 8-bit 3-channel BGR before passing to YOLF.

---

## 6. Release and Packaging Errors

These failures occur in maintainer or deployment workflows, not at inference
time. The full release procedure is in [Releasing & Versioning](https://github.com/auraflaa/yolf/blob/main/docs-src/releasing.md).

| Symptom | Cause and fix |
|---|---|
| `Tag vX.Y.Z resolved to A.B.C` | The tag and the setuptools-scm version disagree. Fetch tags and re-tag the intended commit. |
| Docker image reports the fallback `0.0.1` | The image was built without `--build-arg YOLF_BUILD_VERSION=<version>` and without Git metadata. Rebuild or pull the published CPU versioned tag. |
| `Docker Hub credentials are missing` | Add the `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` repository secrets. |
| `is not a namespaced Docker Hub repository` | Set `DOCKERHUB_IMAGE` to `<account>/<repository>`. |
| PyPI rejects the version | Use a PEP 440 tag such as `v0.0.1`; local `+` segments are disabled by design. |
