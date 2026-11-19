---
title: "Troubleshooting"
description: "Fix common YOLF installation, dependency, device, OpenVINO, DirectML, server, and inference problems."
---

# Troubleshooting Guide

### Missing Optional Dependencies
- **Symptom**: `MissingDependencyError [MISSING_OPTIONAL_DEPENDENCY]` when constructing a detector, starting the server, or importing an optional adapter.
- **Cause**: The core package is import-light; detector/server stacks are extras.
- **Fix**: Install `pip install "yolf[detect]"` (detector) or `pip install "yolf[detect,server]"` (REST inference server). See [installation.md](installation.md).

### OpenVINO First Use Is Slow (IR Export)
- **Symptom**: The first `device="openvino"` / `"intel:gpu"` construction can take tens of seconds and logs `OpenVINO IR not found ... exporting ...`.
- **Cause**: YOLF exports the `.pt` checkpoint to OpenVINO IR on first use and reloads it.
- **Fix**: None needed — the IR is cached under `weights/openvino/<model>_openvino_model` and reused on every later run. Pre-export manually with `yolo export model=<weights> format=openvino` to avoid the first-run cost. See [api.md](api.md#hardware-acceleration-device-matrix).

### OpenVINO GPU Not Available
- **Symptom**: `HardwareDeviceError [OPENVINO_GPU_UNAVAILABLE]` when selecting `--device intel:gpu` or `openvino:gpu`.
- **Cause**: The OpenVINO runtime is installed, but it reports no `GPU` plugin (missing Intel GPU driver, unsupported adapter, or a CPU-only OpenVINO build).
- **Fix**: Use `--device openvino` to select the Intel GPU when present and openvino CPU otherwise, use `--device intel:cpu` for OpenVINO CPU, or `--device cpu` for PyTorch CPU. Run `yolf env` to list detected OpenVINO devices and see [api.md](api.md#hardware-acceleration-device-matrix).

### OpenVINO Runtime Not Installed
- **Symptom**: `HardwareDeviceError [OPENVINO_NOT_INSTALLED]` when selecting any `openvino` / `intel:*` device.
- **Cause**: The optional OpenVINO runtime is not installed; YOLF refuses to silently run the request on PyTorch CPU.
- **Fix**: `pip install "yolf[detect,openvino]"`, verify with `yolf env`, or select `--device cpu`. See [installation.md](installation.md).

### OpenVINO Export Failed
- **Symptom**: `ModelLoadError [OPENVINO_EXPORT_FAILED]` when selecting an `intel:*` device.
- **Cause**: The checkpoint could not be exported to OpenVINO IR (unsupported architecture, insufficient disk space, or a broken OpenVINO runtime). YOLF never silently falls back to CPU for Intel devices.
- **Fix**: Run `yolo export model=<weights> format=openvino` to see the underlying error, reinstall with `pip install "yolf[detect,openvino]"`, or run with `--device cpu`. See [errors.md](errors.md) and [api.md](api.md#hardware-acceleration-device-matrix).

### OpenVINO IR Failed to Reload
- **Symptom**: `ModelLoadError [OPENVINO_LOAD_FAILED]` when the cached OpenVINO IR directory exists.
- **Cause**: The cached IR is incomplete or corrupted.
- **Fix**: Delete `weights/openvino/<model>_openvino_model`, rerun so YOLF re-exports it, or run `yolo export model=<weights> format=openvino` manually. See [errors.md](errors.md).

### ONNX Runtime Provider Unavailable
- **Symptom**: `HardwareDeviceError [ONNX_PROVIDER_UNAVAILABLE]` for `provider="cuda"`, `"tensorrt"`, `"openvino"`, `"dml"`, `"coreml"`, `"qnn"`, or `"rocm"`.
- **Cause**: ONNX Runtime execution providers are compiled into the installed wheel/build. The CPU wheel does not include GPU or NPU providers.
- **Fix**: Install the matching build (`onnxruntime-gpu`, `onnxruntime-directml`, `onnxruntime-qnn`, or a Jetson build), or run `provider="cpu"` to isolate the failure. Check `yolf env` for the active provider list. See [Edge deployment](guide/edge-deployment.md).

### ONNX Runtime TensorRT Provider Fails to Load
- **Symptom**: `ONNX_PROVIDER_INACTIVE`, or a loader error for `libnvinfer.so.10` when using `provider="tensorrt"`.
- **Cause**: ONNX Runtime's TensorRT execution provider is built against a specific TensorRT major version. ONNX Runtime 1.32 expects TensorRT 10.x; TensorRT 11 installs `libnvinfer.so.11`, which that provider cannot load.
- **Fix**: Put matching TensorRT 10.x libraries on `LD_LIBRARY_PATH`, or use YOLF's native TensorRT backend (`backend="tensorrt"`) with the installed TensorRT runtime. The native backend validated with TensorRT 11.4.

### TensorRT Engine Fails to Load
- **Symptom**: `ModelLoadError` when loading a `.engine`/`.plan` file.
- **Cause**: TensorRT engines are tied to the TensorRT version, GPU architecture, and usually the JetPack release.
- **Fix**: Re-export the engine on the target device with the installed JetPack/TensorRT version. Do not copy an engine between incompatible Jetson models.

### RKNN Model Returns Split Outputs
- **Symptom**: `InferenceError [RKNN_UNSUPPORTED_OUTPUT]`.
- **Cause**: The YOLF RKNN adapter expects the standard single-output Ultralytics YOLO export.
- **Fix**: Re-export with `format=rknn` from the matching Ultralytics version, or use an ONNX Runtime/TensorRT backend.

### Server Returns 403 `LOCAL_PATHS_DISABLED` / `REMOTE_IMAGES_DISABLED`
- **Symptom**: `image_path` / `image_url` requests are refused by default.
- **Fix**: Upload image bytes, or opt in explicitly: `YOLF_ALLOW_LOCAL_PATHS=1` (constrain with `YOLF_SERVER_INPUT_DIR`) and `YOLF_ALLOW_REMOTE_IMAGES=1` (narrow with `YOLF_ALLOWED_HOSTS`). See [security.md](https://github.com/auraflaa/yolf/blob/main/docs-src/security.md).

### Server Returns 401 `UNAUTHORIZED`
- **Symptom**: Endpoints other than `/health` reject requests.
- **Fix**: Send `Authorization: Bearer <key>` or `X-API-Key: <key>`; the key comes from `YOLF_SERVER_API_KEY` or `--api-key`. See [security.md](https://github.com/auraflaa/yolf/blob/main/docs-src/security.md).

### Server Returns 413 `PAYLOAD_TOO_LARGE` / `IMAGE_TOO_LARGE`
- **Fix**: Reduce the upload size, or raise `YOLF_MAX_UPLOAD_BYTES` (default 32 MiB) / `YOLF_MAX_IMAGE_PIXELS` (default 100 MP) after reviewing the memory budget. See [security.md](https://github.com/auraflaa/yolf/blob/main/docs-src/security.md).

### Server Returns 429 `RATE_LIMIT_EXCEEDED`
- **Fix**: Honor the `Retry-After` header, or raise/disable `YOLF_SERVER_RATE_LIMIT` (requests per client per minute; `0` disables). See [security.md](https://github.com/auraflaa/yolf/blob/main/docs-src/security.md).

### CUDA Out of Memory (OOM)
- Reduce work per image: increase `grid_size` (fewer, larger tiles), lower
  `max_targets`, or disable zoom with `--no-zoom`.
- Use a smaller checkpoint, or retry with `--device cpu` when VRAM is
  insufficient.
- Use an FP16 ONNX or TensorRT export if your runtime supports it; YOLF has no
  global FP16 flag for the PyTorch path.

### Apple Silicon MPS Warnings
- Ensure PyTorch >= 2.0.0 is installed (`pip install torch torchvision`).
- If an MPS kernel fails at runtime, retry with `--device cpu`. YOLF does not
  automatically retry a failed kernel.

### Intel XPU Not Available
- **Symptom**: `torch.xpu.is_available()` is `False` or `--device xpu` falls back to CPU.
- **Cause**: The installed PyTorch wheel has no XPU backend, or the Intel driver / Level Zero runtime is missing.
- **Fix**: Install an XPU-enabled PyTorch build in an isolated environment, update the Intel GPU driver, and verify with `yolf env`. On integrated Arc GPUs, compare CPU vs XPU; small tile batches can be faster on CPU. See [Hardware acceleration](guide/hardware.md).

### Docker Container Starts Without a Model
- **Symptom**: The container exits or reports a missing checkpoint, or the weights volume is empty.
- **Cause**: `YOLF_MODEL` is unset, the model name is not resolvable, or no weights were mounted.
- **Fix**: Mount a writable weights directory at `/app/weights`, set `YOLF_MODEL` to a local filename or recognized Ultralytics name, and allow the first start to download the checkpoint. See [Quickstart](quickstart.md#3-modality-2-containerized-docker-server-volume-weights).

### Package and CLI Versions Disagree
- **Symptom**: `yolf --version` does not match `pip show yolf`.
- **Cause**: Multiple installations, an editable checkout, or a different interpreter owns the `yolf` executable.
- **Fix**: Run `python -m yolf --version` with the intended interpreter, check `which yolf` / `Get-Command yolf`, and reinstall from the checkout with `python -m pip install --force-reinstall .`.

### Docker Image Reports Version `0.1.0` Instead of the Release Tag
- **Symptom**: A locally built image reports `0.1.0` even though the checkout is newer.
- **Cause**: The build had no Git metadata (`.dockerignore` excludes `.git`) and no version argument, so setuptools-scm used its `0.1.0` fallback.
- **Fix**: Build with `--build-arg YOLF_BUILD_VERSION=<version>`.
