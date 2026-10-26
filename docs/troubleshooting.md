# Troubleshooting Guide

### Missing Optional Dependencies
- **Symptom**: `MissingDependencyError [MISSING_OPTIONAL_DEPENDENCY]` on `import yolf` usage of `Detector`, or when calling `run_yolf` / variant pipelines.
- **Cause**: The core package is import-light; detector/server stacks are extras.
- **Fix**: `pip install "yolf[detect]"` (detector), `"yolf[server]"` (REST server), or `"yolf[all]"`. See [installation.md](installation.md).

### OpenVINO First Use Is Slow (IR Export)
- **Symptom**: The first `device="openvino"` / `"intel:gpu"` construction takes ~30–120 s and logs `OpenVINO IR not found ... exporting ...`.
- **Cause**: YOLF exports the `.pt` checkpoint to OpenVINO IR on first use and reloads it.
- **Fix**: None needed — the IR is cached under `weights/openvino/<model>_openvino_model` and reused on every later run. Pre-export manually with `yolo export model=<weights> format=openvino` to avoid the first-run cost. See [api.md](api.md#hardware-acceleration-device-matrix).

### OpenVINO Export Failed
- **Symptom**: `ModelLoadError [OPENVINO_EXPORT_FAILED]` when selecting an `intel:*` device.
- **Cause**: The checkpoint could not be exported to OpenVINO IR (missing `openvino` runtime, unsupported architecture, or corrupted weights). YOLF never silently falls back to CPU for Intel devices.
- **Fix**: Run `yolo export model=<weights> format=openvino` to see the underlying error, reinstall with `pip install "yolf[detect]" openvino`, or run with `--device cpu`. See [errors.md](errors.md) and [api.md](api.md#hardware-acceleration-device-matrix).

### Server Returns 403 `LOCAL_PATHS_DISABLED` / `REMOTE_IMAGES_DISABLED`
- **Symptom**: `image_path` / `image_url` requests are refused by default.
- **Fix**: Upload image bytes, or opt in explicitly: `YOLF_ALLOW_LOCAL_PATHS=1` (constrain with `YOLF_SERVER_INPUT_DIR`) and `YOLF_ALLOW_REMOTE_IMAGES=1` (narrow with `YOLF_ALLOWED_HOSTS`). See [security.md](security.md).

### Server Returns 401 `UNAUTHORIZED`
- **Symptom**: Endpoints other than `/health` reject requests.
- **Fix**: Send `Authorization: Bearer <key>` or `X-API-Key: <key>`; the key comes from `YOLF_SERVER_API_KEY` or `--api-key`. See [security.md](security.md).

### Server Returns 413 `PAYLOAD_TOO_LARGE` / `IMAGE_TOO_LARGE`
- **Fix**: Reduce the upload size, or raise `YOLF_MAX_UPLOAD_BYTES` (default 32 MiB) / `YOLF_MAX_IMAGE_PIXELS` (default 100 MP) after reviewing the memory budget. See [security.md](security.md).

### Server Returns 429 `RATE_LIMIT_EXCEEDED`
- **Fix**: Honor the `Retry-After` header, or raise/disable `YOLF_SERVER_RATE_LIMIT` (requests per client per minute; `0` disables). See [security.md](security.md).

### CUDA Out of Memory (OOM)
- Reduce tile batch size: YOLF batches slices automatically. You can restrict max memory usage or switch to CPU/MPS.
- Enable half precision (FP16).

### Apple Silicon MPS Warnings
- Ensure PyTorch >= 2.0.0 is installed (`pip install torch torchvision`).
- If an unsupported MPS kernel is encountered, YOLF falls back safely to CPU.
