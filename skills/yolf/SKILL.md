---
name: yolf
description: Set up, verify, and use YOLF (You Only Look Focused) for training-free adaptive small-object detection on high-resolution, aerial, satellite, maritime, and surveillance imagery. Use when the user mentions YOLF, You Only Look Focused, adaptive or tiled inference, small objects in a large image, or asks to install, run, serve, tune, or troubleshoot YOLF. Do not use for plain Ultralytics training, generic YOLO inference without YOLF, or YOLF repository development.
license: Apache-2.0
compatibility: Python 3.9+ (3.11+ recommended); optional PyTorch, Ultralytics, OpenCV, or ONNX/OpenVINO/TensorRT runtime; network access for PyPI and model weights.
metadata:
  version: "1.0.7"
  package: "yolf"
  docs: "https://auraflaa.github.io/yolf/"
  repository: "https://github.com/auraflaa/yolf"
---

# YOLF

YOLF (You Only Look Focused) is a training-free adaptive inference layer for
high-resolution object detection. It wraps an existing detector checkpoint and
changes **where** and **at what resolution** the detector runs: global discovery,
a coverage grid, targeted zoom crops, and global fusion. The weights are frozen.
YOLF is not a trainer and not a new detector architecture.

This skill is instructions only; there are no helper scripts to install. It
covers installation, environment verification, model choice, CLI and Python API
use, the REST server, variants, tuning, telemetry, and common failures.

## Operating rules

Follow these unless the user explicitly overrides them.

- **Never invent a checkpoint.** `--model` is required. If the user has not
  named one, ask for a local path, an Ultralytics name, an ONNX/OpenVINO/
  TensorRT/RKNN/TFLite/NCNN artifact, a `torchvision:`, `rfdetr:`, `roboflow:`, `mmdet:`, or Hugging Face ID.
- **Ask before heavy or irreversible actions:** installing CUDA/ROCm/XPU
  PyTorch, downloading multi-GB weights, exposing a server beyond localhost, or
  running `yolf update --yes`.
- **Prefer machine-readable output.** Use `--json` and parse stdout. Logs go to
  stderr. `--quiet` suppresses non-error output.
- **Verify before declaring success.** A zero exit code is not proof. Check for
  a detection count, an output artifact, or a parseable JSON envelope.
- **Fall back to CPU before giving up.** Retry with `--device cpu`. A missing
  accelerator is a configuration issue, not a model issue.
- **Do not fabricate benchmark numbers.** Running YOLF does not by itself prove
  AP, speed, or memory wins. Report the exact checkpoint, variant, device, image,
  command, and measured result. Never compare runs with different settings and
  call it a model difference.
- **Keep benchmark presets out of normal inference.** `default` and `fast` are
  operating presets. `campaign_v3`, `campaign`, `benchmark`, and `reproduce_v3` are
  low-confidence benchmark-reproduction presets; they produce many boxes and
  are not everyday defaults.
- **YOLF is for high-resolution imagery.** If a single detector pass already
  sees the objects, plain inference is cheaper. As a rough check, if the long
  side is only about twice the detector input and objects are not tiny, plain
  inference is usually the better first try. Say so instead of adding tiling
  overhead.
- **Do not leak data.** Do not upload user images to third-party services
  without consent. Redact API keys and local paths from reports. YOLF runs
  locally and does not upload images.

## Fast path

If YOLF is already installed, this is the whole loop:

```bash
yolf version
yolf env --json
yolf predict image.jpg --model checkpoint.pt --device cpu --json --quiet
```

If `yolf version` fails, go to Setup. If the predict command fails on an
accelerator, retry the same command with `--device cpu` before diagnosing the
model.

## Discover the installed CLI

The installed binary is the source of truth. Check its help before guessing a
flag or teaching an old syntax.

| Goal | Command |
|---|---|
| Navigation page | `yolf` or `yolf --help` |
| Focused topic guide | `yolf help`, `yolf help quickstart`, `yolf help detect`, `yolf help serve`, `yolf help runtime`, `yolf help update`, `yolf help troubleshooting`, `yolf help all` |
| Every flag for one command | `yolf predict --help`, `yolf serve --help`, `yolf env --help`, `yolf update --help` |
| Documentation URL | `yolf docs <topic> --url` (for example `yolf docs cli --url`) |
| Hardware and backends | `yolf env --json` |

If this skill and the installed help disagree, trust the installed help for that
version and update the skill. The skill describes the stable surface; flags can
be added between releases.

## Route the request

| User is asking for | Go to |
|---|---|
| Install, fix the environment, "can you run YOLF here?" | Setup |
| Detect objects in one image | CLI inference |
| Process a folder or integrate into Python | Python API |
| Provide an HTTP endpoint or container service | Server |
| Choose base/A/S or improve results | Variants and tuning |
| Explain an error, OOM, or bad device | Troubleshooting |
| Measure AP or reproduce benchmark numbers | Out of scope; use the benchmarking protocol with the exact config |
| Train, fine-tune, or benchmark YOLO itself | Out of scope; explain and point to the detector or benchmarking docs |

## Setup

### 1. Preflight

Run these checks directly; no helper script is required. Use the interpreter
that owns the target environment (`python`, `python3`, or `py -3.11`).

| Check | Command |
|---|---|
| Python version | `python --version` |
| Interpreter path | `python -c "import sys; print(sys.executable)"` |
| Optional modules | `python -c "import importlib.util as u; print({m: bool(u.find_spec(m)) for m in ('torch','ultralytics','cv2','flask','onnxruntime','openvino','transformers')})"` |
| Installed YOLF | `yolf --version` or `python -m yolf --version` |
| Hardware | `yolf env --json` |
| Dependency health | `python -m pip check` |

If `yolf` is missing but `python -m yolf` works, the console script is not on
`PATH`. Prefer `python -m yolf` for the rest of the session, or fix `PATH`.

### 2. Choose the smallest install that fits

| Goal | Install |
|---|---|
| CLI diagnostics, config, evaluation library only | `pip install yolf` |
| CLI inference and Python API | `pip install "yolf[detect]"` |
| REST server | `pip install "yolf[detect,server]"` |
| Intel OpenVINO CPU/GPU | `pip install "yolf[detect,openvino]"` |
| ONNX Runtime | `pip install "yolf[detect,onnx]"` plus the provider wheel you need |
| Windows DirectML | `pip install "yolf[detect,directml]"` |
| Hugging Face detectors | `pip install "yolf[detect,hf]"` |
| Benchmark harness (pandas/matplotlib) | `pip install "yolf[detect,bench]"` |

Runtime extras add the backend. Pair them with `detect` unless the detector stack
is already installed. There is no `yolf[cuda]`, `yolf[rocm]`, or `yolf[xpu]`
extra. Those runtimes come from the PyTorch build. Install the matching PyTorch
first, then `pip install "yolf[detect]"`.

Prefer a virtual environment. Use `python -m pip` when multiple interpreters
exist. Do not install `yolf[all]` unless the user explicitly wants every
optional stack; it is heavy.

For a CPU-only machine:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install "yolf[detect]"
```

For CUDA, ROCm, or XPU, use the PyTorch selector that matches the installed
driver and toolkit, then install `yolf[detect]`. Do not guess an accelerator
wheel.

On Windows PowerShell, quote extras and use the interpreter explicitly:

```powershell
py -3.11 -m pip install "yolf[detect]"
```

If the user is working in a YOLF checkout, use an editable install instead:

```bash
pip install -e ".[detect,server]"
```

If `pip install yolf` fails because the release is not published yet, use the
checkout or a local wheel instead of assuming the PyPI name resolves.

### 3. Verify the install

```bash
yolf version
yolf env --json
```

`yolf env --json` must parse as JSON. It reports `torch_installed`,
`accelerator`, `active_device`, `device_name`, `cuda_available`,
`rocm_available`, `mps_available`, `xpu_available`, `openvino_available`,
`openvino_gpu_available`, `inference_backends`, and related fields. Use it to
choose `--device` instead of assuming. If `torch_installed` is false, only
non-PyTorch paths are available.

### 4. Smoke test

Use a real image the user has, not a fabricated detection. Ask for a path if
none was supplied.

```bash
yolf predict path/to/image.jpg \
  --model path/to/checkpoint.pt \
  --device cpu \
  --json --quiet
```

The command must print exactly one JSON object to stdout. Check
`total_detections`, `telemetry`, and `artifacts`. If the user wants an annotated
image, add `--output annotated.jpg` and verify the file exists and is non-empty.

If a GPU run fails, retry the same command with `--device cpu` before
diagnosing the model.

## Models

`--model` accepts:

| Model form | Example | Notes |
|---|---|---|
| Ultralytics checkpoint or name | `yolo26s.pt`, `./weights/custom.pt` | Names may download on first use |
| ONNX | `model.onnx` | Add `--backend onnxruntime` and a provider for GPU |
| TensorRT | `model.engine` or `model.plan` | Add `--backend tensorrt --device cuda` |
| OpenVINO IR directory | `model_openvino_model/` | Use `--device intel:cpu` or `intel:gpu` |
| RKNN | `model.rknn` | Add `--backend rknn`; preview runtime |
| LiteRT / TFLite | `model.tflite` | Add `--backend tflite` (or `edgetpu` for Coral); preview runtime |
| NCNN | `model_ncnn_model/` or `model.param` | Add `--backend ncnn`; preview runtime |
| RF-DETR / Roboflow / MMDet | `rfdetr:base`, `roboflow:<id>`, `mmdet:<cfg>::<ckpt>` | Requires `rfdetr`, `inference`, or `mmdet` |
| Torchvision | `torchvision:fasterrcnn_resnet50_fpn` | Adapter-provided model |
| Hugging Face | `facebook/detr-resnet-50` | Install `yolf[detect,hf]` |
| Custom detector | A detector instance | Python API only |

There is no default checkpoint. If the user has no preference, ask which
checkpoint they already use. Do not silently download a model. When a download
is necessary, say what will be downloaded and roughly why.

`--model` can also come from `YOLF_MODEL`; model names resolve against
`YOLF_WEIGHTS_DIR` when set. `--device` can come from `YOLF_DEVICE`, `--variant`
from `YOLF_VARIANT`, and the backend/provider from `YOLF_BACKEND` /
`YOLF_PROVIDER`. Explicit flags win over environment variables.

YOLF does not bundle weights. The user is responsible for the checkpoint's
license and for dataset/image licenses.

## CLI inference

The `source` can be a local image path, an http(s) URL, or a data URI (JPEG,
PNG, BMP, TIFF, WebP). The Python API also accepts NumPy arrays and PIL images.

```bash
# Annotated image
yolf predict image.jpg --model yolo26s.pt --device cpu --output output.jpg

# Machine-readable JSON only
yolf predict image.jpg --model yolo26s.pt --variant s --device cpu --json

# Quiet script mode
yolf predict image.jpg --model yolo26s.pt --json --quiet
```

Useful flags:

| Flag | Purpose |
|---|---|
| `--variant base\|a\|s` | Pipeline variant |
| `--device cpu\|cuda\|mps\|xpu\|intel:cpu\|intel:gpu\|dml\|...` | Execution device |
| `--backend auto\|ultralytics\|onnxruntime\|tensorrt\|openvino\|rknn\|tflite\|ncnn` | Model loader |
| `--provider cpu\|cuda\|tensorrt\|openvino\|dml\|coreml\|qnn\|rocm` | ONNX Runtime provider |
| `--output PATH` | Write the annotated image |
| `--json` | One JSON envelope on stdout |
| `--quiet` | Suppress non-error output |
| `--preset default\|fast` | Operating preset; `fast` is for interactive checks |
| `--confidence FLOAT` | Final candidate threshold |
| `--grid-size INT` | Coverage tile size in pixels |
| `--max-targets INT` | Zoom crop budget |
| `--no-zoom` | Disable Layer-2 zoom |
| `--diagnostics` | Include YOLF-S routing provenance |
| `--debug` | Show full tracebacks |

Run `yolf predict --help` for the complete flag list in the installed version.

Exit codes: `0` success, `1` runtime/inference error, `2` configuration or CLI
error, `130` interrupt. On failure, read stderr before retrying.

The JSON envelope includes `schema_version`, `status`, `variant`, `model`,
`device`, `backend`, `provider`, `image`, `total_detections`, `labels`,
`class_counts`, `detections`, `diagnostics`, `telemetry`, and `artifacts`.
`diagnostics` is `null` unless YOLF-S runs with `--diagnostics`.

### Read the telemetry

| Field | Meaning | What to do |
|---|---|---|
| `total_detections` | Number of kept boxes | Sanity-check against the image and model |
| `telemetry.small_object_ratio` | Fraction in the COCO small bucket (<32² px) | If objects are small and this is low, check model/zoom |
| `telemetry.tiles_evaluated` | Coverage-grid calls | Higher means more compute |
| `telemetry.zoom_crops` | Targeted zoom calls | Higher means more refinement |
| `telemetry.mean_confidence` | Mean kept confidence | Low values suggest a weak model or threshold |
| `telemetry.latency_ms` | End-to-end time | Compare only on the same hardware/settings |
| `telemetry.coverage_ratio` | Sum of kept box areas / image pixels (not pixel-union deduplicated) | Lower values mean smaller/fewer boxes relative to frame |

If `total_detections` is zero, do not tune blindly. Confirm the model path,
class names, image content, and `--confidence` first.

## Python API

```python
from yolf import YOLF, YOLFA, YOLFS, detect

detector = YOLF(model="yolo26s.pt", device="cpu", variant="base")
result = detector.predict("image.jpg")

print(result.count)
print(result.small_object_ratio)
print(result.latency_ms)
print(result.tiles_evaluated, result.zoom_crops)

result.save("annotated.jpg")
records = result.to_dict()
coco = result.to_coco()
frame = result.to_pandas()   # requires pandas
```

Reuse one detector for a batch. Constructing a detector reloads the model:

```python
detector = YOLF(model="yolo26s.pt", device="cuda")
for path in paths:
    result = detector.predict(path)
    handle(result)
```

The one-shot helper reloads the model on every call. Use it for a single image,
not a loop:

```python
from yolf import detect

result = detect("image.jpg", model="yolo26s.pt", variant="s")
```

`YOLF`, `YOLFA`, and `YOLFS` share the same interface. `variant="a"` or
`variant="s"` starts from that variant's defaults. Per-call overrides are
accepted:

```python
result = detector.predict("image.jpg", confidence=0.3, max_targets=4)
```

Useful detector members: `predict`, `get_config()`, `get_analytics()`,
`reset_analytics()`, and `metadata`. `result.metadata` includes the model,
variant, device, backend, provider, preset, class names, and resolved config.

A custom detector instance can be passed directly in the Python API. See the
repository's custom-models guide for the expected interface.

## Server

```bash
pip install "yolf[detect,server]"

yolf serve \
  --model yolo26s.pt \
  --host 127.0.0.1 \
  --port 5000 \
  --variant base \
  --device cpu \
  --api-key "$YOLF_SERVER_API_KEY"
```

The CLI defaults to `127.0.0.1` (local only). Keep `127.0.0.1` for local work.
Bind `0.0.0.0` only when the user explicitly wants remote access, require
`--api-key`, and say that the endpoint is exposed.
`--api-key` defaults to `YOLF_SERVER_API_KEY` (legacy `YOLF_API_KEY`). On
PowerShell, use `$env:YOLF_SERVER_API_KEY`. On a shared host, export the
variable and omit `--api-key` so the key is not in the process list.

Security rules:

- Use `--api-key` for anything beyond localhost. When set, it is required on
  every endpoint except `/health`.
- Local `image_path` inputs and remote `image_url` inputs are disabled by
  default. Enable them with `--allow-local-paths` / `--allow-remote-images`,
  and restrict them with `--input-dir` / `--allowed-hosts`.
- Keep `--max-upload-bytes`, `--max-image-pixels`, and `--rate-limit` in place
  for untrusted clients.
- Put remote deployments behind TLS and a reverse proxy. Do not publish the
  Flask server directly to the internet.

Endpoints: `GET /`, `GET /health`, `GET /info`, `GET /metrics`,
`POST /predict`, plus variant aliases `POST /predict_yolf`,
`POST /predict_yolf_a`, and `POST /predict_yolf_s`. Use `/info` for the resolved
config and analytics, and `/metrics` for Prometheus text.

Multipart upload:

```bash
curl -sS -X POST http://127.0.0.1:5000/predict \
  -H "Authorization: Bearer $YOLF_SERVER_API_KEY" \
  -F "file=@image.jpg" \
  -F "confidence=0.25"
```

JSON base64 is also supported with `{"image_base64": "..."}`. Check readiness
with `curl -sS http://127.0.0.1:5000/health`. Omit the `Authorization` header
when no API key is configured. On Windows, use `curl.exe`; PowerShell's `curl`
alias is not curl.

Docker and edge containers are deployment topics. Point to the repository's
Docker section and edge-deployment guide when needed; do not invent container
commands for a host you have not inspected. Run `yolf serve --help` for the
server flags in the installed version.

## Variants

| Variant | Class | Strategy | Best for |
|---|---|---|---|
| Base | `YOLF` | Discovery + 640 px coverage grid + uncertainty-driven 320 px zoom + global fusion | Mixed object scales in high-resolution imagery |
| A | `YOLFA` | Refinement-first target queue, then residual coverage | Crowded scenes where small targets are the priority |
| S | `YOLFS` | Full static grid, tile-level routing, dynamic zoom, one shared fusion | Dedicated aerial, satellite, maritime, and small-object domains |

Start with `base` unless the scene clearly matches A or S. No variant is
universally best; compare on a representative sample before committing. Use
`--preset fast` only for interactive checks, not as evidence.

A useful starting point, not a guarantee:

| Situation | Try first |
|---|---|
| Mixed scales, general high-resolution image | `base` |
| Crowded scene, small targets are the priority | `a` |
| Aerial/satellite/maritime, dense small objects | `s` |
| CPU-only, interactive check | `base --preset fast` |
| Very large image, memory constrained | Smaller checkpoint, `--max-targets 2`, lower `--max-patch`; test `--grid-size` for the call/memory trade-off |

## Tuning

Resolution order: explicit API/CLI/HTTP value -> named preset -> variant
defaults -> variant YAML. Canonical parameter names win over aliases.

| Parameter | Default | What it changes |
|---|---|---|
| `confidence` | `0.25` | Final candidate threshold |
| `iou_threshold` | `0.4` | Per-patch detector NMS IoU |
| `base_pass_conf` | `0.05` | Discovery threshold; low-score priors seed zoom |
| `base_pass_iou` | `0.25` | Discovery NMS IoU |
| `global_nms_threshold` | `0.4` | Fusion/global NMS IoU |
| `grid_size` | `640` | Coverage/static tile size |
| `target_tile_size` | `320` | Zoom crop size |
| `overlap` | `0.2` base / `0.0` A/S | Tile overlap |
| `max_targets` | `6` | Zoom crop budget |
| `enable_zoom` | `true` | Layer-2 zoom refinement |

`iou_threshold` is detector NMS, not evaluation IoU. Use
`global_nms_threshold` for fusion and `base_pass_iou` for the discovery pass.

Tune in this order, one change at a time:

1. `confidence` — the most common cause of too many or too few boxes.
2. `max_targets` / `enable_zoom` — recover small objects or cut cost.
3. `grid_size` — balance coverage against detector calls.
4. `overlap` — only after the grid is right.
5. `global_nms_threshold` — only when duplicate/suppressed boxes are the clear
   problem.
6. `base_pass_conf` — only when discovery is missing the priors that should
   seed zoom.

Record the exact command and checkpoint with any result. Do not compare runs
with different confidence or grid settings and call it a model difference.

Named presets:

- `default` — variant defaults.
- `fast` — fewer zoom targets and score-based selection; interactive only.
- `effective_radius` — confidence-sorted zoom placement with Effective Radius
  placed-tile suppression.
- `paper_campaign`, `paper` — locked benchmark protocol (`super_gaussian`
  GNMS, `boundary_shifted` grid, `K=8`, `confidence=0.01`). Not for everyday
  inference.
- `campaign_v3`, `campaign`, `benchmark`, `reproduce_v3` — legacy low-confidence
  benchmark-reproduction presets. Do not use them as everyday defaults.

## Hardware and backends

Run `yolf env --json` first. Let YOLF auto-select a device by omitting
`--device`. If an accelerator fails, retry `--device cpu`.

| Runtime | How to run | Status |
|---|---|---|
| CPU | `--device cpu` | Supported baseline |
| Intel OpenVINO CPU/GPU | `--device intel:cpu` or `intel:gpu` plus `yolf[detect,openvino]` | Supported |
| Intel XPU | `--device xpu` with an XPU PyTorch build | Supported |
| NVIDIA CUDA | `--device cuda` with a CUDA PyTorch build | Supported |
| ONNX Runtime | `--backend onnxruntime --provider cpu\|cuda\|...` | Supported |
| Native TensorRT | `--backend tensorrt --device cuda` with a matching TensorRT runtime | Supported |
| AMD ROCm | `--device rocm` or `hip` with a ROCm PyTorch build | Preview |
| Apple MPS | `--device mps` with standard macOS PyTorch | Preview |
| Windows DirectML | `--device dml` or `qualcomm` plus `yolf[detect,directml]` | Preview |
| Core ML | `--backend coreml` | Preview |
| Qualcomm QNN | `--backend qnn` | Preview |
| Rockchip RKNN | `--backend rknn` with `rknn-toolkit-lite2` | Preview |
| LiteRT / TFLite / Coral | `--backend tflite` or `edgetpu` | Preview |
| NCNN (ARM / Pi) | `--backend ncnn` with `ncnn` | Preview |

Status labels can lag in the CLI help. The runtime-support page is authoritative,
and `yolf env --json` tells you what this machine can actually use.
`yolf help runtime` is the focused, installed-version guide.

`--backend` and `--provider` are usually unnecessary. Use them when the file
extension is ambiguous or the runtime needs an explicit provider.

OS-level checks, if the user has them installed: `nvidia-smi` for NVIDIA,
`rocminfo` for ROCm, and `xpu-smi` for Intel. Do not block on them; `yolf env
--json` is the primary source of truth.

## Troubleshooting

| Symptom | Action |
|---|---|
| `MissingDependencyError` / `MISSING_OPTIONAL_DEPENDENCY` | Install `pip install "yolf[detect]"`; for server work use `"yolf[detect,server]"` |
| `MODEL_REQUIRED` | Pass `--model` or set `YOLF_MODEL`; there is no default checkpoint |
| `ModelNotFoundError` | Check the path, URL, or Ultralytics name; confirm the file is readable |
| `HardwareDeviceError` / device unavailable | Run `yolf env --json`; retry with `--device cpu`; do not reinstall blindly |
| CUDA out of memory | Use a smaller checkpoint, lower `grid_size` or `max_targets`, or run on CPU/ONNX |
| `InvalidImageError` | Check the path and format; the API also accepts NumPy arrays, PIL images, URLs, and base64 |
| Server will not start | Confirm `"yolf[detect,server]"`, that the port is free, and that the model path loads |
| JSON parse error | Use `--json --quiet`; logs belong on stderr, stdout must contain one object |
| `yolf update` fails in a checkout | Editable installs are not auto-updated; use `git pull` and `pip install -e ".[detect]"` |
| Slow CPU run | Try a smaller checkpoint, `--preset fast`, `--no-zoom`, or an ONNX/OpenVINO backend |
| `TILE_BUDGET_TOO_SMALL` | Increase `--max-patch` or reduce the coverage grid |
| `UNKNOWN_PRESET` | Use `default` or `fast`, or an exact benchmark preset name |
| Server returns `PAYLOAD_TOO_LARGE` | Reduce the image or raise `--max-upload-bytes` after checking memory |
| Server returns `RATE_LIMIT_EXCEEDED` | Wait, or raise `--rate-limit`; `0` disables the limiter |

For the full error catalogue, run `yolf help troubleshooting` or
`yolf docs errors` / `yolf docs troubleshooting`, or see the official
documentation.

## Verification checklist

Before reporting success, confirm:

- [ ] `yolf version` prints a version.
- [ ] `yolf env --json` parses and the chosen device is actually available.
- [ ] Inference exits 0.
- [ ] `--json` output parses and contains the expected `total_detections`.
- [ ] If `--output` was requested, the file exists and is non-empty.
- [ ] The report states the checkpoint, variant, device, and image used.
- [ ] If the run was a GPU fallback, say that CPU was used and why.
- [ ] If the result is a benchmark claim, the exact command and settings are
      recorded and the benchmarking protocol was followed.

## Report template

Use this when handing the run back to the user:

```text
YOLF run
- Package: yolf <version>
- Checkpoint: <path or model id>
- Variant: base|a|s
- Device/backend/provider: <device> / <backend> / <provider>
- Image: <path or URL>
- Command: <exact command>
- Result: <N> detections; latency <ms>; tiles <n>; zooms <n>
- Artifact: <output path, if any>
- Caveats: <GPU fallback, CPU-only, preview runtime, no labeled evaluation, etc.>
```

If there is no labeled evaluation, say so. Detection counts and latency are not
AP.

## Boundaries

Use this skill for **using** YOLF. Do not use it for:

- training or fine-tuning YOLO models;
- generic Ultralytics inference where YOLF is not involved;
- developing the YOLF repository itself;
- reproducing benchmark results without the separate benchmarking protocol;
- deep Docker/Kubernetes deployment; point to the repository's deployment docs.

## Official documentation

- Repository: https://github.com/auraflaa/yolf
- Documentation: https://auraflaa.github.io/yolf/
- Quickstart: https://auraflaa.github.io/yolf/quickstart/
- Benchmarks: https://auraflaa.github.io/yolf/benchmarks/
- Hyperparameters: https://auraflaa.github.io/yolf/hyperparameters/
- CLI reference: https://auraflaa.github.io/yolf/cli/
- Python API: https://auraflaa.github.io/yolf/api/
- Variants: https://auraflaa.github.io/yolf/variants/
- Installation: https://auraflaa.github.io/yolf/installation/
- Backend validation: https://auraflaa.github.io/yolf/guide/backend-validation/
- Custom models: https://auraflaa.github.io/yolf/guide/custom-models/
- Errors: https://auraflaa.github.io/yolf/errors/
- Troubleshooting: https://auraflaa.github.io/yolf/troubleshooting/
- YOLF vs. SAHI: `https://auraflaa.github.io/yolf/guide/yolf-vs-sahi/`
- Kaggle Quickstart: `https://www.kaggle.com/code/priyangshumukherjee/yolf-quickstart-adaptive-small-object-detection`
- Colab Quickstart: `https://colab.research.google.com/github/auraflaa/yolf/blob/main/notebooks/yolf_quickstart.ipynb`
- Preprint: `https://arxiv.org/abs/2612.08125`
