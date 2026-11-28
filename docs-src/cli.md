---
title: "CLI reference"
description: "Every YOLF command and flag: predict, serve, env, docs, JSON output, hardware devices, shared hyperparameters, and exit codes."
---

# Command-Line Interface (CLI) Reference

!!! note "Pre-release"
    The examples assume `yolf` is installed. Until `v0.1.0` is published,
    install from a checkout or a local wheel.

The `yolf` command-line executable provides direct access to all execution
modalities, diagnostics, and online documentation:
- **`yolf`** / **`yolf --help`**: A small Rich navigation overview. With no
  arguments on a terminal it opens a numbered menu; in a pipe it prints the
  same overview without prompting.
- **`yolf help TOPIC`** / **`yolf help all`**: Detailed help pages for
  `quickstart`, `detect`, `serve`, `runtime`, `update`, `release`,
  `troubleshooting`, and `docs`.
- **`yolf predict`**: Single-image inference on local workstations or remote URLs.
- **`yolf serve`**: Isolated HTTP REST endpoint server.
- **`yolf env`**: Hardware acceleration, platform, and GPU diagnostics.
- **`yolf update`**: Check PyPI or upgrade the current Python environment.
- **`yolf docs`** / **`yolf --docs`**: Direct topic redirection to official online documentation.
- **`yolf version`** / **`yolf --version`**: Installed version reporting.

`yolf COMMAND --help` remains the authoritative, complete flag reference for a
single command. The root overview intentionally does not dump every flag.

Global runtime flags `--debug` and `--quiet`/`-q` work before or after a
subcommand. `--quiet` suppresses non-error output; logs always go to `stderr`.

---

## 1. `yolf serve` (HTTP REST Endpoint Server)

Launch an isolated HTTP REST inference server. The shared hyperparameter flags can be passed as command-line arguments to establish server defaults, including the YOLF-S routing, dynamic-select, class-aware, and diagnostics controls. `--model` is required; it may also be supplied through `YOLF_MODEL`.

### Basic Syntax

```bash
yolf serve [OPTIONS]
```

Or via Python module:

```bash
python -m yolf.server [OPTIONS]
```

The CLI default host is `127.0.0.1`, so the server is local-only unless `--host 0.0.0.0` is passed.
Use `--host 127.0.0.1` for local-only work, and add `--api-key` before exposing
it beyond localhost.

### Server & Network Arguments

| Flag | Type | Default | Description |
|---|---|---|---|
| `--host` | `str` | `127.0.0.1` | Bind address; pass `0.0.0.0` to accept remote connections. |
| `--port`, `-p` | `int` | `5000` | Port to listen on. |
| `--variant`, `-V` | `str` | `base` | YOLF pipeline variant (`base`, `a`, or `s`). |
| `--model`, `-m` | `str` | **required** | Model checkpoint path, name, or Hugging Face ID. Resolved against `YOLF_WEIGHTS_DIR` if mounted. May also be set with `$YOLF_MODEL`; there is no default checkpoint. |
| `--device`, `-d` | `str` | `$YOLF_DEVICE` or auto | Execution device (`cuda`, `rocm`/`hip`, `mps`, `xpu`, `openvino`/`intel:gpu`/`intel:cpu`, `qualcomm`/`dml`, `cpu`). `openvino` picks the Intel GPU when available and OpenVINO CPU otherwise; `intel:gpu`, `rocm`, `dml`, and `qualcomm` fail fast when unavailable. |
| `--backend` | `str` | `$YOLF_BACKEND` or auto | `auto`, `ultralytics`, `onnxruntime`, `tensorrt`, `openvino`, `rknn`, or an accelerator alias (`coreml`, `directml`, `qnn`). |
| `--provider` | `str` | `$YOLF_PROVIDER` or auto | ONNX Runtime provider: `cpu`, `cuda`, `tensorrt`, `openvino`, `dml`, `coreml`, `qnn`, or `rocm`. |
| `--api-key` | `str` | unset | Require a bearer token on all non-health endpoints. |

### Algorithmic & Hyperparameter Arguments

The full per-variant matrix is in the [README hyperparameter reference](https://github.com/auraflaa/yolf#hyperparameters). This table lists the shared CLI surface.

| Flag | Type | Default | Description |
|---|---|---|---|
| `--confidence`, `--conf`, `-c` | `float` | `0.25` | Final candidate confidence threshold. |
| `--base-pass-conf`, `--base-pass-confidence` | `float` | `0.05` | Discovery confidence; low-score priors seed zoom only. |
| `--iou-threshold`, `--iou`, `--threshold` | `float` | `0.4` | Detector NMS IoU (per-patch candidates). |
| `--base-pass-iou` | `float` | `0.25` | NMS IoU for the global base pass. |
| `--global-nms-threshold`, `--fusion-iou-threshold` | `float` | `0.4` | IoU threshold for global fusion. |
| `--preset` | `str` | none | `default`, `fast`, or `effective_radius`; `paper_campaign`/`paper` and legacy `campaign_v3`/`campaign`/`benchmark`/`reproduce_v3` reproduce low-confidence benchmark protocols and are not for everyday inference. |
| `--grid-size`, `--tile-size` | `int` | `640` | Coverage grid slice size in pixels. |
| `--grid-placement` | `str` | `edge_clipped` | Coverage tile border policy: `edge_clipped` or `boundary_shifted`. |
| `--static-tile-size` | `str` | `640` | YOLF-S static tile size in pixels, or `cell`. |
| `--zoom-size`, `--target-tile-size` | `int` | `320` | Layer-2 zoom crop size. |
| `--overlap-ratio`, `--overlap`, `--static-overlap` | `float` | `0.2` base / `0.0` a,s | Grid/static tile overlap. |
| `--grid` / `--no-grid` | flag | enabled | Enable or disable the native-resolution coverage grid. |
| `--enable-zoom` / `--no-zoom` | flag | enabled | Base/A zoom refinement toggle. |
| `--max-targets` | `int` | `6` | Maximum targeted/zoom crop budget. |
| `--max-det` | `int` | `300` | Detector cap per crop; use `500` for paper/baseline parity. |
| `--max-patch` | `str` | none | Total patch ceiling, or `grid` for coverage-grid only. |
| `--target-select` | `str` | `uncertain` | Base/A zoom policy: `uncertain`, `effective_radius`, or legacy `score`. |
| `--target-min-count` | `int` | `2` | Minimum priors to anchor an uncertain window. |
| `--uncertain-max-score` | `float` | `0.5` | Upper confidence bound for uncertain priors. |
| `--uncertain-max-size` | `int` | `64` | Maximum box side for uncertain priors. |
| `--zoom-skip-large` | `float` | `0` | Skip zoom windows over confident large objects (`0` = off). |
| `--zoom-skip-score` | `float` | `0.25` | Confidence threshold for `--zoom-skip-large`. |
| `--routing` / `--no-routing` | flag | `true` (S) | YOLF-S tile-level routing. |
| `--route-conf` | `float` | `0.05` | Minimum confidence considered for routing. |
| `--dynamic` / `--no-dynamic` | flag | `true` (S) | YOLF-S dynamic refinement pass. |
| `--dynamic-select` | `str` | `uncertain` | `uncertain`/`cover`/`density`, `effective_radius`, or `score`/`frs`. |
| `--class-aware` / `--class-agnostic` | flag | `true` (S) | YOLF-S per-class vs class-agnostic fusion. |
| `--diagnostics` | flag | off | Add YOLF-S routing provenance. |
| `--zoom-filter` / `--no-zoom-filter` | flag | `true` | Reject truncated/oversized zoom boxes. |
| `--zoom-max-box` | `float` | `160` | Maximum kept box side from zoom crops. |
| `--edge-px` | `int` | `2` | Border margin for truncation tests. |
| `--base-trust-px` | `float` | `160` | Base detections above this side receive elevated spatial trust. |
| `--fragment-contain` | `float` | `0.8` base; ignored A/S | Drop fused boxes contained in trusted base boxes. |
| `--grid-edge-drop` / `--no-grid-edge-drop` | flag | `true` base; `false` A/S | Drop boxes cut by inner grid/static seams. |
| `--fusion` | `str` | `centrality_nms` | `centrality_nms` or `legacy_gnms` (base/A). |
| `--centrality-mode`, `--gnms-mode` | `str` | `centrality` | GNMS kernel: `centrality`, `projection`, `corridor`, `gaussian`, `inner_edge_cdf`, or `super_gaussian`. |
| `--tau-sg` | `float` | `0.85` | Flat-top scale for `super_gaussian`. |
| `--tau-scale` | `float` | `0.3333` | Sigmoid scale for `inner_edge_cdf`. |
| `--fusion-centrality-weight` | `float` | `0.5` | Spatial-trust weight in fusion ranking. |
| `--frs` / `--no-frs` | flag | `true` | Avoid redundant refinement windows in covered areas (active with `effective_radius` or `score`/`frs` selection). |
| `--frs-dynamic` / `--no-frs-dynamic` | flag | `true` | Adapt that suppression to object scale. |


### Example Server Commands

```bash
# 1. Base YOLF with custom confidence and zoom disabled
yolf serve --variant base --port 5000 --model yolo26s.pt --confidence 0.3 --no-zoom

# 2. YOLF-S on GPU with custom slice size and routing threshold
yolf serve --variant s --port 5002 --model yolo26s.pt --static-tile-size 800 --route-conf 0.1 --device cuda

# 3. Base YOLF with custom fragment and grid-edge suppression
yolf serve --model yolo26s.pt --variant base --port 5001 --fragment-contain 0.8 --grid-edge-drop
```

---

## 2. `yolf predict` (Inference on Images)

Execute inference on one image and print a compact telemetry summary plus a
detection preview table:

```bash
# Basic inference with annotated visualization output
yolf predict aerial.jpg --model yolo26s.pt --output annotated.jpg

# Machine-readable JSON envelope (detections, telemetry, artifacts)
yolf predict --model yolo26s.pt aerial.jpg --json

# Extract only the detections with jq
yolf predict --model yolo26s.pt aerial.jpg --json | jq '.detections'

# Run YOLF-S with custom confidence and slice size
yolf predict aerial.jpg --variant s --model yolo26s.pt --confidence 0.2 --grid-size 800

# Script-friendly: no summary or preview, errors still go to stderr
yolf predict --model yolo26s.pt aerial.jpg --quiet --output annotated.jpg

# Edge runtimes
yolf predict aerial.jpg --model weights/yolo26s.engine --backend tensorrt --device cuda
yolf predict aerial.jpg --model weights/yolo26s.onnx --backend onnxruntime --provider cuda
yolf predict aerial.jpg --model weights/yolov8s-rk3588.rknn --backend rknn
```

`--json` writes exactly one JSON object to `stdout`; logs go to `stderr`, so the
output can be parsed directly by scripts and CI. It contains `schema_version`,
`status`, `variant`, `model`, `device`, `backend`, `provider`, `image`,
`total_detections`, `labels`, `class_counts`, `detections`, `diagnostics`,
`telemetry`, and `artifacts`. The `diagnostics` field is `null` unless YOLF-S
runs with `--diagnostics`. The detection fields mirror the `DetectionResult`
attributes documented in [api.md](api.md#class-detectionresult).

---

## 3. `yolf env` (Hardware Diagnostics)

Inspect local execution hardware and GPU acceleration:

```bash
# Formatted human-readable diagnostics table
yolf env

# Machine-readable JSON output
yolf env --json
```

The report includes hardware diagnostics plus `inference_backends` with the
available ONNX Runtime providers, TensorRT, OpenVINO devices, and RKNN runtime.

---

## 4. `yolf update` (Release Updates)

```bash
yolf update --check      # check PyPI, do not install
yolf update              # check, confirm, install
yolf update --yes        # non-interactive install
yolf update --force      # reinstall the latest release
yolf update --json       # machine-readable status
```

`yolf --update` and `yolf --upgrade` are shorthand aliases for `yolf update`.
The updater runs `python -m pip install --upgrade yolf` inside the current
interpreter, so it upgrades the virtual environment that owns the `yolf`
command. It never edits an editable checkout; in a git checkout it prints the
`git pull` and `pip install -e .` steps instead. Update checks are cached for
24 hours under the user cache directory. Set `YOLF_UPDATE_CHECK=0` to suppress
the navigation notice.

---

## 5. `yolf help` (Layered Help)

```bash
yolf help                 # overview
yolf help quickstart      # install, run, serve
yolf help detect          # inputs, models, devices, examples
yolf help serve           # endpoints and server options
yolf help runtime         # CUDA/XPU/OpenVINO/ONNX/TensorRT/RKNN
yolf help update          # update behavior
yolf help release         # maintainer release flow
yolf help troubleshooting # common fixes
yolf help all             # every topic
```

The overview stays short. Use `yolf COMMAND --help` for the complete argparse
flag list and `yolf help TOPIC` for a focused guide.

---

## 6. `yolf docs` (Interactive Documentation Redirection)

Quickly launch or resolve documentation pages directly from your shell. By default, it opens your default web browser to the requested topic. With `--url`, it prints the target URL to `stdout` for headless scripting.

### Basic Syntax

```bash
# Subcommand syntax
yolf docs [TOPIC] [OPTIONS]

# Top-level flag shorthand
yolf --docs [TOPIC]
```

### Supported Topics

| Topic Keyword | Documentation Page | URL Target |
|---|---|---|
| *(empty)* | Documentation Homepage | `https://auraflaa.github.io/yolf/` |
| `quickstart` | Quickstart Tutorial | `https://auraflaa.github.io/yolf/quickstart/` |
| `benchmarks` | Benchmarks & Paper Tables | `https://auraflaa.github.io/yolf/benchmarks/` |
| `api` | Python API Reference | `https://auraflaa.github.io/yolf/api/` |
| `cli` | CLI Command Reference | `https://auraflaa.github.io/yolf/cli/` |
| `cheatsheet` | Developer Cheatsheet | `https://auraflaa.github.io/yolf/cheatsheet/` |
| `hyperparameters` | Hyperparameter Reference | `https://auraflaa.github.io/yolf/hyperparameters/` |
| `hardware` | Hardware Acceleration Matrix | `https://auraflaa.github.io/yolf/guide/hardware/` |
| `edge` | Edge Deployment | `https://auraflaa.github.io/yolf/guide/edge-deployment/` |
| `updating` | Updating YOLF | `https://auraflaa.github.io/yolf/updating/` |
| `errors` | Error Handling & Exceptions | `https://auraflaa.github.io/yolf/errors/` |
| `architecture` | Core Pipeline Architecture | `https://auraflaa.github.io/yolf/architecture/` |
| `variants` | Variant Guide | `https://auraflaa.github.io/yolf/variants/` |
| `custom_models` | Custom Model Guide | `https://auraflaa.github.io/yolf/guide/custom-models/` |
| `runtime` | Runtime Support | `https://auraflaa.github.io/yolf/guide/backend-validation/` |
| `faq` | Frequently Asked Questions | `https://auraflaa.github.io/yolf/faq/` |
| `troubleshooting` | Troubleshooting Guide | `https://auraflaa.github.io/yolf/troubleshooting/` |
| `installation` | Installation & Environments | `https://auraflaa.github.io/yolf/installation/` |

### CLI Usage Examples

```bash
# Open documentation homepage in browser
yolf docs

# Open API Reference directly
yolf docs api

# Print CLI reference URL for scripting (no browser launch)
yolf docs cli --url

# Shorthand top-level flag
yolf --docs cheatsheet
```

---

## 7. Terminal Help (`--help`)

The root help is a minimal Rich navigation page. It lists the common starting
commands, the numbered Explore menu, global flags, and the documentation links
without dumping every option. Detailed information is available on demand:

```bash
# Primary navigation
yolf
yolf --help

# Focused topic pages
yolf help detect
yolf help runtime
yolf help all

# Complete flag reference for one command
yolf predict --help
yolf serve --help
yolf env --help
yolf update --help
yolf docs --help
```

---

## 8. Exit Codes & Error Handling

The CLI provides clean, actionable error messages on `stderr` and uses standard exit codes:

| Exit Code | Meaning | Example |
|---|---|---|
| `0` | **Success** | Prediction completed or info outputted cleanly. |
| `1` | **Runtime Failure** | Missing image file (`InvalidImageError`), model load failure (`ModelLoadError`), or CUDA OOM (`InferenceError`). |
| `2` | **Configuration Error** | Invalid parameter flag (`ConfigurationError`), such as `--conf 2.5` or unknown variant. |
| `130` | **Cancelled** | Process terminated by user with `Ctrl+C`. |

### Error Output & Debugging

When a failure occurs, YOLF suppresses messy tracebacks and prints an actionable remediation block:

```bash
$ yolf predict --model yolo26s.pt non_existent.jpg

[ERROR] InvalidImageError (IMAGE_FILE_NOT_FOUND):
  Image file not found: non_existent.jpg
  Remediation: Ensure 'non_existent.jpg' exists and is accessible.
```

To display full Python stack tracebacks for deeper debugging, use `--debug`:

```bash
yolf predict --model yolo26s.pt aerial.jpg --debug
```
