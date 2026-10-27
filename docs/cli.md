# Command-Line Interface (CLI) Reference

The `yolf` command-line executable provides direct access to all execution modalities, diagnostics, and online documentation:
- **`yolf predict`**: Single-image inference on local workstations or remote URLs.
- **`yolf serve`**: Isolated HTTP REST endpoint server (Modality 3 and Docker entrypoint).
- **`yolf env`**: Hardware acceleration, platform, and GPU diagnostics.
- **`yolf docs`** / **`yolf --docs`**: Direct topic redirection to official online documentation.
- **`yolf --help`**: Concise terminal help with commands, backends, accelerator targets, and guides.
- **`yolf version`** / **`yolf --version`**: Installed version reporting.

Global runtime flags `--debug` and `--quiet`/`-q` work before or after a
subcommand. `--quiet` suppresses non-error output; logs always go to `stderr`.

---

## 1. `yolf serve` (HTTP REST Endpoint Server)

Launch an isolated HTTP REST inference server. All algorithmic hyperparameters can be passed as command-line arguments to establish server defaults.

### Basic Syntax

```bash
yolf serve [OPTIONS]
```

Or via Python module:

```bash
python -m yolf.server [OPTIONS]
```

### Server & Network Arguments

| Flag | Type | Default | Description |
|---|---|---|---|
| `--host` | `str` | `0.0.0.0` | Bind IP address for incoming requests. |
| `--port`, `-p` | `int` | `5000` | Port to listen on. |
| `--variant`, `-V` | `str` | `base` | YOLF pipeline variant (`base`, `a`, or `s`). |
| `--model`, `-m` | `str` | `yolov8x.pt` | Model checkpoint path, name, or Hugging Face ID. Resolved against `YOLF_WEIGHTS_DIR` if mounted. |
| `--device`, `-d` | `str` | `$YOLF_DEVICE` or auto | Execution device (`cuda`, `mps`, `xpu`, `openvino`/`intel:gpu`/`intel:cpu`, `cpu`). `openvino` picks the Intel GPU when available and OpenVINO CPU otherwise; `intel:gpu` fails fast without a GPU plugin. |
| `--api-key` | `str` | unset | Require a bearer token on all non-health endpoints. |

### Algorithmic & Hyperparameter Arguments

| Flag | Type | Default | Description |
|---|---|---|---|
| `--confidence`, `--conf`, `-c` | `float` | `0.25` | Candidate detection confidence threshold. |
| `--iou-threshold`, `--iou`, `--threshold` | `float` | `0.4` | Detector NMS IoU threshold passed to the backend (per-patch candidates). |
| `--base-pass-iou` | `float` | `0.25` | NMS IoU for the global base pass. |
| `--global-nms-threshold`, `--fusion-iou-threshold` | `float` | `0.4` | IoU threshold for centrality-weighted global fusion. |
| `--grid-size`, `--tile-size` | `int` | `640` | Coverage grid slice dimension in pixels. |
| `--zoom-size`, `--target-tile-size` | `int` | `320` | Layer 2 dynamic zoom crop window size in pixels. |
| `--overlap-ratio`, `--overlap` | `float` | `0.2` | Overlap ratio between adjacent grid slices. |
| `--enable-zoom` / `--no-zoom` | flag | `True` | Master toggle to enable or disable Layer 2 zoom refinement. |
| `--max-targets` | `int` | `6` | Maximum dynamic zoom crop budget per frame. |
| `--max-patch` | `int` | None | Total patch ceiling budget ($N_{grid} + N_{targets}$). |
| `--target-select` | `str` | `uncertain` | Zoom placement policy (`uncertain`, `score`). |
| `--target-min-count` | `int` | `2` | Minimum candidate priors required to anchor a zoom window. |
| `--uncertain-max-score` | `float` | `0.5` | Upper confidence bound for a base box to qualify as uncertain. |
| `--uncertain-max-size` | `int` | `64` | Maximum bounding box dimension (px) for uncertain priors. |
| `--cluster-eps` | `float` | `120.0` | Spatial clustering distance (YOLF-A DBSCAN). |
| `--cluster-min-samples` | `int` | `2` | Minimum cluster samples (YOLF-A DBSCAN). |
| `--routing` / `--no-routing` | flag | `True` (s) | Enable Tile Effective Radius routing (YOLF-S). |
| `--route-conf` | `float` | `0.05` | Confidence threshold for detections evaluated during routing. |
| `--r-eff-threshold` | `float` | `0.35` | Routing threshold for Tile Effective Radius. |
| `--alpha-c` | `float` | `1.0` | Density scaling factor: alpha = alpha_c * log10(10 + N). |
| `--alpha` | `float` | Auto | Manual override for density sensitivity alpha. |
| `--radius` | `float` | Auto | Manual override for foveal/routing radius R. |
| `--ocl` | `str` | `image` | Operation Calculation Level (`image` or `tile`). |
| `--zoom-filter` / `--no-zoom-filter` | flag | `True` | Filter truncated border fragments and oversized detections from zoom crops. |
| `--zoom-max-box` | `int` | `160` | Maximum allowed box dimension (px) originating from zoom crops. |
| `--edge-px` | `int` | `2` | Border margin (px) to reject detections touching tile edges. |
| `--base-trust-px` | `int` | `160` | Base detections >= base_trust_px receive C=1.1 and are never suppressed. |
| `--base-centrality-scale` | `float` | `0.5` | Centrality scaling multiplier for small base pass detections. |
| `--fragment-contain` | `float` | `0.8` | Drops boxes >= 80% contained inside trusted base boxes. |
| `--grid-edge-drop` / `--no-grid-edge-drop` | flag | `True` | Drop boxes cut by inner grid seams; keep at outer borders. |
| `--fusion` | `str` | `centrality_nms` | Global fusion algorithm (`centrality_nms` or `legacy_gnms`). |
| `--fusion-centrality-weight` | `float` | `0.5` | Centrality weight w in ranking score. |
| `--centrality-mode`, `--gnms-mode` | `str` | `co_v4` | Centrality formula (`co_v4` default, shorthand `v4`; also `pe_v2`, `pe_v4`, `co_v2`, `original`, `base`). |
| `--sigma-scale` | `float` | `0.25` | Gaussian kernel standard deviation scale for `co_v4`. |
| `--tau-scale` | `float` | `0.3333` | Sigmoid temperature scale for `pe_v4`. |
| `--class-aware` / `--class-agnostic` | flag | `True` | Class-aware vs class-agnostic suppression. |
| `--frs` / `--no-frs` | flag | `True` | Enable Foveated Redundancy Suppression. |
| `--frs-dynamic` / `--no-frs-dynamic` | flag | `True` | Dynamic object-scale rho sizing for FRS. |

### Example Server Commands

```bash
# 1. Base YOLF with custom confidence and zoom disabled
yolf serve --variant base --port 5000 --model yolov8x.pt --confidence 0.3 --no-zoom

# 2. YOLF-S on GPU with custom slice size and routing threshold
yolf serve --variant s --port 5002 --model yolov8n.pt --grid-size 800 --r-eff-threshold 0.4 --device cuda

# 3. YOLF-A with custom DBSCAN clustering parameters
yolf serve --variant a --port 5001 --cluster-eps 150 --cluster-min-samples 3
```

---

## 2. `yolf predict` (Inference on Images)

Execute inference on one image and print a compact telemetry summary plus a
detection preview table:

```bash
# Basic inference with annotated visualization output
yolf predict aerial.jpg --model yolov8x.pt --output annotated.jpg

# Machine-readable JSON envelope (detections, telemetry, artifacts)
yolf predict aerial.jpg --json

# Extract only the detections with jq
yolf predict aerial.jpg --json | jq '.detections'

# Run YOLF-S with custom confidence and slice size
yolf predict aerial.jpg --variant s --model yolov8n.pt --confidence 0.2 --grid-size 800

# Script-friendly: no summary or preview, errors still go to stderr
yolf predict aerial.jpg --quiet --output annotated.jpg
```

`--json` writes exactly one JSON object to `stdout`; logs go to `stderr`, so the
output can be parsed directly by scripts and CI. It contains `schema_version`,
`status`, `variant`, `model`, `device`, `image`, `total_detections`, `labels`,
`class_counts`, `detections`, `telemetry`, and `artifacts`. The detection
fields mirror the `DetectionResult` attributes documented in
[api.md](api.md#class-detectionresult).

---

## 3. `yolf env` (Hardware Diagnostics)

Inspect local execution hardware and GPU acceleration:

```bash
# Formatted human-readable diagnostics table
yolf env

# Machine-readable JSON output
yolf env --json
```

---

## 4. `yolf docs` (Interactive Documentation Redirection)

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
| *(empty)*, `home`, `index` | Documentation Homepage | `https://auraflaa.github.io/yolf/` |
| `quickstart` | Quickstart Tutorial | `https://auraflaa.github.io/yolf/quickstart/` |
| `api` | Python API Reference | `https://auraflaa.github.io/yolf/api/` |
| `cli` | CLI Command Reference | `https://auraflaa.github.io/yolf/cli/` |
| `cheatsheet` | Developer Cheatsheet | `https://auraflaa.github.io/yolf/cheatsheet/` |
| `hardware`, `gpu` | Hardware Acceleration Matrix | `https://auraflaa.github.io/yolf/guide/hardware/` |
| `errors`, `exceptions` | Error Handling & Exceptions | `https://auraflaa.github.io/yolf/errors/` |
| `architecture` | Core Pipeline Architecture | `https://auraflaa.github.io/yolf/architecture/` |
| `yolf_s`, `s` | Small-Object Preset (YOLF-S) | `https://auraflaa.github.io/yolf/yolf_s_spec/` |
| `contributing` | Contribution Guidelines | `https://auraflaa.github.io/yolf/contributing/` |
| `conduct` | Code of Conduct | `https://auraflaa.github.io/yolf/code_of_conduct/` |
| `security` | Security & Vulnerability Policy | `https://auraflaa.github.io/yolf/security/` |
| `faq` | Frequently Asked Questions | `https://auraflaa.github.io/yolf/faq/` |
| `troubleshooting` | Troubleshooting Guide | `https://auraflaa.github.io/yolf/troubleshooting/` |
| `installation`, `install` | Installation & Environments | `https://auraflaa.github.io/yolf/installation/` |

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

## 5. Terminal Help (`--help`)

All commands (`yolf`, `predict`, `serve`, `env`, `docs`, `version`) provide
concise, copy-pasteable terminal help with supported model backends, accelerator
targets, practical examples, and online documentation links:

```bash
# Main top-level help
yolf --help

# Subcommand-specific help
yolf predict --help
yolf serve --help
yolf env --help
yolf docs --help
```

---

## 6. Exit Codes & Error Handling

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
$ yolf predict non_existent.jpg

[ERROR] InvalidImageError (IMAGE_FILE_NOT_FOUND):
  Image file not found: non_existent.jpg
  Remediation: Ensure 'non_existent.jpg' exists and is accessible.
```

To display full Python stack tracebacks for deeper debugging, use `--debug`:

```bash
yolf predict aerial.jpg --debug
```

