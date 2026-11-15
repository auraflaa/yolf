# Copyright 2026 Anonymous Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""YOLF command-line interface.

The CLI is deliberately import-light.  ``yolf --version``, ``yolf --env``,
``yolf docs``, and ``yolf --help`` must work in a core-only install; the
detection stack (torch/OpenCV/Flask) is imported only when a subcommand that
needs it actually runs.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys

from yolf import __version__
from yolf.errors import ConfigurationError, MissingDependencyError, YOLFError
from yolf.params import add_hyperparameter_args, extract_hyperparameters

DOCS_BASE_URL = "https://auraflaa.github.io/yolf/"

DOCS_TOPICS = {
    "quickstart": f"{DOCS_BASE_URL}quickstart/",
    "api": f"{DOCS_BASE_URL}api/",
    "cli": f"{DOCS_BASE_URL}cli/",
    "cheatsheet": f"{DOCS_BASE_URL}cheatsheet/",
    "installation": f"{DOCS_BASE_URL}installation/",
    "architecture": f"{DOCS_BASE_URL}architecture/",
    "variants": f"{DOCS_BASE_URL}variants/",
    "custom_models": f"{DOCS_BASE_URL}guide/custom-models/",
    "hardware": f"{DOCS_BASE_URL}guide/hardware/",
    "edge": f"{DOCS_BASE_URL}guide/edge-deployment/",
    "runtime": f"{DOCS_BASE_URL}guide/backend-validation/",
    "updating": f"{DOCS_BASE_URL}updating/",
    "errors": f"{DOCS_BASE_URL}errors/",
    "troubleshooting": f"{DOCS_BASE_URL}troubleshooting/",
    "faq": f"{DOCS_BASE_URL}faq/",
}


def resolve_docs_url(topic: str = None) -> str:
    """Resolve a topic name to a target documentation URL."""
    if not topic:
        return DOCS_BASE_URL
    clean = str(topic).lower().strip().replace("-", "_")
    return DOCS_TOPICS.get(clean, DOCS_BASE_URL)


def open_docs_url(topic: str = None, print_only: bool = False) -> str:
    """Open a documentation URL in a web browser, or return it for printing."""
    import webbrowser

    url = resolve_docs_url(topic)
    if not print_only:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    return url


def _load_detect():
    """Import the public detection entry point with an actionable error."""
    try:
        from yolf.api import detect, validate_config
    except ImportError as exc:
        raise MissingDependencyError(
            f"Detection dependencies are not installed ({exc}).",
            details={"error": str(exc)},
            remediation='Install them with: pip install "yolf[detect]"',
        ) from exc
    return detect, validate_config


def _load_server():
    """Import the REST server with an actionable error."""
    try:
        from yolf.server import run_server
    except ImportError as exc:
        raise MissingDependencyError(
            f"Server dependencies are not installed ({exc}).",
            details={"error": str(exc)},
            remediation='Install them with: pip install "yolf[server,detect]"',
        ) from exc
    return run_server


def _print_env(as_json: bool) -> None:
    from yolf.common.device import print_env_info

    print_env_info(as_json=as_json)


def _env_int(name: str, default: int) -> int:
    """Read an integer environment variable without crashing on bad values."""
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _add_device_argument(parser: argparse.ArgumentParser) -> None:
    """Add the shared ``--device`` option with consistent help text."""
    parser.add_argument(
        "--device",
        "-d",
        default=os.environ.get("YOLF_DEVICE"),
        metavar="DEVICE",
        help=(
            "Execution device. 'cuda' (NVIDIA), 'rocm'/'hip' (AMD), 'mps' "
            "(Apple Silicon), 'xpu' (Intel Arc/XPU), 'openvino' (Intel GPU "
            "when available, else OpenVINO CPU), 'intel:gpu', 'intel:cpu', "
            "'qualcomm'/'dml' (Windows DirectML), or 'cpu'. "
            "Default: $YOLF_DEVICE or auto-detect."
        ),
    )


def _add_backend_arguments(parser: argparse.ArgumentParser) -> None:
    """Add backend and ONNX Runtime provider options."""
    parser.add_argument(
        "--backend",
        default=os.environ.get("YOLF_BACKEND"),
        metavar="NAME",
        help=(
            "Inference backend: 'auto', 'ultralytics', 'onnxruntime', "
            "'tensorrt', 'openvino', or 'rknn'. Default: $YOLF_BACKEND or auto."
        ),
    )
    parser.add_argument(
        "--provider",
        default=os.environ.get("YOLF_PROVIDER"),
        metavar="NAME",
        help=(
            "ONNX Runtime execution provider: 'cpu', 'cuda', 'tensorrt', "
            "'openvino', 'dml', 'coreml', 'qnn', or 'rocm'. "
            "Default: $YOLF_PROVIDER or auto."
        ),
    )


def _run_update(args) -> int:
    """Check for or install a newer YOLF release."""
    from yolf.updater import check_for_updates, get_current_version, perform_update

    info = check_for_updates(force=bool(args.force))
    if getattr(args, "json", False):
        payload = {
            "current_version": get_current_version(),
            "latest_version": info.latest_version if info else None,
            "update_available": bool(info and info.update_available),
            "checked": info is not None,
        }
        print(json.dumps(payload, indent=2))
        return 0 if info is not None else 1

    if info is None:
        print(
            "Could not check PyPI. Verify the network connection and try again, "
            "or install manually with: python -m pip install --upgrade yolf"
        )
        return 1

    if info.update_available:
        print(f"YOLF v{info.current_version} -> v{info.latest_version}")
        if getattr(args, "check", False):
            print("Run 'yolf update' to install it.")
            return 0
        return perform_update(
            target_version=info.latest_version,
            assume_yes=bool(getattr(args, "yes", False)),
        )

    print(f"YOLF v{info.current_version} is up to date.")
    if getattr(args, "force", False):
        return perform_update(
            assume_yes=bool(getattr(args, "yes", False)),
            force=True,
        )
    return 0


def _build_json_payload(result, args) -> dict:
    """Build a stable, machine-readable envelope for ``predict --json``."""
    variant = result.metadata.get("variant", args.variant)
    shape = list(result.orig_shape) if result.orig_shape else None
    payload = {
        "schema_version": "1.0",
        "status": "success",
        "variant": variant,
        "model": result.metadata.get("model", args.model),
        "device": result.metadata.get("device"),
        "backend": result.metadata.get("backend"),
        "provider": result.metadata.get("provider"),
        "image": {
            "source": args.source,
            "shape": shape,
            "pixels": result.image_pixels,
        },
        "total_detections": result.count,
        "labels": sorted(result.class_counts),
        "class_counts": result.class_counts,
        "detections": result.to_dict(),
        "diagnostics": result.metadata.get("diagnostics"),
        "telemetry": {
            "latency_ms": result.latency_ms,
            "fps": result.fps,
            "small_objects": result.small_objects,
            "medium_objects": result.medium_objects,
            "large_objects": result.large_objects,
            "small_object_ratio": result.small_object_ratio,
            "mean_confidence": result.mean_confidence,
            "density_per_mp": result.density_per_mp,
            "coverage_ratio": result.coverage_ratio,
            "tiles_evaluated": result.tiles_evaluated,
            "zoom_crops": result.zoom_crops,
            "total_patches": result.total_patches,
        },
        "artifacts": {},
    }
    if args.output:
        payload["artifacts"]["annotated_image"] = args.output
    return payload


def _print_detection_preview(result, limit: int = 10) -> None:
    """Print a compact, aligned detection table instead of raw long lines."""
    total = result.count
    if total == 0:
        print("No detections above the confidence threshold.")
        return
    shown = min(total, limit)
    print(f"Detections (showing {shown} of {total}):")
    print(f"  {'#':>3}  {'Label':<20} {'Conf':>6}  {'Area(px)':>10}  Box (x1, y1, x2, y2)")
    print(f"  {'-' * 3}  {'-' * 20} {'-' * 6}  {'-' * 10}  {'-' * 24}")
    for index, det in enumerate(result.to_dict()[:shown], start=1):
        label = str(det["label"])
        if len(label) > 20:
            label = label[:19] + "..."
        box = det["box"]
        box_text = f"{box[0]:.0f}, {box[1]:.0f}, {box[2]:.0f}, {box[3]:.0f}"
        print(
            f"  {index:>3}  {label:<20} {det['score']:>6.2f}  "
            f"{det['area']:>10.0f}  {box_text}"
        )
    if total > shown:
        print(f"  ... {total - shown} more; use --json for the complete result.")


def build_parser() -> argparse.ArgumentParser:
    """Build the full argparse parser (import-light)."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--debug",
        action="store_true",
        help="Show full tracebacks when a command fails.",
    )
    common.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Suppress non-error output (logs still go to stderr).",
    )

    # Subcommands accept the same runtime flags, but with SUPPRESS defaults so
    # ``yolf --quiet predict ...`` is not overwritten by the subparser default.
    sub_common = argparse.ArgumentParser(add_help=False)
    sub_common.add_argument("--debug", action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    sub_common.add_argument("--quiet", "-q", action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    parser = argparse.ArgumentParser(
        prog="yolf",
        parents=[common],
        description=f"""YOLF | You Only Look Focused (v{__version__})
Training-free adaptive small-object detection for high-resolution imagery.

Models     Ultralytics YOLO/RT-DETR, Torchvision, Hugging Face, custom PyTorch
Devices    NVIDIA GPU (CUDA), Apple Silicon Metal (MPS), Intel Arc (XPU),
           Intel OpenVINO (GPU/CPU), CPU
Variants   base (balanced) | a (aggressive) | s (small-object aerial)
""",
        epilog=f"""
Quick start:
  yolf predict --model yolo26s.pt aerial.jpg --output annotated.jpg
  yolf predict --model yolo26s.pt aerial.jpg --json
  yolf serve --model yolo26s.pt --port 5000 --variant base
  yolf env
  yolf docs api

Documentation: {DOCS_BASE_URL}
Issues:        https://github.com/auraflaa/yolf/issues
""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", "-v", action="store_true", help="Show YOLF version and exit.")
    parser.add_argument("--env", action="store_true", help="Print execution hardware and accelerator diagnostics.")
    parser.add_argument(
        "--docs",
        nargs="?",
        const="",
        default=None,
        metavar="TOPIC",
        help=f"Open or display official documentation ({DOCS_BASE_URL}). Optional topics: api, cli, quickstart, hardware, errors, architecture, contributing.",
    )

    subparsers = parser.add_subparsers(dest="command", title="Commands", metavar="COMMAND")

    # Command: predict (Modality 1 CLI)
    pred_parser = subparsers.add_parser(
        "predict",
        parents=[sub_common],
        help="Run adaptive object detection on an image.",
        description="""
Run training-free adaptive small-object detection on a high-resolution image.
The image is partitioned into coverage tiles, ambiguous regions are zoomed, and
overlapping detections are fused with Centrality NMS.
""",
        epilog="""
Examples:
  yolf predict --model yolo26s.pt aerial.jpg --output output.jpg
  yolf predict --model yolo26s.pt aerial.jpg --json
  yolf predict --model yolo26s.pt image.tif --variant s --grid-size 800 --confidence 0.2
  yolf predict scene.jpg --model torchvision:fasterrcnn_resnet50_fpn --device cuda
""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    pred_parser.add_argument("source", help="Input image path, http(s) URL, or data URI (JPEG, PNG, BMP, TIFF, WebP).")
    pred_parser.add_argument(
        "--model",
        "-m",
        default=os.environ.get("YOLF_MODEL"),
        help=(
            "Required. Model checkpoint path, name, or identifier: Ultralytics "
            "(yolo26s.pt), Torchvision (torchvision:fasterrcnn_resnet50_fpn), "
            "or Hugging Face (facebook/detr-resnet-50). "
            "May also be set with $YOLF_MODEL."
        ),
    )
    pred_parser.add_argument(
        "--variant",
        "-V",
        choices=["base", "a", "s"],
        default=os.environ.get("YOLF_VARIANT", "base"),
        help=(
            "Pipeline preset: 'base' (balanced), 'a' (aggressive dense-scene "
            "refinement), or 's' (small-object aerial). Default: $YOLF_VARIANT or base."
        ),
    )
    _add_device_argument(pred_parser)
    _add_backend_arguments(pred_parser)
    pred_parser.add_argument("--output", "-o", default=None, metavar="PATH", help="Save the annotated image to PATH.")
    pred_parser.add_argument(
        "--json",
        action="store_true",
        help="Print one machine-readable JSON envelope (detections, telemetry, artifacts) to stdout.",
    )
    add_hyperparameter_args(pred_parser)

    # Command: version
    subparsers.add_parser(
        "version",
        parents=[sub_common],
        help="Show YOLF version and exit.",
        description="Show the installed YOLF version and exit.",
    )

    # Command: env
    env_parser = subparsers.add_parser(
        "env",
        parents=[sub_common],
        help="Print GPU and execution environment diagnostics.",
        description="Inspect host system, PyTorch runtime, and hardware accelerator compatibility (CUDA, ROCm, MPS, XPU, OpenVINO, DirectML/Qualcomm, CPU).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    env_parser.add_argument("--json", action="store_true", help="Output diagnostics in JSON format.")

    # Command: update
    update_parser = subparsers.add_parser(
        "update",
        parents=[sub_common],
        help="Check for or install the latest YOLF release.",
        description="Check PyPI and upgrade YOLF in the current Python environment.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    update_parser.add_argument("--check", action="store_true", help="Check for an update without installing it.")
    update_parser.add_argument("--yes", "-y", action="store_true", help="Install without an interactive confirmation.")
    update_parser.add_argument("--force", "-f", action="store_true", help="Reinstall the latest release even when already current.")
    update_parser.add_argument("--json", action="store_true", help="Print the update status as JSON.")

    # Command: serve (Modality 3 & Docker Container Entrypoint)
    serve_parser = subparsers.add_parser(
        "serve",
        parents=[sub_common],
        help="Launch local HTTP REST inference endpoint.",
        description="""
Launch the HTTP REST inference server (Modalities 2 & 3).
Server startup arguments establish baseline defaults; per-request API arguments
override them with strict precedence.

Endpoints:
  POST /predict        - Run inference on an uploaded image
  POST /predict_yolf   - Force Base YOLF preset
  POST /predict_yolf_s - Force Small-Object preset
  POST /predict_yolf_a - Force Aggressive Refinement preset
  GET  /health         - Liveness/readiness probe
  GET  /info           - Telemetry, diagnostics, and server defaults
  GET  /metrics        - Prometheus-compatible request counters
""",
        epilog="""
Examples:
  yolf serve --model yolo26s.pt --port 5000 --variant base --confidence 0.35
  yolf serve --port 5002 --variant s --model yolo26s.pt --device cuda
  yolf serve --model yolo26s.pt --host 127.0.0.1 --port 8080 --no-zoom
  yolf serve --preset fast --model yolo26s.pt
""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    serve_parser.add_argument("--port", "-p", type=int, default=_env_int("YOLF_SERVER_PORT", 5000), help="Server port to listen on. Default: $YOLF_SERVER_PORT or 5000")
    serve_parser.add_argument("--host", default=os.environ.get("YOLF_SERVER_HOST") or os.environ.get("YOLF_HOST") or "0.0.0.0", help="Bind IP address for incoming requests. Default: $YOLF_SERVER_HOST or 0.0.0.0")
    serve_parser.add_argument("--variant", "-V", choices=["base", "a", "s"], default=os.environ.get("YOLF_VARIANT", "base"), help="Default server pipeline preset: 'base', 'a', or 's'. Default: $YOLF_VARIANT or base")
    serve_parser.add_argument("--model", "-m", default=os.environ.get("YOLF_MODEL"), help="Required. Model checkpoint path, name, or HF ID. Resolved against YOLF_WEIGHTS_DIR if mounted. May also be set with $YOLF_MODEL.")
    _add_device_argument(serve_parser)
    _add_backend_arguments(serve_parser)
    serve_parser.add_argument("--api-key", default=os.environ.get("YOLF_SERVER_API_KEY") or os.environ.get("YOLF_API_KEY"), help="Require this bearer token on all non-health endpoints. Default: $YOLF_SERVER_API_KEY")
    serve_parser.add_argument("--rate-limit", type=int, default=None, help="Requests per minute per client; 0 disables. Default: $YOLF_SERVER_RATE_LIMIT or 120")
    serve_parser.add_argument("--max-upload-bytes", type=int, default=None, help="Maximum HTTP request-body size. Default: $YOLF_MAX_UPLOAD_BYTES or 32 MiB")
    serve_parser.add_argument("--max-image-pixels", type=int, default=None, help="Maximum decoded image pixels. Default: $YOLF_MAX_IMAGE_PIXELS or 100 MP")
    serve_parser.add_argument("--allow-local-paths", action="store_true", default=None, help="Allow JSON 'image_path' inputs (restrict with --input-dir)")
    serve_parser.add_argument("--allow-remote-images", action="store_true", default=None, help="Allow JSON 'image_url' inputs after SSRF screening")
    serve_parser.add_argument("--input-dir", default=None, help="Root directory local image paths must stay beneath")
    serve_parser.add_argument("--allowed-hosts", default=None, help="Comma-separated allowlist of remote image hostnames")
    add_hyperparameter_args(serve_parser)

    # Command: docs (Documentation Redirection)
    docs_parser = subparsers.add_parser(
        "docs",
        help="Open official documentation in browser or print URL.",
        description="""
Open the official YOLF online documentation website in your default browser,
or print the URL directly to the terminal.
""",
        epilog="""
Available Topics:
  quickstart      - 5-minute setup and walkthrough
  api             - Python API reference (classes, methods, normalizers)
  cli             - Command-line interface usage and flags
  cheatsheet      - Quick reference cheatsheet
  hardware        - Multi-GPU and hardware acceleration guide
  edge            - Jetson, OpenVINO, ONNX Runtime, TensorRT, RKNN
  updating        - Update checks and pip upgrades
  errors          - Error codes, troubleshooting, and exceptions
  architecture    - Functional pipeline architecture overview
  variants        - Base, A, and S variant guide
  custom_models   - Custom model integration guide
  runtime         - Supported and preview runtimes

Examples:
  yolf docs
  yolf docs api
  yolf docs cli --url
  yolf docs hardware
""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    docs_parser.add_argument("topic", nargs="?", default=None, choices=list(DOCS_TOPICS.keys()), help="Documentation topic to navigate to.")
    docs_parser.add_argument("--url", "-u", action="store_true", help="Print documentation URL only without opening a browser.")

    return parser


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    argv = list(argv)

    # The primary help is a small Rich navigation page, not argparse's full
    # flag dump.  Per-command ``--help`` remains detailed and stable.
    if not argv:
        from yolf.cli_ui import run_navigation

        return run_navigation()
    if argv[0] in ("--help", "-h"):
        from yolf.cli_ui import render_overview

        render_overview()
        return 0
    if argv[0] == "help":
        from yolf.cli_ui import render_help

        render_help(argv[1] if len(argv) > 1 else None)
        return 0
    if argv[0] in ("--update", "--upgrade"):
        argv[0] = "update"

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "update":
        return _run_update(args)

    if getattr(args, "quiet", False):
        import logging

        from yolf.common.logger import set_log_level

        set_log_level(logging.ERROR)

    if args.version or args.command == "version":
        print(f"yolf {__version__}")
        return 0

    # Documentation redirection via --docs flag or docs subcommand
    if args.docs is not None or args.command == "docs":
        topic = args.docs if (args.docs is not None and args.docs != "") else getattr(args, "topic", None)
        print_only = getattr(args, "url", False)
        target_url = open_docs_url(topic=topic, print_only=print_only)
        if print_only:
            print(target_url)
        else:
            print(f"Opening YOLF Documentation: {target_url}")
        return 0

    if args.env or args.command == "env":
        _print_env(as_json=getattr(args, "json", False))
        return 0

    try:
        if args.command in ("predict", "serve") and not (
            getattr(args, "model", None) or ""
        ).strip():
            raise ConfigurationError(
                "A model is required for this command.",
                code="MODEL_REQUIRED",
                remediation=(
                    "Pass --model with a checkpoint path, a supported model "
                    "identifier, or set YOLF_MODEL."
                ),
            )
        if args.command == "predict":
            detect, validate_config = _load_detect()
            hyperparams = extract_hyperparameters(args)
            validate_config(hyperparams, variant=args.variant)
            source = args.source
            if (
                isinstance(source, str)
                and not source.startswith(("http://", "https://", "data:"))
                and not os.path.exists(source)
            ):
                from yolf.errors import InvalidImageError

                raise InvalidImageError(
                    f"Image file not found: {source}",
                    code="IMAGE_FILE_NOT_FOUND",
                    details={"path": source},
                    remediation="Check the path or pass an http(s) URL / base64-encoded image.",
                )
            # In JSON mode keep stdout reserved for the envelope.  Detector
            # backends (notably Ultralytics asset downloaders) write progress
            # bars to stdout, which would otherwise corrupt machine output.
            json_stdout = sys.stdout if args.json else None
            redirect = (
                contextlib.redirect_stdout(sys.stderr)
                if args.json
                else contextlib.nullcontext()
            )
            with redirect:
                res = detect(
                    source=source,
                    model=args.model,
                    variant=args.variant,
                    device=args.device,
                    backend=args.backend,
                    provider=args.provider,
                    **hyperparams,
                )
                if args.output:
                    res.save(args.output)
            if args.output and not args.quiet and not args.json:
                print(f"Saved annotated image: {args.output}")

            if args.json:
                print(json.dumps(_build_json_payload(res, args), indent=2), file=json_stdout)
            elif not args.quiet:
                print(res.summary())
                _print_detection_preview(res)
            return 0

        if args.command == "serve":
            run_server = _load_server()
            hyperparams = extract_hyperparameters(args)
            allowed_hosts = None
            if getattr(args, "allowed_hosts", None):
                allowed_hosts = [
                    host.strip()
                    for host in str(args.allowed_hosts).split(",")
                    if host.strip()
                ]
            run_server(
                host=args.host,
                port=args.port,
                variant=args.variant,
                model=args.model,
                device=args.device,
                backend=args.backend,
                provider=args.provider,
                api_key=getattr(args, "api_key", None),
                rate_limit=getattr(args, "rate_limit", None),
                max_upload_bytes=getattr(args, "max_upload_bytes", None),
                max_image_pixels=getattr(args, "max_image_pixels", None),
                allow_local_paths=getattr(args, "allow_local_paths", None),
                allow_remote_images=getattr(args, "allow_remote_images", None),
                input_dir=getattr(args, "input_dir", None),
                allowed_hosts=allowed_hosts,
                **hyperparams,
            )
            return 0

        parser.print_help()
        return 0

    except YOLFError as err:
        sys.stderr.write(f"\n[ERROR] {err.__class__.__name__} ({err.code}):\n  {err.message}\n")
        if err.remediation:
            sys.stderr.write(f"  Remediation: {err.remediation}\n")
        if getattr(args, "debug", False):
            import traceback

            traceback.print_exc()
        return 2 if isinstance(err, ConfigurationError) else 1
    except KeyboardInterrupt:
        sys.stderr.write("\nExecution cancelled by user.\n")
        return 130
    except Exception as err:
        sys.stderr.write(f"\n[CRITICAL ERROR] {err}\n")
        if getattr(args, "debug", False):
            import traceback

            traceback.print_exc()
        else:
            sys.stderr.write("  Run with --debug to display full stack traceback.\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
