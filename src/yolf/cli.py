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
import json
import os
import sys

from yolf._version import __version__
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
    "yolf_s": f"{DOCS_BASE_URL}yolf_s_spec/",
    "hardware": f"{DOCS_BASE_URL}guide/hardware/",
    "errors": f"{DOCS_BASE_URL}errors/",
    "troubleshooting": f"{DOCS_BASE_URL}troubleshooting/",
    "faq": f"{DOCS_BASE_URL}faq/",
    "benchmarking": f"{DOCS_BASE_URL}benchmarking/",
    "contributing": f"{DOCS_BASE_URL}contributing/",
    "conduct": f"{DOCS_BASE_URL}code_of_conduct/",
    "security": f"{DOCS_BASE_URL}security/",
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


def build_parser() -> argparse.ArgumentParser:
    """Build the full argparse parser (import-light)."""
    parser = argparse.ArgumentParser(
        prog="yolf",
        description=f"""
================================================================================
  YOLF: You Look Only Focused (v{__version__})
  Training-free adaptive small-object detection for high-resolution imagery.
================================================================================

Supported Model Backends:
  * Ultralytics YOLO (v5, v8, v9, v10, 11, World) & RT-DETR Transformers
  * Torchvision Detection (Faster R-CNN, RetinaNet, SSD, FCOS)
  * Hugging Face Transformers (DETR, Deformable DETR, YOLOS)
  * Generic PyTorch nn.Module object detectors & user callables

Supported Hardware Accelerators:
  * NVIDIA GPU (cuda, cuda:0) via PyTorch CUDA
  * Apple Silicon Metal (mps) via Metal Performance Shaders
  * Intel Arc & Data Center GPU (xpu, intel:gpu) via IPEX
  * Intel OpenVINO GPU/CPU (intel:cpu)
  * Universal CPU Fallback (cpu)

Operational Variants:
  * 'base' - Standard multi-scale balanced pipeline (default)
  * 'a'    - Aggressive refinement for dense clusters & crowded scenes
  * 's'    - Small-object aerial & satellite domain preset (static-first)
""",
        epilog=f"""
Online Documentation & Resources:
  Official Documentation: {DOCS_BASE_URL}
  CLI Command Guide:      {DOCS_BASE_URL}cli/
  Python API Reference:   {DOCS_BASE_URL}api/
  Hardware Acceleration:  {DOCS_BASE_URL}guide/hardware/
  GitHub Repository:      https://github.com/auraflaa/yolf
  Bug Reports & Issues:   https://github.com/auraflaa/yolf/issues

Quick Examples:
  yolf predict aerial.jpg --output annotated.jpg
  yolf predict aerial.jpg --variant s --model torchvision:fasterrcnn_resnet50_fpn --device cuda
  yolf serve --port 5000 --variant base --confidence 0.35 --device cuda
  yolf env
  yolf docs api
""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", "-v", action="store_true", help="Show YOLF version and exit.")
    parser.add_argument("--env", action="store_true", help="Print execution hardware and GPU accelerator diagnostics.")
    parser.add_argument(
        "--docs",
        nargs="?",
        const="",
        default=None,
        metavar="TOPIC",
        help=f"Open or display official documentation ({DOCS_BASE_URL}). Optional topics: api, cli, quickstart, hardware, errors, architecture, contributing.",
    )
    parser.add_argument("--debug", action="store_true", help="Enable verbose tracebacks on errors.")

    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Command: predict (Modality 1 CLI)
    pred_parser = subparsers.add_parser(
        "predict",
        help="Run adaptive object detection on an image.",
        description="""
Execute training-free adaptive small-object detection on high-resolution images.
Automatically partitions image into optimal coverage tiles, zooms into high-uncertainty
regions, and merges detections using Centrality NMS fusion.
""",
        epilog="""
Examples:
  yolf predict aerial.jpg --output output.jpg
  yolf predict aerial.jpg --json
  yolf predict image.tif --variant s --grid-size 800 --confidence 0.2
  yolf predict scene.jpg --model torchvision:fasterrcnn_resnet50_fpn --device cuda
""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    pred_parser.add_argument("source", help="Path to input image file (JPEG, PNG, BMP, TIFF, WebP).")
    pred_parser.add_argument("--model", "-m", default="yolov8x.pt", help="Model weights checkpoint path, name, or identifier. Supports Ultralytics (e.g. yolov8x.pt), Torchvision (e.g. torchvision:fasterrcnn_resnet50_fpn), or Hugging Face ID (e.g. facebook/detr-resnet-50). Default: yolov8x.pt")
    pred_parser.add_argument("--variant", "-V", choices=["base", "a", "s"], default="base", help="YOLF pipeline preset: 'base' (standard balanced), 'a' (aggressive refinement for dense clusters), or 's' (small-object aerial preset). Default: base")
    pred_parser.add_argument("--device", "-d", default=None, help="Execution device target: 'cuda' (NVIDIA GPU), 'mps' (Apple Silicon), 'xpu' (Intel Arc/GPU), 'intel:gpu' (OpenVINO), or 'cpu'. Default: auto-detect")
    pred_parser.add_argument("--output", "-o", default=None, help="Filepath to save annotated detection image.")
    pred_parser.add_argument("--json", action="store_true", help="Print detection results and telemetry as formatted JSON.")
    add_hyperparameter_args(pred_parser)

    # Command: env
    env_parser = subparsers.add_parser(
        "env",
        help="Print GPU and execution environment diagnostics.",
        description="Inspect host system, PyTorch runtime, and hardware accelerator device compatibility (CUDA, MPS, XPU, OpenVINO, CPU).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    env_parser.add_argument("--json", action="store_true", help="Output diagnostics in JSON format.")

    # Command: serve (Modality 3 & Docker Container Entrypoint)
    serve_parser = subparsers.add_parser(
        "serve",
        help="Launch local HTTP REST inference endpoint.",
        description="""
Launch standalone HTTP REST inference server (Modalities 2 & 3).
Server startup arguments establish baseline default settings. Incoming per-request
API arguments (query parameters, form fields, JSON body) dynamically override
server defaults with strict precedence (priority on what comes last).

Endpoints:
  POST /predict        - Run inference on uploaded image
  POST /predict_yolf   - Force Base YOLF preset
  POST /predict_yolf_s - Force Small-Object preset
  POST /predict_yolf_a - Force Aggressive Refinement preset
  GET  /health         - Liveness/readiness probe
  GET  /info           - Telemetry, diagnostics, and server defaults
  GET  /metrics        - Prometheus-compatible request counters
""",
        epilog="""
Examples:
  yolf serve --port 5000 --variant base --confidence 0.35
  yolf serve --port 5002 --variant s --model yolov8n.pt --device cuda
  yolf serve --host 127.0.0.1 --port 8080 --no-zoom
  yolf serve --preset campaign_v3 --model yolov8x.pt
""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    serve_parser.add_argument("--port", "-p", type=int, default=_env_int("YOLF_SERVER_PORT", 5000), help="Server port to listen on. Default: $YOLF_SERVER_PORT or 5000")
    serve_parser.add_argument("--host", default=os.environ.get("YOLF_SERVER_HOST") or os.environ.get("YOLF_HOST") or "0.0.0.0", help="Bind IP address for incoming requests. Default: $YOLF_SERVER_HOST or 0.0.0.0")
    serve_parser.add_argument("--variant", "-V", choices=["base", "a", "s"], default=os.environ.get("YOLF_VARIANT", "base"), help="Default server pipeline preset: 'base', 'a', or 's'. Default: $YOLF_VARIANT or base")
    serve_parser.add_argument("--model", "-m", default=os.environ.get("YOLF_MODEL", "yolov8x.pt"), help="Model checkpoint path, name, or HF ID. Resolved against YOLF_WEIGHTS_DIR if mounted. Default: $YOLF_MODEL or yolov8x.pt")
    serve_parser.add_argument("--device", "-d", default=None, help="Execution device: 'cuda', 'mps', 'xpu', 'cpu'. Default: auto-detect")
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
  errors          - Error codes, troubleshooting, and exceptions
  architecture    - Functional pipeline architecture overview
  yolf_s          - Small-object preset guide
  benchmarking    - Benchmark protocol, datasets, and caveats
  contributing    - Open-source developer contribution guidelines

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

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.version:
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
            res = detect(
                source=source,
                model=args.model,
                variant=args.variant,
                device=args.device,
                **hyperparams,
            )
            if args.output:
                res.save(args.output)
                print(f"Saved annotated detection image to: {args.output}")

            if args.json:
                print(json.dumps(res.to_dict(), indent=2))
            else:
                print(res.summary())
                preview_count = min(len(res), 10)
                if preview_count > 0:
                    print(f"Detections preview (showing {preview_count} of {len(res)}):")
                    for i in range(preview_count):
                        det = res[i]
                        print(f"  [{i + 1}] {det['label']} (conf: {det['score']:.2f}, area: {det.get('area', 0):.0f}px²) at {det['box']}")
                    if len(res) > preview_count:
                        print(f"  ... and {len(res) - preview_count} more detections.")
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
