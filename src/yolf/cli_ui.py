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

"""Rich-powered CLI navigation and concise help pages.

The command surface stays argparse-based for scriptability.  This module only
owns presentation: a small overview for ``yolf``/``yolf --help`` and detailed
topic pages for ``yolf help <topic>``.
"""

from __future__ import annotations

import os
import sys
from typing import Optional

from rich.console import Console
from rich.markup import escape
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

from yolf import __version__

if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError, ValueError):
            pass

console = Console(highlight=False)

_DOCS = "https://auraflaa.github.io/yolf"
_ISSUES = "https://github.com/auraflaa/yolf/issues"
_ACCENT = "bold cyan"
_OK = "bold green"
_DIM = "dim"


def _interactive() -> bool:
    if os.environ.get("YOLF_NO_TUI", "").strip().lower() in ("1", "true", "yes", "on"):
        return False
    try:
        return bool(sys.stdin.isatty() and sys.stdout.isatty())
    except Exception:
        return False


def _show_update_notice() -> None:
    if os.environ.get("YOLF_UPDATE_CHECK", "").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return
    try:
        from yolf.updater import check_for_updates

        info = check_for_updates(timeout=1.0)
    except Exception:
        return
    if info and info.update_available:
        console.print(
            f"[yellow]Update available[/]  v{info.current_version} -> "
            f"[bold]v{info.latest_version}[/]  "
            f"[dim]run[/] [bold]yolf update[/]"
        )


def _title(title: str, subtitle: Optional[str] = None) -> None:
    console.print()
    console.print(Text(title, style=_ACCENT))
    if subtitle:
        console.print(Text(subtitle, style="white"))
    console.print(Text("-" * min(console.width, 72), style="dim"))


def render_overview(show_update: bool = False) -> None:
    """Render the minimal primary navigation page."""
    console.print()
    console.print(
        Text("YOLF", style=_ACCENT),
        Text(f"  v{__version__}", style=_DIM),
    )
    console.print(
        Text(
            "Focused detection for high-resolution imagery.",
            style="white",
        )
    )
    console.print()

    start = Table.grid(padding=(0, 2))
    start.add_column(style=_ACCENT, no_wrap=True)
    start.add_column(style="white")
    start.add_row("yolf predict --model yolo26s.pt IMAGE", "detect and annotate an image")
    start.add_row("yolf serve --model yolo26s.pt --host 127.0.0.1", "start the REST API server")
    start.add_row("yolf env", "inspect hardware and edge runtimes")
    start.add_row("yolf update", "check for a newer release")
    console.print(Text("START", style="bold"))
    console.print(start)

    console.print()
    explore = Table.grid(padding=(0, 2))
    explore.add_column(style="bold", no_wrap=True, width=3)
    explore.add_column(style="white", no_wrap=True)
    explore.add_column(style=_DIM)
    explore.add_row("1", "Quick start", "install, run, and serve")
    explore.add_row("2", "Detect", "models, devices, and examples")
    explore.add_row("3", "Serve", "REST endpoints and server flags")
    explore.add_row("4", "Hardware & runtimes", "CUDA, XPU, OpenVINO, ONNX, TensorRT, RKNN")
    explore.add_row("5", "Update", "check or install a new release")
    explore.add_row("d", "Detailed help", "all topics")
    console.print(Text("EXPLORE", style="bold"))
    console.print(explore)

    console.print()
    console.print(
        "[dim]Run[/] [bold]yolf help <topic>[/] [dim]for details, or[/] "
        "[bold]yolf <command> --help[/] [dim]for every flag.[/]"
    )
    console.print(
        "[dim]Global flags:[/] --debug, --quiet, --env, --docs, --version"
    )
    console.print(f"[dim]Docs[/]   {_DOCS}")
    console.print(f"[dim]Issues[/] {_ISSUES}")
    if show_update:
        console.print()
        _show_update_notice()
    console.print()


def _quickstart() -> None:
    _title("Quick start", "The shortest path from install to inference.")
    console.print("[bold]1. Install[/]")
    console.print(
        "   [cyan]" + escape('pip install "yolf[detect]"') + "[/]"
    )
    console.print("[bold]2. Detect[/]")
    console.print("   [cyan]yolf predict --model yolo26s.pt aerial.jpg --output annotated.jpg[/]")
    console.print("[bold]3. Inspect[/]")
    console.print("   [cyan]yolf env[/]")
    console.print("[bold]4. Serve[/]")
    console.print("   [cyan]yolf serve --model yolo26s.pt --host 127.0.0.1 --port 5000[/]")
    console.print("[bold]5. Stay current[/]")
    console.print("   [cyan]yolf update --check[/]")
    console.print()
    console.print("[dim]Python API:[/] [cyan]yolf help detect[/]")
    console.print("[dim]REST details:[/] [cyan]yolf help serve[/]")


def _detect() -> None:
    _title("Detect", "Adaptive tiling, zoom refinement, and Centrality NMS.")
    console.print("[bold]Examples[/]")
    console.print("   [cyan]yolf predict --model yolo26s.pt aerial.jpg --output annotated.jpg[/]")
    console.print("   [cyan]yolf predict --model yolo26s.pt aerial.jpg --json[/]")
    console.print("   [cyan]yolf predict --model yolo26s.pt aerial.tif --variant s --device cuda[/]")
    console.print("   [cyan]yolf predict --model yolo26s.pt aerial.jpg --backend onnxruntime --provider cuda[/]")
    console.print()
    console.print("[bold]Inputs[/]")
    console.print("   JPEG, PNG, BMP, TIFF, WebP; file paths, URLs, and data URIs.")
    console.print("[bold]Models[/]")
    console.print("   Formats: .pt, .onnx, .engine, OpenVINO IR, .rknn")
    console.print(
        "   Sources: Ultralytics, Torchvision, Hugging Face, and callables"
    )
    console.print("[bold]Key flags[/]")
    flags = Table.grid(padding=(0, 2))
    flags.add_column(style=_ACCENT, no_wrap=True)
    flags.add_column(style="white")
    flags.add_row("--variant base|a|s", "balanced, aggressive, or small-object preset")
    flags.add_row("--device", "cuda, xpu, mps, openvino, intel:gpu, intel:cpu, cpu")
    flags.add_row("--backend", "auto, onnxruntime, tensorrt, openvino, rknn")
    flags.add_row("--provider", "ONNX Runtime provider such as cuda or openvino")
    flags.add_row("--json", "one machine-readable envelope")
    console.print(flags)
    console.print()
    console.print("[dim]Every flag:[/] [cyan]yolf predict --model yolo26s.pt --help[/]")


def _serve() -> None:
    _title("Serve", "The same YOLF pipeline behind a small Flask API.")
    console.print("[bold]Start[/]")
    console.print("   [cyan]yolf serve --model yolo26s.pt --host 127.0.0.1 --port 5000 --variant base[/]")
    console.print("   [cyan]yolf serve --model yolo26s.pt --host 127.0.0.1 --port 5002 --variant s[/]")
    console.print()
    console.print("[bold]Endpoints[/]")
    endpoints = Table.grid(padding=(0, 2))
    endpoints.add_column(style=_ACCENT, no_wrap=True)
    endpoints.add_column(style="white")
    endpoints.add_row("POST /predict", "run inference on an uploaded image")
    endpoints.add_row("POST /predict_yolf", "force the base preset")
    endpoints.add_row("POST /predict_yolf_a", "force the aggressive preset")
    endpoints.add_row("POST /predict_yolf_s", "force the small-object preset")
    endpoints.add_row("GET /health", "liveness and readiness")
    endpoints.add_row("GET /info", "model, device, backend, and defaults")
    endpoints.add_row("GET /metrics", "Prometheus-compatible counters")
    console.print(endpoints)
    console.print()
    console.print(
        "[dim]Security flags:[/] --api-key, --rate-limit, --max-upload-bytes, "
        "--allow-local-paths, --allow-remote-images."
    )
    console.print("[dim]Every flag:[/] [cyan]yolf serve --model yolo26s.pt --help[/]")


def _runtime() -> None:
    _title("Hardware & runtimes", "YOLF keeps tiling and GNMS independent of the runtime.")
    table = Table(box=None, show_header=False, padding=(0, 2))
    table.add_column(style=_ACCENT, no_wrap=True)
    table.add_column(style="white")
    table.add_column(style="white")
    table.add_row(
        Text("Runtime", style="bold"),
        Text("Model", style="bold"),
        Text("Selection", style="bold"),
    )
    table.add_row("Ultralytics / PyTorch", ".pt", "backend=auto or ultralytics")
    table.add_row("ONNX Runtime", ".onnx / .ort", "backend=onnxruntime, provider=...")
    table.add_row("TensorRT", ".engine / .plan", "backend=tensorrt, device=cuda")
    table.add_row("OpenVINO", "IR directory", "backend=openvino, device=intel:gpu")
    table.add_row("Rockchip RKNN", ".rknn", "backend=rknn")
    console.print(table)
    console.print("[bold]ONNX Runtime providers[/]")
    console.print(
        "   cpu, cuda, tensorrt, openvino, dml, coreml, qnn, rocm"
    )
    console.print()
    console.print("[dim]Inspect this machine:[/] [cyan]yolf env[/]")
    console.print("[dim]Edge guide:[/] " + _DOCS + "/guide/edge-deployment/")


def _update() -> None:
    _title("Update", "Check PyPI and upgrade only the current Python environment.")
    console.print("   [cyan]yolf update --check[/]   check without installing")
    console.print("   [cyan]yolf update[/]           check, confirm, and install")
    console.print("   [cyan]yolf update --yes[/]     non-interactive install")
    console.print("   [cyan]yolf update --force[/]   reinstall the latest release")
    console.print("   [cyan]yolf update --json[/]    machine-readable status")
    console.print()
    console.print(
        "[dim]Update checks are cached for 24 hours. Set[/] "
        "[cyan]YOLF_UPDATE_CHECK=0[/] [dim]to disable the notice.[/]"
    )
    console.print(
        "[dim]Editable checkouts, pipx, and uv tool environments are never "
        "modified; the command prints the manager-specific update steps.[/]"
    )


def _release() -> None:
    _title("Release (maintainers)", "Manual releases; the tag identifies the source.")
    console.print("   [cyan]python scripts/release.py status[/]")
    console.print("   [cyan]python scripts/release.py check 0.1.0[/]")
    console.print("   [cyan]python scripts/release.py tag 0.1.0 --push[/]")
    console.print("   [cyan]python scripts/release.py docker 0.1.0[/]")
    console.print()
    console.print(
        "   A [bold]vX.Y.Z[/bold] tag identifies the source; it does not publish "
        "by itself. Run the Release workflow on demand from that tag. Use "
        "Actions -> Release -> Run workflow for a dry run, PyPI only, "
        "TestPyPI, Docker only, or both. Docker publication is opt-in with the "
        "manual [cyan]publish_docker[/] input."
    )
    console.print("[dim]Full guide:[/] " + _DOCS + "/releasing/")


def _troubleshooting() -> None:
    _title("Troubleshooting", "Start with the environment, then the error code.")
    console.print("   [cyan]yolf env[/]                    hardware and runtime availability")
    console.print("   [cyan]yolf update --check[/]        installed vs latest release")
    console.print("   [cyan]yolf predict --model yolo26s.pt IMAGE --debug[/] full traceback")
    console.print()
    console.print("[dim]Error guide:[/] " + _DOCS + "/errors/")
    console.print("[dim]Fixes:[/] " + _DOCS + "/troubleshooting/")


def _docs() -> None:
    _title("Documentation", "Open a topic in the browser or print its URL.")
    console.print("   [cyan]yolf docs[/]              open the documentation home")
    console.print("   [cyan]yolf docs api[/]          Python API reference")
    console.print("   [cyan]yolf docs cli[/]          CLI reference")
    console.print("   [cyan]yolf docs hardware[/]     hardware matrix")
    console.print("   [cyan]yolf docs variants[/]    variant guide")
    console.print("   [cyan]yolf docs TOPIC --url[/]  print the URL only")
    console.print()
    console.print("[dim]Topics:[/] quickstart, api, cli, cheatsheet, installation, "
                  "architecture, variants, custom_models, hardware, edge, runtime, "
                  "updating, errors, troubleshooting, faq")


def _all_topics() -> None:
    for renderer in (
        _quickstart,
        _detect,
        _serve,
        _runtime,
        _update,
        _release,
        _troubleshooting,
        _docs,
    ):
        renderer()


_TOPICS = {
    "quickstart": _quickstart,
    "start": _quickstart,
    "detect": _detect,
    "predict": _detect,
    "serve": _serve,
    "server": _serve,
    "runtime": _runtime,
    "hardware": _runtime,
    "backends": _runtime,
    "update": _update,
    "upgrade": _update,
    "release": _release,
    "releasing": _release,
    "troubleshooting": _troubleshooting,
    "errors": _troubleshooting,
    "docs": _docs,
    "documentation": _docs,
}


def render_help(topic: Optional[str] = None) -> None:
    """Render the overview, one topic, or every topic."""
    if not topic:
        render_overview()
        return
    clean = str(topic).strip().lower()
    if clean in ("--help", "-h"):
        render_overview()
        return
    if clean in ("all", "--all", "details", "detail", "full"):
        _all_topics()
        return
    renderer = _TOPICS.get(clean)
    if renderer is None:
        console.print(f"\n[yellow]Unknown help topic:[/] {topic}")
        console.print(
            "[dim]Available topics:[/] quickstart, detect, serve, runtime, "
            "update, release, troubleshooting, docs, all"
        )
        console.print("[dim]Try[/] [bold]yolf help[/] [dim]for the overview.[/]\n")
        return
    renderer()


def run_navigation() -> int:
    """Run the small primary menu when attached to a terminal."""
    if not _interactive():
        render_overview()
        return 0

    render_overview(show_update=True)
    choices = {
        "1": _quickstart,
        "2": _detect,
        "3": _serve,
        "4": _runtime,
        "5": _update,
        "d": _all_topics,
    }
    while True:
        try:
            choice = Prompt.ask(
                "[bold]Select[/]",
                choices=list(choices) + ["q"],
                default="1",
                show_choices=False,
            )
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Closed.[/]\n")
            return 0
        if choice == "q":
            console.print("[dim]Closed.[/]\n")
            return 0
        renderer = choices.get(choice)
        if renderer is not None:
            renderer()
            try:
                input("\nPress Enter to return to the menu.")
            except (EOFError, KeyboardInterrupt):
                return 0
