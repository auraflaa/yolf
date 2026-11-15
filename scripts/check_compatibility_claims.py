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

"""Verify the compatibility claims made by README.md and pyproject.toml.

This script is intentionally lightweight enough for the core-only CI job.  It
checks the machine-readable claims that are easy to let drift:

* minimum Python version and classifiers;
* documented optional extras;
* public Python API names;
* CLI command names;
* documented backend/provider aliases;
* package data shipped in all three distributions;
* documented REST endpoints when Flask and the detection stack are installed.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import re
import sys
from pathlib import Path
from typing import Iterable, List
from urllib.parse import unquote, urlparse

try:
    import tomllib
except ImportError:  # pragma: no cover - the compatibility CI job uses 3.11+
    tomllib = None

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
PYPROJECT = ROOT / "pyproject.toml"
DOCS_DIR = ROOT / "docs-src"
SITE_URL = "https://auraflaa.github.io/yolf/"
EXCLUDED_DOC_PAGES = {
    "benchmarking.md",
    "code_of_conduct.md",
    "contributing.md",
    "guide/adapting-detectors.md",
    "releasing.md",
    "security.md",
    "yolf_s_spec.md",
}
DOC_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
DOC_REF_RE = re.compile(r"^\s*\[[^\]]+\]:\s*(\S+)", re.MULTILINE)
SITE_LINK_RE = re.compile(r"https://auraflaa\.github\.io/yolf/([^\s)\"'<>#]*)")

DOCUMENTED_EXTRAS = (
    "detect",
    "server",
    "hf",
    "onnx",
    "openvino",
    "directml",
)
DOCUMENTED_CLI = ("predict", "serve", "env", "docs", "update", "help")
DOCUMENTED_API = (
    "YOLF",
    "YOLFA",
    "YOLFS",
    "DetectionResult",
    "detect",
    "predict",
)
DOCUMENTED_BACKENDS = (
    "auto",
    "ultralytics",
    "onnxruntime",
    "tensorrt",
    "openvino",
    "rknn",
    "coreml",
    "directml",
    "qnn",
)
DOCUMENTED_PROVIDERS = (
    "cpu",
    "cuda",
    "tensorrt",
    "openvino",
    "dml",
    "coreml",
    "qnn",
    "rocm",
)
DOCUMENTED_DEVICES = (
    "cuda",
    "cuda:0",
    "rocm",
    "hip",
    "amd",
    "mps",
    "xpu",
    "xpu:0",
    "openvino",
    "intel:gpu",
    "intel:cpu",
    "dml",
    "directml",
    "qualcomm",
    "adreno",
    "privateuseone:0",
    "cpu",
)
DOCUMENTED_ROUTES = ("/predict", "/health", "/info", "/metrics")

failures: List[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def _read_pyproject() -> dict:
    if tomllib is None:
        raise RuntimeError("Python 3.11+ is required to parse pyproject.toml")
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))


def _check_python_contract(project: dict, readme: str) -> None:
    requires = str(project.get("requires-python", ""))
    check(">=3.9" in requires, f"requires-python does not promise 3.9+: {requires!r}")
    check(
        re.search(r"python[- ]3\.9\+", readme, re.IGNORECASE) is not None,
        "README does not advertise Python 3.9+",
    )
    for minor in ("3.9", "3.10", "3.11", "3.12", "3.13"):
        classifier = f"Programming Language :: Python :: {minor}"
        check(
            classifier in project.get("classifiers", []),
            f"missing pyproject classifier: {classifier}",
        )


def _check_extras(project: dict, readme: str) -> None:
    extras = project.get("optional-dependencies", {})
    for extra in DOCUMENTED_EXTRAS:
        check(extra in extras, f"pyproject is missing documented extra: {extra}")
        # Extras may be shown alone or combined: ``yolf[detect,server]``.
        documented = re.search(
            rf"yolf\[[^\]]*\b{re.escape(extra)}\b[^\]]*\]", readme
        )
        check(
            documented is not None,
            f"README does not show install command for extra: {extra}",
        )


def _check_public_api() -> None:
    import yolf

    exported = set(dir(yolf))
    for name in DOCUMENTED_API:
        check(
            name in exported,
            f"documented public API name is missing: {name}",
        )
    check(bool(getattr(yolf, "__version__", "")), "yolf.__version__ is empty")
    check(
        bool(getattr(yolf, "DOCS_URL", "")),
        "yolf.DOCS_URL is missing",
    )


def _check_cli() -> None:
    from yolf.cli import build_parser, main

    parser = build_parser()
    actions = [
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    ]
    check(bool(actions), "CLI parser has no subcommands")
    choices = set(actions[0].choices) if actions else set()
    for command in DOCUMENTED_CLI:
        # ``yolf help`` is dispatched before argparse (like ``--help``), so it
        # is intentionally not a subparser.
        check(
            command in choices or command == "help",
            f"documented CLI command is missing: {command}",
        )

    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        code = main(["--version"])
    check(code == 0, "`yolf --version` did not exit successfully")
    check("yolf" in output.getvalue().lower(), "`yolf --version` printed no version")


def _check_backends_and_providers() -> None:
    from yolf.common.backends import (
        BACKEND_ALIASES,
        ORT_PROVIDER_ALIASES,
    )

    for backend in DOCUMENTED_BACKENDS:
        check(
            backend in BACKEND_ALIASES,
            f"documented backend alias is missing: {backend}",
        )
    for provider in DOCUMENTED_PROVIDERS:
        check(
            provider in ORT_PROVIDER_ALIASES,
            f"documented ONNX Runtime provider alias is missing: {provider}",
        )


def _check_devices() -> None:
    from yolf.common.device import (
        DIRECTML_DEVICE_ALIASES,
        OPENVINO_DEVICE_ALIASES,
        ROCM_DEVICE_ALIASES,
    )

    known = (
        set(OPENVINO_DEVICE_ALIASES)
        | set(ROCM_DEVICE_ALIASES)
        | set(DIRECTML_DEVICE_ALIASES)
        | {"cuda", "cuda:0", "mps", "xpu", "xpu:0", "cpu"}
    )
    for device in DOCUMENTED_DEVICES:
        check(
            device in known
            or device.startswith(("cuda:", "xpu:", "privateuseone:")),
            f"documented device string is not recognized: {device}",
        )


def _check_docker_claims(readme: str) -> None:
    for dockerfile in (
        "Dockerfile.cpu",
        "Dockerfile.gpu",
        "Dockerfile.rocm",
        "Dockerfile.openvino",
        "Dockerfile.xpu",
    ):
        check(
            (ROOT / "docker" / dockerfile).is_file(),
            f"documented Dockerfile is missing: {dockerfile}",
        )
    for profile in ("cpu", "gpu", "openvino", "openvino-gpu", "xpu"):
        check(
            f"--profile {profile}" in readme,
            f"README does not document the {profile} Compose profile",
        )


def _docs_target(path: str) -> Path | None:
    clean = unquote(path).strip("/")
    if not clean:
        return DOCS_DIR / "index.md"
    if clean in EXCLUDED_DOC_PAGES:
        return None
    candidate = DOCS_DIR / clean
    if candidate.suffix == ".md":
        return candidate if candidate.is_file() else None
    if candidate.is_dir():
        index = candidate / "index.md"
        return index if index.is_file() else None
    markdown = DOCS_DIR / f"{clean}.md"
    if markdown.is_file():
        return markdown
    return candidate if candidate.is_file() else None


def _check_docs_links() -> None:
    """Ensure published docs never link to an undefined page or asset."""
    for source in sorted(DOCS_DIR.rglob("*.md")):
        relative = source.relative_to(DOCS_DIR).as_posix()
        if relative in EXCLUDED_DOC_PAGES:
            continue
        text = source.read_text(encoding="utf-8")
        for raw in DOC_LINK_RE.findall(text) + DOC_REF_RE.findall(text):
            raw = raw.strip("<>").rstrip(".,;:")
            if not raw or raw.startswith(("#", "mailto:", "tel:", "data:")):
                continue
            if raw.startswith(SITE_URL):
                target_path = raw[len(SITE_URL):].split("#", 1)[0]
                if _docs_target(target_path) is None:
                    check(False, f"{source}: undefined site link -> {raw}")
                continue
            parsed = urlparse(raw)
            if parsed.scheme in {"http", "https", "javascript", "ftp"}:
                continue
            path = unquote(raw.split("#", 1)[0].split("?", 1)[0]).rstrip(".,;:")
            if not path:
                continue
            target = (source.parent / path).resolve()
            if target.is_file():
                continue
            if target.is_dir() and (target / "index.md").is_file():
                continue
            if path.endswith("/") and (target.with_suffix(".md")).is_file():
                continue
            check(False, f"{source}: undefined link -> {raw}")

    for source in (README, DOCS_DIR / "llms.txt", ROOT / "CONTRIBUTING.md"):
        if not source.is_file():
            continue
        text = source.read_text(encoding="utf-8")
        for raw in SITE_LINK_RE.findall(text):
            if _docs_target(raw.rstrip(".,;:)")) is None:
                check(False, f"{source}: undefined site link -> {SITE_URL}{raw}")


def _check_package_data() -> None:
    for package in ("yolf", "yolf_a", "yolf_s"):
        base = ROOT / "src" / package
        check((base / "config.yaml").is_file(), f"{package}/config.yaml missing")
        check((base / "py.typed").is_file(), f"{package}/py.typed missing")
        data_dir = base / "data"
        check(
            data_dir.is_dir() and any(data_dir.glob("*.yaml")),
            f"{package}/data/*.yaml missing",
        )


def _check_server_routes() -> None:
    try:
        from yolf.common.models import MockDetectionModel
        from yolf.server import create_app
    except ImportError:
        print("skip: server/detect extras are not installed")
        return

    app = create_app(
        variant="base",
        model=MockDetectionModel(device="cpu"),
        device="cpu",
        enable_zoom=False,
    )
    routes = {rule.rule for rule in app.url_map.iter_rules()}
    for route in DOCUMENTED_ROUTES:
        check(route in routes, f"documented REST endpoint is missing: {route}")


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Only print failures.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not README.is_file() or not PYPROJECT.is_file():
        print("README.md or pyproject.toml is missing", file=sys.stderr)
        return 2

    readme = README.read_text(encoding="utf-8")
    project = _read_pyproject()["project"]

    _check_python_contract(project, readme)
    _check_extras(project, readme)
    _check_public_api()
    _check_cli()
    _check_backends_and_providers()
    _check_devices()
    _check_docker_claims(readme)
    _check_docs_links()
    _check_package_data()
    _check_server_routes()

    if failures:
        print("Compatibility claim failures:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1

    if not args.quiet:
        print(
            "Compatibility claims verified: Python, extras, API, CLI, "
            "backends/providers, devices, Docker, docs links, package data, "
            "and REST endpoints."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
