#!/usr/bin/env python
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

"""Maintainer release helper for tag-driven YOLF releases.

The package version comes from Git tags through setuptools-scm.  This script
does not publish from a laptop; it prepares and validates the tag used by the
manual Release workflow.  Publication remains an explicit workflow action.

Examples:
    python scripts/release.py status
    python scripts/release.py check 0.1.0
    python scripts/release.py tag 0.1.0 --push
    python scripts/release.py docker 0.1.0
    python scripts/release.py docker 0.1.0 --runtime gpu
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Optional

from packaging.version import InvalidVersion, Version

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = "auraflaa/yolf"
DOCKERFILES = {
    "cpu": "docker/Dockerfile.cpu",
    "gpu": "docker/Dockerfile.gpu",
    "rocm": "docker/Dockerfile.rocm",
    "openvino": "docker/Dockerfile.openvino",
    "xpu": "docker/Dockerfile.xpu",
}


def _run(command: list[str], *, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=capture,
    )


def _git(*args: str, capture: bool = True) -> str:
    result = _run(["git", *args], capture=capture)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"git {' '.join(args)} failed")
    return result.stdout.strip() if capture else ""


def _version(value: str) -> str:
    text = str(value).strip()
    if text.startswith("v"):
        text = text[1:]
    try:
        Version(text)
    except InvalidVersion as exc:
        raise SystemExit(f"Invalid PEP 440 version: {value!r}") from exc
    return text


def _current_scm_version() -> str:
    result = _run([sys.executable, "-m", "setuptools_scm"], capture=True)
    if result.returncode != 0:
        return "unavailable (setuptools-scm not installed)"
    return result.stdout.strip()


def _latest_tag() -> str:
    result = _git("describe", "--tags", "--abbrev=0")
    return result.strip() if result else "none"


def _latest_pypi() -> str:
    try:
        request = urllib.request.Request(
            "https://pypi.org/pypi/yolf/json",
            headers={"User-Agent": "yolf-release-helper"},
        )
        with urllib.request.urlopen(request, timeout=3.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return str(payload.get("info", {}).get("version") or "unpublished")
    except Exception:
        return "unreachable"


def _ensure_clean_main() -> None:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != "main":
        raise SystemExit(f"Release tags must be cut from main (current: {branch}).")
    dirty = _git("status", "--porcelain")
    if dirty:
        raise SystemExit("Working tree is dirty. Commit or stash changes first.")


def _ensure_tag_absent(version: str) -> None:
    tag = f"v{version}"
    result = _run(["git", "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}"], capture=True)
    if result.returncode == 0:
        raise SystemExit(f"Tag {tag} already exists.")


def _check(version: str) -> None:
    version = _version(version)
    _ensure_clean_main()
    _ensure_tag_absent(version)
    print(f"Ready to tag v{version} on main.")


def _tag(version: str, push: bool) -> int:
    version = _version(version)
    _check(version)
    tag = f"v{version}"
    result = _run(["git", "tag", "-a", tag, "-m", f"YOLF {version}"])
    if result.returncode != 0:
        return result.returncode
    print(f"Created {tag}.")
    if push:
        result = _run(["git", "push", "origin", tag])
        if result.returncode != 0:
            return result.returncode
        print(f"Pushed {tag}. Release it on demand: gh workflow run Release --ref {tag}")
    else:
        print(f"Push it with: git push origin {tag}")
    return 0


def _docker(version: str, image: str, runtime: str) -> int:
    version = _version(version)
    dockerfile = DOCKERFILES[runtime]
    tag = f"{image}:{version}-{runtime}"
    command = [
        "docker",
        "build",
        "--build-arg",
        f"YOLF_BUILD_VERSION={version}",
        "-f",
        dockerfile,
        "-t",
        tag,
        ".",
    ]
    print("Building:", " ".join(command))
    result = _run(command)
    if result.returncode == 0:
        print(f"Built {tag}")
    return result.returncode


def _status() -> None:
    print(f"Branch:        {_git('rev-parse', '--abbrev-ref', 'HEAD')}")
    dirty = _git("status", "--porcelain")
    print(f"Working tree:  {'dirty' if dirty else 'clean'}")
    print(f"SCM version:   {_current_scm_version()}")
    try:
        print(f"Latest tag:    {_latest_tag()}")
    except RuntimeError:
        print("Latest tag:    none")
    print(f"Latest PyPI:   {_latest_pypi()}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python scripts/release.py",
        description="Validate tags and build release artifacts locally.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
The tag identifies the source:
  python scripts/release.py tag 0.1.0 --push

Then run the Release workflow on demand from that tag:
  gh workflow run Release --ref v0.1.0 -f pypi_target=pypi -f publish_docker=false -f dry_run=false

The workflow builds and verifies, then publishes the package and/or Docker
independently. CI tests run separately and are not a release dependency.
""",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="Show branch, tree, SCM version, tags, and PyPI.")

    check = sub.add_parser("check", help="Validate a version before tagging.")
    check.add_argument("version")

    tag = sub.add_parser("tag", help="Create (and optionally push) the release tag.")
    tag.add_argument("version")
    tag.add_argument("--push", action="store_true", help="Push the tag to origin.")

    docker = sub.add_parser("docker", help="Build a release image locally.")
    docker.add_argument("version")
    docker.add_argument("--image", default=DEFAULT_IMAGE)
    docker.add_argument(
        "--runtime",
        choices=sorted(DOCKERFILES),
        default="cpu",
        help="Server runtime to build (default: cpu).",
    )

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "status":
            _status()
            return 0
        if args.command == "check":
            _check(args.version)
            return 0
        if args.command == "tag":
            return _tag(args.version, args.push)
        if args.command == "docker":
            return _docker(args.version, args.image, args.runtime)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
