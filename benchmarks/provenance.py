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

"""Reproducibility metadata for benchmark runs.

A benchmark number is only useful if someone can tell what produced it.  This
module records the things that routinely change results but are easy to forget:
the code revision (including whether the worktree was dirty), the dependency
versions, the hardware, the checkpoint, and the exact dataset sample.

Nothing here imports torch at module import time.  Heavy inspection is opt-in
so the dependency-light parts still work in a core-only install.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List

SCHEMA_VERSION = "1.0"

# Import name -> distribution name used by importlib.metadata.
_DEPENDENCY_DISTRIBUTIONS = {
    "yolf": "yolf",
    "numpy": "numpy",
    "PyYAML": "PyYAML",
    "requests": "requests",
    "tqdm": "tqdm",
    "torch": "torch",
    "torchvision": "torchvision",
    "ultralytics": "ultralytics",
    "opencv": "opencv-python",
    "opencv-headless": "opencv-python-headless",
    "Pillow": "Pillow",
    "Flask": "Flask",
    "gunicorn": "gunicorn",
    "transformers": "transformers",
    "openvino": "openvino",
}


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp with an explicit ``Z`` suffix."""
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def canonical_json(value: Any) -> str:
    """Serialize ``value`` deterministically for hashing and comparisons.

    Non-finite floats are rejected: ``NaN``/``Infinity`` are not valid JSON and
    would silently make a ledger entry unverifiable by other tooling.
    """
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_json(value: Any) -> str:
    return sha256_text(canonical_json(value))


def sha256_file(path: os.PathLike[str] | str, chunk_size: int = 1 << 20) -> str:
    """Hash a file without loading it into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _run_git(root: Path, *args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.rstrip("\n")


def git_provenance(root: os.PathLike[str] | str) -> Dict[str, Any]:
    """Return the commit identity and a digest of any uncommitted changes.

    Diff contents are hashed rather than stored: the hash proves two runs used
    the same tree without publishing private or unrelated edits.
    """
    root = Path(root)
    commit = _run_git(root, "rev-parse", "HEAD")
    if not commit:
        return {"available": False, "reason": "not a git worktree"}

    status = _run_git(root, "status", "--porcelain", "--untracked-files=normal")
    worktree_diff = _run_git(root, "diff", "--binary", "HEAD")
    staged_diff = _run_git(root, "diff", "--binary", "--cached")
    dirty_entries = [
        line for line in (status or "").splitlines() if line.strip()
    ]

    return {
        "available": True,
        "commit": commit,
        "branch": _run_git(root, "rev-parse", "--abbrev-ref", "HEAD"),
        "describe": _run_git(root, "describe", "--tags", "--always", "--dirty"),
        "commit_time": _run_git(root, "show", "-s", "--format=%cI", "HEAD"),
        "dirty": bool(dirty_entries),
        "dirty_entry_count": len(dirty_entries),
        "status_sha256": sha256_text("\n".join(sorted(dirty_entries))),
        "worktree_diff_sha256": sha256_text(worktree_diff or ""),
        "worktree_diff_bytes": len((worktree_diff or "").encode("utf-8")),
        "staged_diff_sha256": sha256_text(staged_diff or ""),
        "staged_diff_bytes": len((staged_diff or "").encode("utf-8")),
    }


def dependency_versions(
    distributions: Iterable[str] | None = None,
) -> Dict[str, str | None]:
    """Return installed versions for the distributions that matter."""
    from importlib import metadata

    if distributions is None:
        selected = _DEPENDENCY_DISTRIBUTIONS
    else:
        selected = {
            name: _DEPENDENCY_DISTRIBUTIONS.get(name, name)
            for name in distributions
        }

    versions: Dict[str, str | None] = {}
    for label, distribution in selected.items():
        try:
            versions[label] = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            versions[label] = None
    return versions


def _cpu_model() -> str | None:
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            return None
    if sys.platform == "darwin":
        try:
            completed = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if completed.returncode == 0:
                return completed.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            return None
    return platform.processor() or None


def _total_memory_bytes() -> int | None:
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) * 1024
        except (OSError, ValueError):
            return None
    if sys.platform == "darwin":
        try:
            completed = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if completed.returncode == 0:
                return int(completed.stdout.strip())
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
    if os.name == "nt":
        try:
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys)
        except (ImportError, AttributeError, OSError):
            return None
    return None


def _torch_environment(device: str | None) -> Dict[str, Any]:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - depends on optional install
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}

    info: Dict[str, Any] = {
        "available": True,
        "version": getattr(torch, "__version__", None),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": getattr(torch.version, "cuda", None),
        "cudnn_version": (
            torch.backends.cudnn.version()
            if torch.backends.cudnn.is_available()
            else None
        ),
        "mps_available": bool(
            getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()
        ),
        "device_requested": device,
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    if torch.cuda.is_available():
        devices = []
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            devices.append(
                {
                    "index": index,
                    "name": properties.name,
                    "total_memory_bytes": int(properties.total_memory),
                    "major": properties.major,
                    "minor": properties.minor,
                }
            )
        info["cuda_devices"] = devices
    return info


def environment_provenance(
    *, include_torch: bool = True, device: str | None = None
) -> Dict[str, Any]:
    """Collect interpreter and hardware metadata."""
    info: Dict[str, Any] = {
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "platform": platform.platform(),
        },
        "cpu": {
            "model": _cpu_model(),
            "logical_count": os.cpu_count(),
        },
        "memory_bytes": _total_memory_bytes(),
    }
    if include_torch:
        info["torch"] = _torch_environment(device)
    return info


def model_provenance(
    model: Any,
    *,
    search_dirs: Iterable[os.PathLike[str] | str] | None = None,
) -> Dict[str, Any]:
    """Describe a checkpoint without downloading anything.

    If ``model`` names an existing file (directly or under one of
    ``search_dirs``), record its size and SHA-256.  Otherwise record the
    identifier only; the caller can add a resolved path later.
    """
    if not isinstance(model, str):
        return {
            "identifier": f"{type(model).__module__}.{type(model).__qualname__}",
            "kind": "object",
        }

    candidates: List[Path] = [Path(model)]
    for directory in search_dirs or ():
        candidates.append(Path(directory) / model)

    for candidate in candidates:
        if candidate.is_file():
            return {
                "identifier": model,
                "kind": "file",
                "path": str(candidate),
                "bytes": candidate.stat().st_size,
                "sha256": sha256_file(candidate),
            }

    return {"identifier": model, "kind": "identifier", "path": None}


def artifact_descriptor(
    path: os.PathLike[str] | str,
    *,
    relative_to: os.PathLike[str] | str | None = None,
) -> Dict[str, Any]:
    """Return a portable description of an output artifact."""
    artifact = Path(path)
    if relative_to is not None:
        try:
            display = artifact.resolve().relative_to(Path(relative_to).resolve())
            display_path = display.as_posix()
        except ValueError:
            display_path = artifact.name
    else:
        display_path = artifact.name

    if not artifact.is_file():
        return {"path": display_path, "exists": False}
    return {
        "path": display_path,
        "bytes": artifact.stat().st_size,
        "sha256": sha256_file(artifact),
        "exists": True,
    }


def collect_provenance(
    *,
    repo_root: os.PathLike[str] | str,
    model: Any = None,
    model_search_dirs: Iterable[os.PathLike[str] | str] | None = None,
    device: str | None = None,
    include_torch: bool = True,
    command: List[str] | None = None,
) -> Dict[str, Any]:
    """Assemble the complete provenance document for a run."""
    document: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_at": utc_now(),
        "git": git_provenance(repo_root),
        "dependencies": dependency_versions(),
        "environment": environment_provenance(
            include_torch=include_torch, device=device
        ),
        "cwd": os.getcwd(),
        "command": list(command if command is not None else sys.argv),
    }
    if model is not None:
        document["model"] = model_provenance(
            model, search_dirs=model_search_dirs
        )
    return document
