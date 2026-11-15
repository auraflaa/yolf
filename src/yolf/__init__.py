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

"""YOLF: You Only Look Focused.

Training-free adaptive small-object detection for high-resolution imagery.

The package root is intentionally lightweight: ``import yolf`` only needs the
Python standard library.  Detection classes are loaded on first access so a
core-only install can still use ``yolf --version``, ``yolf --env``,
``yolf docs``, and the evaluation utilities.  Importing ``YOLF`` without the
detection stack raises an actionable :class:`~yolf.errors.MissingDependencyError`.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict

try:  # pragma: no cover - generated into built distributions by setuptools-scm
    from yolf._version_scm import __version__
except ImportError:  # source checkout that has not been built or installed
    from yolf._version import __version__
from yolf.errors import (
    ConfigurationError,
    HardwareDeviceError,
    InferenceError,
    InvalidImageError,
    MissingDependencyError,
    ModelLoadError,
    ModelNotFoundError,
    ServerRuntimeError,
    YOLFError,
)

DOCS_URL = "https://auraflaa.github.io/yolf/"
__docs__ = DOCS_URL

#: Attributes resolved lazily from optional/internal modules.
_LAZY_EXPORTS: Dict[str, str] = {
    "YOLF": "yolf.api",
    "YOLFA": "yolf.api",
    "YOLFS": "yolf.api",
    "DetectionResult": "yolf.api",
    "detect": "yolf.api",
    "predict": "yolf.api",
    "validate_config": "yolf.api",
    "DEFAULT_BASE_CONFIG": "yolf.api",
    "DEFAULT_A_CONFIG": "yolf.api",
    "DEFAULT_S_CONFIG": "yolf.api",
    "get_weights_dir": "yolf.common.weights",
    "resolve_model_weights": "yolf.common.weights",
    "download_model_weights": "yolf.common.weights",
    "load_image": "yolf.common.image_loader",
    "select_device": "yolf.common.device",
    "get_device_info": "yolf.common.device",
    "print_env_info": "yolf.common.device",
    "DEFAULT_DEVICE": "yolf.common.device",
}

_OPTIONAL_HINT = {
    "yolf.api": 'pip install "yolf[detect]"',
    "yolf.common.image_loader": 'pip install "yolf[detect]"',
    "yolf.common.device": 'pip install "yolf[detect]"',
}


def _load(name: str) -> Any:
    module_name = _LAZY_EXPORTS[name]
    try:
        module = importlib.import_module(module_name)
    except MissingDependencyError:
        raise
    except ImportError as exc:  # pragma: no cover - depends on optional stack
        hint = _OPTIONAL_HINT.get(module_name, 'pip install "yolf[detect]"')
        raise MissingDependencyError(
            f"'{name}' requires an optional YOLF dependency that is not installed ({exc}).",
            code="MISSING_OPTIONAL_DEPENDENCY",
            details={"attribute": name, "module": module_name, "error": str(exc)},
            remediation=(
                f"Install the detection dependencies with: {hint}. "
                "See docs-src/installation.md (Installation options)."
            ),
        ) from exc
    value = getattr(module, name)
    globals()[name] = value
    return value


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        return _load(name)
    raise AttributeError(f"module 'yolf' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


def get_version() -> str:
    """Return the installed YOLF version string."""
    return __version__


def run_yolf(*args, **kwargs):
    """Execute the standard YOLF pipeline (lazy import of the detection stack)."""
    try:
        from yolf.pipeline import run_pipeline
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise MissingDependencyError(
            f"YOLF requires the detection dependencies ({exc}).",
            remediation=(
                'Install them with: pip install "yolf[detect]". '
                "See docs-src/installation.md (Installation options)."
            ),
        ) from exc
    return run_pipeline(*args, **kwargs)


def run_yolf_a(*args, **kwargs):
    """Execute the aggressive YOLF-A pipeline."""
    try:
        from yolf_a.pipeline import run_pipeline
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise MissingDependencyError(
            f"YOLF-A requires the detection dependencies ({exc}).",
            remediation=(
                'Install them with: pip install "yolf[all]". '
                "See docs-src/installation.md (Installation options)."
            ),
        ) from exc
    return run_pipeline(*args, **kwargs)


def run_yolf_s(*args, **kwargs):
    """Execute the small-object YOLF-S pipeline."""
    try:
        from yolf_s.pipeline import run_pipeline
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise MissingDependencyError(
            f"YOLF-S requires the detection dependencies ({exc}).",
            remediation=(
                'Install them with: pip install "yolf[all]". '
                "See docs-src/installation.md (Installation options)."
            ),
        ) from exc
    return run_pipeline(*args, **kwargs)


def open_docs(topic: str | None = None) -> str:
    """Open (or resolve) the official YOLF documentation website.

    Args:
        topic: Optional section name such as ``quickstart``, ``api``, ``cli``,
            ``hardware``, ``errors``, ``architecture``, or ``contributing``.

    Returns:
        The target documentation URL.
    """
    import webbrowser

    topic_map = {
        "quickstart": f"{DOCS_URL}quickstart/",
        "api": f"{DOCS_URL}api/",
        "cli": f"{DOCS_URL}cli/",
        "hardware": f"{DOCS_URL}guide/hardware/",
        "errors": f"{DOCS_URL}errors/",
        "architecture": f"{DOCS_URL}architecture/",
        "yolf_s": f"{DOCS_URL}yolf_s_spec/",
        "contributing": f"{DOCS_URL}contributing/",
        "conduct": f"{DOCS_URL}code_of_conduct/",
        "security": f"{DOCS_URL}security/",
        "faq": f"{DOCS_URL}faq/",
        "cheatsheet": f"{DOCS_URL}cheatsheet/",
        "troubleshooting": f"{DOCS_URL}troubleshooting/",
        "installation": f"{DOCS_URL}installation/",
        "benchmarking": f"{DOCS_URL}benchmarking/",
    }
    clean_topic = str(topic).lower().strip().replace("-", "_") if topic else None
    url = topic_map.get(clean_topic, DOCS_URL) if clean_topic else DOCS_URL
    try:
        webbrowser.open(url)
    except Exception:
        pass
    return url


__all__ = [
    "__version__",
    "get_version",
    "DOCS_URL",
    "__docs__",
    "open_docs",
    "YOLF",
    "YOLFA",
    "YOLFS",
    "DetectionResult",
    "detect",
    "predict",
    "validate_config",
    "DEFAULT_BASE_CONFIG",
    "DEFAULT_A_CONFIG",
    "DEFAULT_S_CONFIG",
    "select_device",
    "get_device_info",
    "print_env_info",
    "DEFAULT_DEVICE",
    "get_weights_dir",
    "resolve_model_weights",
    "download_model_weights",
    "load_image",
    "run_yolf",
    "run_yolf_a",
    "run_yolf_s",
    "YOLFError",
    "InvalidImageError",
    "ConfigurationError",
    "ModelNotFoundError",
    "ModelLoadError",
    "InferenceError",
    "HardwareDeviceError",
    "ServerRuntimeError",
    "MissingDependencyError",
]
