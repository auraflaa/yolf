# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for the full license text.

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
}

_OPTIONAL_HINT = {
    "yolf.api": 'pip install "yolf[detect]"',
}


def _load(name: str) -> Any:
    module_name = _LAZY_EXPORTS[name]
    try:
        module = importlib.import_module(module_name)
    except MissingDependencyError:
        raise
    except ImportError as exc:  # pragma: no cover - depends on optional stack
        # Do not mask internal yolf.* programming ImportErrors as missing optional extras.
        exc_name = getattr(exc, "name", None) or ""
        if exc_name == "yolf" or exc_name.startswith(("yolf.", "yolf_a", "yolf_s")):
            raise
        hint = _OPTIONAL_HINT.get(module_name, 'pip install "yolf[detect]"')
        raise MissingDependencyError(
            f"'{name}' needs the optional detection stack, which is not installed.",
            code="MISSING_OPTIONAL_DEPENDENCY",
            details={"attribute": name, "module": module_name, "error": str(exc)},
            remediation=(
                f"Install with: {hint}. Verify with 'yolf env', or read "
                "https://auraflaa.github.io/yolf/installation/."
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


def open_docs(topic: str | None = None) -> str:
    """Open (or resolve) the official YOLF documentation website.

    Args:
        topic: Optional section name such as ``quickstart``, ``api``, ``cli``,
            ``variants``, ``custom_models``, ``runtime``, or ``hardware``.

    Returns:
        The target documentation URL.
    """
    import webbrowser

    topic_map = {
        "quickstart": f"{DOCS_URL}quickstart/",
        "api": f"{DOCS_URL}api/",
        "cli": f"{DOCS_URL}cli/",
        "architecture": f"{DOCS_URL}architecture/",
        "variants": f"{DOCS_URL}variants/",
        "custom_models": f"{DOCS_URL}guide/custom-models/",
        "adapting_detectors": f"{DOCS_URL}guide/adapting-detectors/",
        "sahi": f"{DOCS_URL}guide/yolf-vs-sahi/",
        "yolf_vs_sahi": f"{DOCS_URL}guide/yolf-vs-sahi/",
        "comparison": f"{DOCS_URL}guide/yolf-vs-sahi/",
        "agent_skill": f"{DOCS_URL}guide/agent-skill/",
        "skill": f"{DOCS_URL}guide/agent-skill/",
        "examples": f"{DOCS_URL}examples/",
        "glossary": f"{DOCS_URL}glossary/",
        "releasing": f"{DOCS_URL}releasing/",
        "runtime": f"{DOCS_URL}guide/backend-validation/",
        "hardware": f"{DOCS_URL}guide/hardware/",
        "errors": f"{DOCS_URL}errors/",
        "faq": f"{DOCS_URL}faq/",
        "cheatsheet": f"{DOCS_URL}cheatsheet/",
        "troubleshooting": f"{DOCS_URL}troubleshooting/",
        "installation": f"{DOCS_URL}installation/",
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
