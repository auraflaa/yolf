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

"""
YOLF: You Look Only Focused
===========================
Training-free adaptive small-object detection for high-resolution imagery.
"""

__version__ = "0.1.0"

try:
    from yolf.api import (
        YOLF,
        YOLFA,
        YOLFS,
        DetectionResult,
        detect,
        predict,
        YOLFError,
        InvalidImageError,
        ConfigurationError,
        ModelNotFoundError,
        ModelLoadError,
        InferenceError,
        HardwareDeviceError,
    )
    from common.device import select_device, get_device_info, DEFAULT_DEVICE
except ImportError:
    from src.yolf.api import (
        YOLF,
        YOLFA,
        YOLFS,
        DetectionResult,
        detect,
        predict,
        YOLFError,
        InvalidImageError,
        ConfigurationError,
        ModelNotFoundError,
        ModelLoadError,
        InferenceError,
        HardwareDeviceError,
    )
    from src.common.device import select_device, get_device_info, DEFAULT_DEVICE


def run_yolf(*args, **kwargs):
    """Execute standard YOLF pipeline."""
    try:
        from yolf.pipeline import run_pipeline
    except ImportError:
        from src.yolf.pipeline import run_pipeline
    return run_pipeline(*args, **kwargs)


def run_yolf_a(*args, **kwargs):
    """Execute aggressive YOLF-A pipeline."""
    try:
        from yolf_a.pipeline import run_pipeline
    except ImportError:
        from src.yolf_a.pipeline import run_pipeline
    return run_pipeline(*args, **kwargs)


def run_yolf_s(*args, **kwargs):
    """Execute small-object YOLF-S pipeline."""
    try:
        from yolf_s.pipeline import run_pipeline
    except ImportError:
        from src.yolf_s.pipeline import run_pipeline
    return run_pipeline(*args, **kwargs)

DOCS_URL = "https://auraflaa.github.io/yolf/"
__docs__ = DOCS_URL


def open_docs(topic: str = None) -> str:
    """
    Open or resolve the official YOLF documentation website.

    Args:
        topic: Optional documentation section (e.g. 'quickstart', 'api', 'cli',
               'hardware', 'errors', 'architecture', 'contributing').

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
    "DOCS_URL",
    "__docs__",
    "open_docs",
    "YOLF",
    "YOLFA",
    "YOLFS",
    "DetectionResult",
    "detect",
    "predict",
    "select_device",
    "get_device_info",
    "DEFAULT_DEVICE",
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
]


