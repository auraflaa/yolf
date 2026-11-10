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

"""Loading and normalising user-supplied benchmark methods.

The harness ships no competitor implementations.  A user can add a method by
placing a Python file in ``benchmarks/methods/<name>.py``, by passing a file
path or importable module, or by registering a ``yolf.benchmark_methods`` entry
point.  The method contract is deliberately small:

    def create_method(config: dict) -> method

``method.predict(image_path)`` must return one of:

* a list of ``{"label", "bbox" (xywh), "score"}`` mappings,
* a mapping with a ``bounding_boxes`` list,
* an object exposing ``to_dict()`` in the YOLF detection schema.

Optional method attributes are ``name``, ``model``, ``device``, and
``get_config()``.  Optional result fields are ``stats`` and ``metadata``.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import inspect
import math
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .provenance import sha256_file

METHOD_DIR = Path(__file__).resolve().parent / "methods"
ENTRY_POINT_GROUP = "yolf.benchmark_methods"
BUILTIN_METHODS = frozenset({"yolf", "server"})


class PluginError(ValueError):
    """Raised when a benchmark method cannot be loaded or validated."""


@dataclass(frozen=True)
class LoadedPlugin:
    """A resolved plugin factory and its provenance."""

    spec: str
    name: str
    source: Optional[str]
    sha256: Optional[str]
    factory_name: str
    factory: Any

    def provenance(self) -> Dict[str, Any]:
        return {
            "kind": "plugin",
            "spec": self.spec,
            "name": self.name,
            "source": self.source,
            "sha256": self.sha256,
            "factory": self.factory_name,
        }


def is_builtin_method(value: Optional[str]) -> bool:
    """Return whether a CLI method value is a built-in YOLF mode."""
    return not value or str(value).strip().lower() in BUILTIN_METHODS


def method_display_name(value: str) -> str:
    """Return a stable default label for a plugin spec."""
    source, _ = _factory_parts(str(value).strip())
    path = Path(source)
    if source.lower().endswith(".py") or path.is_file():
        return path.stem
    if source.startswith("benchmarks.methods."):
        source = source[len("benchmarks.methods.") :]
    return source.rsplit(".", 1)[-1] or "plugin"


def _factory_parts(raw: str) -> Tuple[str, str]:
    """Split ``source:factory`` without mistaking a Windows drive for one."""
    if ":" not in raw:
        return raw, "create_method"
    left, _, right = raw.rpartition(":")
    if not left or not right:
        return raw, "create_method"
    # A drive-qualified path such as C:\models\method.py has no factory
    # separator when the right side starts a path.
    if len(left) == 1 and left.isalpha() and right[:1] in ("\\", "/"):
        return raw, "create_method"
    return left, right


def _is_method_object(value: Any) -> bool:
    """Return whether a value is a ready-made prediction object."""
    return not inspect.isclass(value) and callable(getattr(value, "predict", None))


def _module_from_path(path: Path) -> ModuleType:
    module_name = f"_yolf_benchmark_method_{path.stem}_{abs(hash(path))}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise PluginError(f"cannot load benchmark method from {path}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise PluginError(f"failed to import benchmark method {path}: {exc}") from exc
    return module


def _entry_point(name: str):
    try:
        points = importlib.metadata.entry_points(group=ENTRY_POINT_GROUP)
    except TypeError:  # Python 3.9 compatibility
        points = importlib.metadata.entry_points().get(ENTRY_POINT_GROUP, ())
    for point in points:
        if point.name == name:
            return point
    return None


def load_plugin(value: str) -> LoadedPlugin:
    """Resolve a plugin name, path, module, or entry point."""
    raw = str(value).strip()
    if not raw:
        raise PluginError("benchmark method cannot be empty")
    if is_builtin_method(raw):
        raise PluginError(f"{raw!r} is a built-in YOLF method, not a plugin")

    source_part, factory_name = _factory_parts(raw)
    source_path: Optional[Path] = None
    module: Optional[ModuleType] = None
    display = method_display_name(raw)

    candidate = Path(source_part)
    if candidate.is_file():
        source_path = candidate.resolve()
        module = _module_from_path(source_path)
    else:
        local = METHOD_DIR / f"{source_part}.py"
        if local.is_file():
            source_path = local.resolve()
            module = _module_from_path(source_path)
        else:
            package_local = METHOD_DIR / source_part / "__init__.py"
            if package_local.is_file():
                source_path = package_local.resolve()
                module = _module_from_path(source_path)
            else:
                entry = _entry_point(source_part)
                if entry is not None:
                    try:
                        module = entry.load()
                    except Exception as exc:
                        raise PluginError(
                            f"entry point {ENTRY_POINT_GROUP}:{source_part} failed: {exc}"
                        ) from exc
                else:
                    try:
                        module = importlib.import_module(source_part)
                    except Exception as exc:
                        raise PluginError(
                            f"benchmark method not found: {raw!r}. Put a Python "
                            f"file in {METHOD_DIR} or pass a path/module:factory."
                        ) from exc

    if module is None:
        raise PluginError(f"could not load benchmark method {raw!r}")

    if hasattr(module, factory_name):
        factory = getattr(module, factory_name)
    elif factory_name == "create_method" and hasattr(module, "METHOD"):
        factory = getattr(module, "METHOD")
        factory_name = "METHOD"
    else:
        raise PluginError(
            f"{source_part!r} must expose {factory_name}(config) or a METHOD object"
        )
    if not callable(factory) and not _is_method_object(factory):
        raise PluginError(
            f"{source_part!r} factory {factory_name!r} is not callable"
        )

    source = None
    digest = None
    if source_path is not None:
        source = str(source_path)
        digest = sha256_file(source_path)
    elif getattr(module, "__file__", None):
        source = str(Path(module.__file__).resolve())
        try:
            digest = sha256_file(source)
        except OSError:
            digest = None

    name = str(getattr(module, "NAME", "") or display)
    return LoadedPlugin(
        spec=raw,
        name=name,
        source=source,
        sha256=digest,
        factory_name=factory_name,
        factory=factory,
    )


def instantiate_plugin(loaded: LoadedPlugin, config: Mapping[str, Any]) -> Any:
    """Create the method object from a loaded plugin."""
    factory = loaded.factory
    if _is_method_object(factory):
        method = factory
    else:
        try:
            method = factory(dict(config))
        except Exception as exc:
            raise PluginError(
                f"benchmark method factory {loaded.factory_name!r} failed: {exc}"
            ) from exc
    if method is None:
        raise PluginError(f"benchmark method factory {loaded.factory_name!r} returned None")
    predict = getattr(method, "predict", None)
    if not callable(predict) and not callable(method):
        raise PluginError(
            f"benchmark method {loaded.spec!r} must expose predict(image_path) "
            "or be callable"
        )
    return method


def call_method(method: Any, image_path: str) -> Any:
    """Invoke a plugin method for one image path."""
    predict = getattr(method, "predict", None)
    if callable(predict):
        return predict(image_path)
    return method(image_path)


def _coerce_box(box: Mapping[str, Any], *, image: str, index: int) -> Dict[str, Any]:
    if not isinstance(box, Mapping):
        raise PluginError(
            f"{image}[{index}]: detection must be a mapping, "
            f"not {type(box).__name__}"
        )
    label = box.get("label", box.get("class_name"))
    score = box.get("score", box.get("confidence"))
    bbox = box.get("bbox")
    if bbox is None and box.get("box") is not None:
        # ``box`` follows the YOLF result schema and is xyxy.
        raw = box["box"]
        if not isinstance(raw, (list, tuple)) or len(raw) != 4:
            raise PluginError(f"{image}[{index}]: box must have four numbers")
        try:
            x1, y1, x2, y2 = [float(value) for value in raw]
        except (TypeError, ValueError) as exc:
            raise PluginError(f"{image}[{index}]: box is not numeric") from exc
        bbox = [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]
    if label is None or bbox is None or score is None:
        raise PluginError(
            f"{image}[{index}]: detection needs label, bbox, and score"
        )
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise PluginError(f"{image}[{index}]: bbox must have four numbers")
    try:
        coords = [float(value) for value in bbox]
        confidence = float(score)
    except (TypeError, ValueError) as exc:
        raise PluginError(f"{image}[{index}]: bbox/score is not numeric") from exc
    if not all(math.isfinite(value) for value in coords + [confidence]):
        raise PluginError(f"{image}[{index}]: detection contains NaN or infinity")
    if coords[2] < 0 or coords[3] < 0:
        raise PluginError(f"{image}[{index}]: bbox width/height is negative")
    clean = {
        "label": str(label),
        "bbox": coords,
        "score": confidence,
    }
    if box.get("class_id") is not None:
        try:
            clean["class_id"] = int(box["class_id"])
        except (TypeError, ValueError):
            pass
    return clean


def normalize_method_result(
    raw: Any, *, image: str
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]]]:
    """Normalise a plugin return value into the harness prediction schema."""
    stats: Dict[str, Any] = {}
    metadata: Dict[str, Any] = {}
    timings: Optional[Dict[str, Any]] = None

    if hasattr(raw, "to_dict"):
        boxes = raw.to_dict()
        stats = getattr(raw, "stats", {}) or {}
        metadata = getattr(raw, "metadata", {}) or {}
        timings = getattr(raw, "timings", None)
    elif isinstance(raw, Mapping):
        if "bounding_boxes" in raw:
            boxes = raw["bounding_boxes"]
        elif "detections" in raw:
            boxes = raw["detections"]
        elif "boxes" in raw:
            boxes = raw["boxes"]
        else:
            raise PluginError(
                f"{image}: plugin mapping needs bounding_boxes, detections, or boxes"
            )
        stats = raw.get("stats") or {}
        metadata = raw.get("metadata") or {}
        timings = raw.get("timings")
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        boxes = raw
    else:
        raise PluginError(
            f"{image}: unsupported plugin result type {type(raw).__name__}"
        )

    if not isinstance(boxes, list):
        raise PluginError(f"{image}: detection list must be a list")
    clean = [
        _coerce_box(box, image=image, index=index)
        for index, box in enumerate(boxes)
    ]
    if not isinstance(stats, dict):
        stats = {}
    if not isinstance(metadata, dict):
        metadata = {}
    return clean, stats, metadata, timings


def plugin_config(
    *,
    dataset: str,
    split: str,
    images_dir: str,
    device: Optional[str],
    model: Optional[str],
    params: Mapping[str, Any],
    method_args: Mapping[str, Any],
) -> Dict[str, Any]:
    """Build the config passed to ``create_method``."""
    return {
        "dataset": dataset,
        "split": split,
        "images_dir": str(images_dir),
        "device": device,
        "model": model,
        "confidence": params.get("confidence", 0.25),
        "iou_threshold": params.get("iou_threshold", 0.4),
        "params": dict(params),
        "method_args": dict(method_args),
    }
