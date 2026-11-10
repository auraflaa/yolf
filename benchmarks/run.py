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

"""Reproducible benchmark runner for the YOLF variants.

The runner deliberately writes everything a reader needs to reproduce or
challenge a number:

* the exact image sample and its SHA-256 manifest,
* the ground-truth source and hash,
* code revision, dirty-tree digest, dependency versions, and hardware,
* the resolved detector configuration,
* per-image predictions, timings, and failures,
* a summary that is appended to a hash-chained ledger.

It supports two YOLF-only modes:

``in-process``
    Instantiate a YOLF variant and run over a directory of images.  This is the
    normal GPU-host campaign mode.
``server``
    Send each image to an already-running YOLF inference server.  This measures
    the deployed API path and records the server's reported configuration.

Examples::

    python -m benchmarks run --dataset visdrone \\
        --images-dir data/visdrone/val/images --data-dir data/visdrone \\
        --variant base --preset campaign_v3 \\
        --sample-size 50 --seed 42 --status development

    python -m benchmarks run --dataset dota --gt-json gt_dota.json \\
        --images-dir data/dota/val/images --variant s --status current

The evaluation numbers are only as honest as the configuration.  Every
comparison must use the same YOLF variant, thresholds, label namespace, and
image sample; the harness records those choices rather than silently
normalising them.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from .ledger import (
    DEFAULT_LEDGER,
    append_entry,
    ledger_path,
    verify_ledger,
)
from .plugins import (
    LoadedPlugin,
    call_method,
    instantiate_plugin,
    is_builtin_method,
    load_plugin,
    method_display_name,
    normalize_method_result,
    plugin_config,
)
from .protocols import (
    load_protocol,
    protocol_defaults,
    protocol_metadata,
    protocol_params,
    resolve_protocol_path,
)
from .provenance import (
    artifact_descriptor,
    collect_provenance,
    model_provenance,
    sha256_file,
    sha256_json,
    utc_now,
)
from .stats import bootstrap_ci, bootstrap_samples, ci_from_estimates

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUNS_DIR = REPO_ROOT / "benchmarks" / "runs"
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}
VALID_STATUSES = ("development", "current", "ablation", "historical")
RUN_ID_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")


# ---------------------------------------------------------------------------
# Manifest and data loading
# ---------------------------------------------------------------------------


def _selected_keys(
    population: Sequence[str],
    sample_size: int | None,
    seed: int,
) -> Tuple[List[str], Dict[str, Any]]:
    if sample_size is None:
        return list(population), {
            "method": "full",
            "seed": seed,
            "population_size": len(population),
            "selected_count": len(population),
        }
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    count = min(sample_size, len(population))
    chosen = sorted(random.Random(seed).sample(list(population), count))
    return chosen, {
        "method": "random_without_replacement",
        "seed": seed,
        "sample_size": sample_size,
        "population_size": len(population),
        "selected_count": count,
    }


def build_image_manifest(
    images_dir: os.PathLike[str] | str,
    *,
    sample_size: int | None = None,
    seed: int = 42,
    hash_images: bool = True,
) -> Dict[str, Any]:
    """Enumerate (and optionally sample) an image directory deterministically."""
    root = Path(images_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"images directory not found: {images_dir}")

    population = sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not population:
        raise ValueError(
            f"no supported images ({', '.join(sorted(IMAGE_EXTENSIONS))}) in {root}"
        )

    selected, sampling = _selected_keys(population, sample_size, seed)
    files: List[Dict[str, Any]] = []
    for relative in selected:
        path = root / relative
        record: Dict[str, Any] = {
            "path": relative,
            "bytes": path.stat().st_size,
        }
        if hash_images:
            record["sha256"] = sha256_file(path)
        files.append(record)

    body = {"algorithm": "sha256", "files": files}
    return {
        "images_dir": str(images_dir),
        "population_size": len(population),
        "selected_count": len(selected),
        "sampling": sampling,
        "hash_images": bool(hash_images),
        "files": files,
        "sha256": sha256_json(body),
    }


def infer_split(dataset: str, data_dir: str | None) -> str:
    text = (data_dir or "").lower()
    if "train" in text:
        return "train"
    if "test" in text:
        return "test"
    return "val"


def infer_images_dir(dataset: str, data_dir: str, split: str) -> Path | None:
    """Best-effort discovery of the image folder for the supported datasets."""
    root = Path(data_dir)
    name = dataset.lower()
    candidates: List[Path] = []
    if name == "visdrone":
        candidates.extend(
            [
                root / f"VisDrone2019-DET-{split}" / "images",
                root / split / "images",
            ]
        )
    elif name == "dota":
        candidates.extend([root / split / "images", root / "images"])
    elif name == "xview":
        candidates.append(root / "images")
    elif name == "tinyperson":
        candidates.append(root / "images")
    candidates.extend([root / "images", root])
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def normalize_groundtruth(
    raw: Dict[str, Any],
    *,
    canonicalize_labels: bool = True,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, int]]:
    """Validate and normalise ``{image: [boxes]}`` ground truth."""
    if not isinstance(raw, dict):
        raise ValueError("ground truth must be a mapping of image name to boxes")
    if canonicalize_labels:
        from yolf.evaluation.labels import canonicalize

        raw, renames = canonicalize(raw)
    else:
        renames = {}

    normalized: Dict[str, List[Dict[str, Any]]] = {}
    for image, boxes in raw.items():
        if not isinstance(boxes, list):
            raise ValueError(f"ground truth for {image!r} must be a list")
        clean: List[Dict[str, Any]] = []
        for index, box in enumerate(boxes):
            if not isinstance(box, dict):
                raise ValueError(
                    f"ground truth box {index} for {image!r} must be a mapping"
                )
            label = box.get("label", box.get("class_name"))
            bbox = box.get("bbox", box.get("box"))
            if label is None or bbox is None:
                raise ValueError(
                    f"ground truth box {index} for {image!r} lacks label/bbox"
                )
            coords = _validate_bbox(bbox, context=f"GT {image}[{index}]")
            clean.append({"label": str(label), "bbox": coords})
        normalized[str(image)] = clean
    return normalized, renames


def _validate_bbox(bbox: Any, *, context: str) -> List[float]:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"{context}: bbox must have four numbers, got {bbox!r}")
    try:
        coords = [float(value) for value in bbox]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}: bbox is not numeric: {bbox!r}") from exc
    if not all(math.isfinite(value) for value in coords):
        raise ValueError(f"{context}: bbox contains NaN or infinity")
    if coords[2] < 0 or coords[3] < 0:
        raise ValueError(f"{context}: bbox width/height must be non-negative")
    return coords


def load_groundtruth(
    *,
    dataset: str,
    data_dir: str | None = None,
    gt_json: str | None = None,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Load GT from a JSON file or a supported dataset loader."""
    if gt_json:
        path = Path(gt_json)
        if not path.is_file():
            raise FileNotFoundError(f"ground-truth JSON not found: {gt_json}")
        # ``utf-8-sig`` accepts a Windows BOM without corrupting the first key.
        with path.open("r", encoding="utf-8-sig") as handle:
            raw = json.load(handle)
        source = {
            "type": "json",
            "path": str(gt_json),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    elif data_dir:
        from yolf.evaluation.datasets import load_dataset

        loader = load_dataset(dataset, data_dir)
        raw = loader.load()
        if not raw:
            raise ValueError(
                f"dataset loader returned no ground truth for {dataset!r} "
                f"at {data_dir!r}"
            )
        source = {
            "type": "dataset_loader",
            "dataset": dataset,
            "data_dir": str(data_dir),
            "classes": list(getattr(loader, "classes", []) or []),
            "images": len(raw),
            "objects": sum(len(boxes) for boxes in raw.values()),
            "sha256": sha256_json(_sorted_groundtruth(raw)),
        }
    else:
        raise ValueError("either --data-dir or --gt-json is required")

    normalized, renames = normalize_groundtruth(raw)
    source["canonicalization_renames"] = renames
    source["images"] = len(normalized)
    source["objects"] = sum(len(boxes) for boxes in normalized.values())
    source["sha256"] = source.get("sha256") or sha256_json(
        _sorted_groundtruth(normalized)
    )
    return normalized, source


def _sorted_groundtruth(
    groundtruth: Dict[str, List[Dict[str, Any]]]
) -> Dict[str, List[Dict[str, Any]]]:
    return {
        key: sorted(
            (
                {"label": str(box.get("label")), "bbox": [float(v) for v in box["bbox"]]}
                for box in boxes
            ),
            key=lambda box: (box["label"], tuple(box["bbox"])),
        )
        for key, boxes in sorted(groundtruth.items())
    }


def align_manifest_to_groundtruth(
    manifest: Dict[str, Any],
    groundtruth: Dict[str, Any],
) -> Tuple[Dict[str, str], List[str], List[str]]:
    """Map manifest paths to GT keys (exact names first, then basenames)."""
    manifest_paths = [entry["path"] for entry in manifest.get("files", [])]
    gt_keys = set(groundtruth.keys())
    mapping: Dict[str, str] = {}
    missing_gt: List[str] = []

    by_basename: Dict[str, List[str]] = {}
    for key in gt_keys:
        by_basename.setdefault(Path(key).name, []).append(key)

    for relative in manifest_paths:
        if relative in gt_keys:
            mapping[relative] = relative
        else:
            candidates = by_basename.get(Path(relative).name, [])
            if len(candidates) == 1:
                mapping[relative] = candidates[0]
            else:
                missing_gt.append(relative)

    unmatched_gt = sorted(gt_keys - set(mapping.values()))
    return mapping, missing_gt, unmatched_gt


def _filter_to_groundtruth(
    predictions: Dict[str, Dict[str, Any]],
    groundtruth: Dict[str, Any],
    key_mapping: Dict[str, str],
) -> Tuple[Dict[str, Dict[str, Any]], int]:
    """Keep only images present in the evaluation split, remapping keys."""
    filtered: Dict[str, Dict[str, Any]] = {}
    dropped = 0
    for image, value in predictions.items():
        target = key_mapping.get(image, image if image in groundtruth else None)
        if target is None:
            dropped += 1
            continue
        filtered[target] = value
    return filtered, dropped


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def _detector_class(variant: str):
    from yolf.api import YOLF, YOLFA, YOLFS

    return {"base": YOLF, "a": YOLFA, "s": YOLFS}[variant]


def _build_detector(
    *,
    variant: str,
    model: str,
    device: str | None,
    params: Dict[str, Any],
    backend: str | None = None,
    provider: str | None = None,
):
    detector_class = _detector_class(variant)
    kwargs = dict(params)
    kwargs.pop("variant", None)
    kwargs.update({"backend": backend, "provider": provider})
    if variant == "base":
        return detector_class(model=model, variant="base", device=device, **kwargs)
    return detector_class(model=model, device=device, **kwargs)


def run_in_process(
    *,
    manifest: Dict[str, Any],
    images_dir: os.PathLike[str] | str,
    variant: str,
    model: str,
    device: str | None,
    params: Dict[str, Any],
    warmup: int = 0,
    backend: str | None = None,
    provider: str | None = None,
) -> Tuple[
    Dict[str, Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    Dict[str, Any],
]:
    """Run a YOLF detector in-process and return predictions/errors/config."""
    detector = _build_detector(
        variant=variant,
        model=model,
        device=device,
        params=params,
        backend=backend,
        provider=provider,
    )
    root = Path(images_dir)
    files = [entry["path"] for entry in manifest.get("files", [])]

    for index in range(min(max(warmup, 0), len(files))):
        try:
            detector.predict(str(root / files[index]))
        except Exception:
            # Warmup failures are reported by the timed pass; do not hide them
            # behind a second, differently-timed exception.
            break

    predictions: Dict[str, Dict[str, Any]] = {}
    errors: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []

    for index, relative in enumerate(files):
        started = time.perf_counter()
        try:
            result = detector.predict(str(root / relative))
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            errors.append(
                {
                    "image": relative,
                    "index": index,
                    "latency_ms": elapsed_ms,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            records.append(
                {
                    "image": relative,
                    "index": index,
                    "ok": False,
                    "latency_ms": elapsed_ms,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        predictions[relative] = {
            "bounding_boxes": result.to_dict(),
            "latency_ms": elapsed_ms,
            "timings": result.timings,
            "stats": result.stats,
            "metadata": result.metadata,
        }
        records.append(
            {
                "image": relative,
                "index": index,
                "ok": True,
                "latency_ms": elapsed_ms,
                "detections": result.count,
                "tiles_evaluated": result.tiles_evaluated,
                "zoom_crops": result.zoom_crops,
                "total_patches": result.total_patches,
                "pixels_processed": result.pixels_processed,
                "pixel_amplification": result.pixel_amplification,
            }
        )

    config = detector.get_config()
    method = {
        "mode": "in-process",
        "variant": config.get("variant", variant),
        "model": str(model),
        "device": detector.device,
        "backend": getattr(detector, "backend", None),
        "provider": getattr(detector, "provider", None),
        "preset": config.get("preset"),
        "resolved_config": config,
        "batch_size": getattr(detector, "batch_size", None),
    }
    return predictions, errors, records, method


def _plugin_stats(stats: Mapping[str, Any]) -> Dict[str, Any]:
    """Map optional plugin telemetry onto the harness compute counters."""
    if not isinstance(stats, Mapping):
        return {}
    record: Dict[str, Any] = {}
    aliases = {
        "tiles_evaluated": ("tiles_evaluated", "num_tiles"),
        "zoom_crops": ("zoom_crops", "num_zoom_windows"),
        "total_patches": ("total_patches", "detector_patches_total", "patches"),
        "pixels_processed": ("pixels_processed", "total_pixels_processed"),
        "pixel_amplification": ("pixel_amplification", "pixel_amplification_factor"),
    }
    for target, keys in aliases.items():
        for key in keys:
            value = stats.get(key)
            if value is None or isinstance(value, bool):
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(number) or number < 0:
                continue
            record[target] = (
                number if target == "pixel_amplification" else int(number)
            )
            break
    return record


def run_plugin_method(
    *,
    manifest: Dict[str, Any],
    images_dir: os.PathLike[str] | str,
    method_spec: str,
    method_args: Mapping[str, Any],
    config: Dict[str, Any],
    warmup: int = 0,
    loaded: LoadedPlugin | None = None,
) -> Tuple[
    Dict[str, Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    Dict[str, Any],
]:
    """Run a user-supplied benchmark method over the manifest.

    The harness intentionally ships no external method implementations.  This
    runner is the only integration point; see ``benchmarks/methods/README.md``.
    """
    loaded = loaded or load_plugin(method_spec)
    method_obj = instantiate_plugin(loaded, config)
    root = Path(images_dir)
    files = [entry["path"] for entry in manifest.get("files", [])]

    for index in range(min(max(warmup, 0), len(files))):
        try:
            call_method(method_obj, str(root / files[index]))
        except Exception:
            break

    predictions: Dict[str, Dict[str, Any]] = {}
    errors: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []

    for index, relative in enumerate(files):
        started = time.perf_counter()
        try:
            raw = call_method(method_obj, str(root / relative))
            boxes, stats, metadata, timings = normalize_method_result(
                raw, image=relative
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            errors.append(
                {
                    "image": relative,
                    "index": index,
                    "latency_ms": elapsed_ms,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            records.append(
                {
                    "image": relative,
                    "index": index,
                    "ok": False,
                    "latency_ms": elapsed_ms,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        predictions[relative] = {
            "bounding_boxes": boxes,
            "latency_ms": elapsed_ms,
            "timings": timings,
            "stats": stats,
            "metadata": metadata,
        }
        record = {
            "image": relative,
            "index": index,
            "ok": True,
            "latency_ms": elapsed_ms,
            "detections": len(boxes),
        }
        record.update(_plugin_stats(stats))
        records.append(record)

    method_name = str(
        getattr(method_obj, "name", None) or loaded.name or method_display_name(method_spec)
    )
    method = {
        "mode": "plugin",
        "name": method_name,
        "model": getattr(method_obj, "model", None),
        "device": getattr(method_obj, "device", None),
        "backend": getattr(method_obj, "backend", None),
        "provider": getattr(method_obj, "provider", None),
        "plugin": loaded.provenance(),
        "resolved_config": (
            method_obj.get_config()
            if callable(getattr(method_obj, "get_config", None))
            else config
        ),
        "method_args": dict(method_args),
    }
    return predictions, errors, records, method


def _http_json(
    url: str,
    *,
    timeout: float,
    api_key: str | None = None,
    data: bytes | None = None,
    content_type: str | None = None,
) -> Dict[str, Any]:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if content_type:
        headers["Content-Type"] = content_type
    request = urllib.request.Request(
        url, data=data, headers=headers, method="POST" if data is not None else "GET"
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read().decode("utf-8")
    parsed = json.loads(payload)
    if not isinstance(parsed, dict):
        raise ValueError(f"{url} returned {type(parsed).__name__}, expected an object")
    return parsed


def run_server(
    *,
    manifest: Dict[str, Any],
    images_dir: os.PathLike[str] | str,
    api_url: str,
    params: Dict[str, Any],
    api_key: str | None = None,
    timeout: float = 300.0,
    variant: str | None = None,
    warmup: int = 0,
) -> Tuple[
    Dict[str, Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    Dict[str, Any],
]:
    """Send images to a running YOLF server and collect its responses."""
    base_url = api_url.rstrip("/")
    info = _http_json(f"{base_url}/info", timeout=timeout, api_key=api_key)
    server_variant = str(info.get("variant", "base"))
    endpoint = "/predict"
    if variant and variant != server_variant:
        endpoint = {"base": "/predict_yolf", "a": "/predict_yolf_a", "s": "/predict_yolf_s"}[
            variant
        ]

    query: Dict[str, Any] = {}
    for key, value in params.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            query[key] = ",".join(str(item) for item in value)
        elif isinstance(value, bool):
            query[key] = "true" if value else "false"
        else:
            query[key] = value
    query_string = urllib.parse.urlencode(query)
    url = f"{base_url}{endpoint}"
    if query_string:
        url = f"{url}?{query_string}"

    root = Path(images_dir)
    files = [entry["path"] for entry in manifest.get("files", [])]

    for index in range(min(max(warmup, 0), len(files))):
        path = root / files[index]
        data = path.read_bytes()
        try:
            _http_json(
                url,
                timeout=timeout,
                api_key=api_key,
                data=data,
                content_type=_mime_type(path),
            )
        except Exception:
            break

    predictions: Dict[str, Dict[str, Any]] = {}
    errors: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []

    for index, relative in enumerate(files):
        path = root / relative
        started = time.perf_counter()
        try:
            response = _http_json(
                url,
                timeout=timeout,
                api_key=api_key,
                data=path.read_bytes(),
                content_type=_mime_type(path),
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            body = None
            if isinstance(exc, urllib.error.HTTPError):
                try:
                    body = exc.read().decode("utf-8")
                except Exception:
                    body = None
            error = {
                "image": relative,
                "index": index,
                "latency_ms": elapsed_ms,
                "error": f"{type(exc).__name__}: {exc}",
            }
            if body:
                error["response_body"] = body[:2000]
            errors.append(error)
            records.append(dict(error, ok=False))
            continue

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        predictions[relative] = {
            "bounding_boxes": response.get("bounding_boxes", []),
            "latency_ms": elapsed_ms,
            "timings": response.get("timings"),
            "stats": response.get("stats"),
            "metadata": {
                "variant": response.get("variant"),
                "server_version": response.get("version"),
                "schema_version": response.get("schema_version"),
            },
        }
        stats = response.get("stats") or {}
        tiles = int(stats.get("num_tiles", stats.get("tiles_evaluated", 0)) or 0)
        zooms = int(
            stats.get("num_zoom_windows", stats.get("zoom_crops", 0)) or 0
        )
        patches = int(stats.get("total_patches", tiles + zooms) or 0)
        pixels = int(
            stats.get("total_pixels_processed", patches * 640 * 640) or 0
        )
        records.append(
            {
                "image": relative,
                "index": index,
                "ok": True,
                "latency_ms": elapsed_ms,
                "detections": response.get("total_detections"),
                "tiles_evaluated": tiles,
                "zoom_crops": zooms,
                "total_patches": patches,
                "pixels_processed": pixels,
                "pixel_amplification": (
                    round(pixels / max(int(response.get("image_pixels", 0)), 1), 4)
                    if response.get("image_pixels")
                    else None
                ),
            }
        )

    method = {
        "mode": "server",
        "variant": variant or server_variant,
        "model": info.get("model"),
        "device": info.get("device_info") or info.get("device"),
        "backend": info.get("backend"),
        "provider": info.get("provider"),
        "preset": (info.get("config") or {}).get("preset"),
        "resolved_config": info.get("config"),
        "server_defaults": info.get("server_defaults"),
        "server_api": base_url,
    }
    return predictions, errors, records, method


def _mime_type(path: Path) -> str:
    suffix = path.suffix.lower()
    return {
        ".png": "image/png",
        ".bmp": "image/bmp",
        ".tif": "image/tiff",
        ".tiff": "image/tiff",
        ".webp": "image/webp",
    }.get(suffix, "image/jpeg")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(math.ceil(fraction * len(ordered))) - 1
    return float(ordered[max(0, min(index, len(ordered) - 1))])


def summarize_latency_values(
    values: Sequence[float],
    *,
    bootstrap: int = 0,
    confidence: float = 0.95,
    seed: int = 42,
    source: str | None = None,
) -> Dict[str, Any]:
    """Summarise latency with an optional image-level bootstrap interval."""
    values = [float(value) for value in values]
    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p95": None,
            "min": None,
            "max": None,
            "images_per_second": None,
        }
    mean = float(statistics.mean(values))
    summary: Dict[str, Any] = {
        "count": len(values),
        "mean": mean,
        "median": float(statistics.median(values)),
        "p95": _percentile(values, 0.95),
        "min": float(min(values)),
        "max": float(max(values)),
        "images_per_second": (1000.0 / mean) if mean > 0 else None,
    }
    if source:
        summary["source"] = source
    if bootstrap > 0:
        summary["uncertainty"] = {
            "unit": "image",
            "confidence": confidence,
            "n_resamples": bootstrap,
            "seed": seed,
            "metrics": {
                "mean": bootstrap_ci(
                    values,
                    statistic="mean",
                    n_resamples=bootstrap,
                    confidence=confidence,
                    seed=seed,
                ),
                "median": bootstrap_ci(
                    values,
                    statistic="median",
                    n_resamples=bootstrap,
                    confidence=confidence,
                    seed=seed,
                ),
                "p95": bootstrap_ci(
                    values,
                    statistic=lambda sample: _percentile(sample, 0.95),
                    n_resamples=bootstrap,
                    confidence=confidence,
                    seed=seed,
                ),
            },
        }
    return summary


def summarize_latency(
    records: Sequence[Dict[str, Any]],
    *,
    bootstrap: int = 0,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    values = [
        float(record["latency_ms"])
        for record in records
        if record.get("ok") and record.get("latency_ms") is not None
    ]
    return summarize_latency_values(
        values, bootstrap=bootstrap, confidence=confidence, seed=seed
    )


def _summary_numbers(values: Sequence[float]) -> Dict[str, Any]:
    values = [float(value) for value in values]
    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p95": None,
            "min": None,
            "max": None,
        }
    return {
        "count": len(values),
        "mean": float(statistics.mean(values)),
        "median": float(statistics.median(values)),
        "p95": _percentile(values, 0.95),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _compute_records_from_predictions(
    predictions: Mapping[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Recover compute counters from archived prediction payloads."""
    records: List[Dict[str, Any]] = []
    for image, payload in sorted(predictions.items()):
        stats = payload.get("stats") or {}
        tiles = stats.get("num_tiles", stats.get("tiles_evaluated"))
        zooms = stats.get("num_zoom_windows", stats.get("zoom_crops"))
        patches = stats.get("total_patches")
        pixels = stats.get("total_pixels_processed")
        amplification = payload.get("pixel_amplification")
        if all(
            value is None
            for value in (tiles, zooms, patches, pixels, amplification)
        ):
            continue
        records.append(
            {
                "image": image,
                "ok": True,
                "tiles_evaluated": tiles,
                "zoom_crops": zooms,
                "total_patches": patches,
                "pixels_processed": pixels,
                "pixel_amplification": amplification,
            }
        )
    return records


def summarize_compute(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate detector work so comparisons can be compute-matched.

    A point estimate without this block is not an efficiency claim.  Counts are
    reported as totals and per-image distributions; the latter are what a
    matched-budget comparison should use.
    """
    rows = []
    for record in records:
        if not record.get("ok"):
            continue
        if any(
            record.get(key) is not None
            for key in (
                "total_patches",
                "tiles_evaluated",
                "zoom_crops",
                "pixels_processed",
                "pixel_amplification",
            )
        ):
            rows.append(record)
    if not rows:
        return {
            "available": False,
            "reason": (
                "no pipeline compute counters are present; the YOLF server "
                "must return per-image stats to support an efficiency claim"
            ),
        }

    def values(key: str) -> List[float]:
        return [
            float(record[key])
            for record in rows
            if record.get(key) is not None
        ]

    patches = values("total_patches")
    tiles = values("tiles_evaluated")
    zooms = values("zoom_crops")
    pixels = values("pixels_processed")
    amplification = values("pixel_amplification")
    return {
        "available": True,
        "images": len(rows),
        "detector_patches_total": int(sum(patches)) if patches else None,
        "detector_patches_per_image": _summary_numbers(patches),
        "tiles_total": int(sum(tiles)) if tiles else None,
        "tiles_per_image": _summary_numbers(tiles),
        "zoom_crops_total": int(sum(zooms)) if zooms else None,
        "zoom_crops_per_image": _summary_numbers(zooms),
        "pixels_processed_total": int(sum(pixels)) if pixels else None,
        "pixel_amplification": _summary_numbers(amplification),
        "note": (
            "Detector patches and processed pixels are the compute units. "
            "Latency is not a compute budget: it depends on the host and load."
        ),
    }


def evaluate_predictions(
    *,
    predictions: Dict[str, Dict[str, Any]],
    groundtruth: Dict[str, List[Dict[str, Any]]],
    mode: str = "map",
    eval_iou: float = 0.5,
    size_metrics: bool = False,
) -> Dict[str, Any]:
    """Compute AP/mAP and return JSON-serialisable metrics."""
    if mode not in ("map", "ap"):
        raise ValueError("mode must be 'map' or 'ap'")
    if not groundtruth:
        raise ValueError("cannot evaluate against empty ground truth")

    from yolf.evaluation import compute_ap_by_size, compute_map, evaluate_ap

    filtered = {key: groundtruth[key] for key in sorted(groundtruth)}
    filtered_predictions = {
        key: predictions.get(key, {"bounding_boxes": []}) for key in filtered
    }

    metrics: Dict[str, Any] = {
        "num_images": len(filtered),
        "num_groundtruth": sum(len(boxes) for boxes in filtered.values()),
        "num_predictions": sum(
            len(value.get("bounding_boxes", []))
            for value in filtered_predictions.values()
        ),
    }

    if mode == "map":
        map_result = compute_map(filtered_predictions, filtered)
        metrics.update(map_result)
    else:
        ap, precision, recall, f1 = evaluate_ap(
            filtered_predictions, filtered, eval_iou
        )
        metrics.update(
            {
                "AP": ap,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "iou_threshold": eval_iou,
            }
        )

    if size_metrics:
        metrics.update(
            compute_ap_by_size(filtered_predictions, filtered, eval_iou)
        )
        metrics["size_metrics_iou"] = eval_iou
        metrics["size_metric_caveat"] = (
            "AP-by-size follows the repository's COCO-area approximation; it is "
            "not a replacement for pycocotools area ranges."
        )

    # State the evaluator's limits in the artifact itself.  Two properties
    # routinely differ from leaderboard numbers: this is 101-point interpolated
    # AP, and the mean is over classes present in the evaluated sample rather
    # than over a fixed dataset class list.
    metrics["evaluator"] = "yolf.evaluation"
    metrics["evaluation_caveat"] = (
        "101-point interpolated AP computed by yolf.evaluation; mAP averages "
        "only classes present in the evaluated sample. Not pycocotools and not "
        "directly comparable to COCO leaderboard mAP."
    )
    return metrics


def bootstrap_metrics(
    *,
    predictions: Dict[str, Dict[str, Any]],
    groundtruth: Dict[str, List[Dict[str, Any]]],
    metrics: Dict[str, Any],
    mode: str,
    eval_iou: float,
    n_resamples: int,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Image-level percentile bootstrap for the headline metrics.

    Images are resampled with replacement and the evaluator is re-run on the
    resampled set.  Duplicate images receive synthetic keys so a draw that
    selects the same image twice is not silently collapsed by a dictionary.
    """
    if n_resamples < 1:
        return {
            "enabled": False,
            "reason": "bootstrap disabled",
            "n_resamples": 0,
        }
    keys = sorted(groundtruth)
    if len(keys) < 2:
        return {
            "enabled": False,
            "reason": "at least two evaluated images are required",
            "n_resamples": n_resamples,
        }
    metric_names = (
        ("mAP", "mAP50", "mAP75") if mode == "map" else (
            "AP",
            "precision",
            "recall",
            "f1",
        )
    )
    available = [name for name in metric_names if metrics.get(name) is not None]
    if not available:
        return {
            "enabled": False,
            "reason": "no headline metrics to bootstrap",
            "n_resamples": n_resamples,
        }

    estimates: Dict[str, List[float]] = {name: [] for name in available}
    for sample in bootstrap_samples(len(keys), n_resamples, seed):
        resampled_groundtruth: Dict[str, List[Dict[str, Any]]] = {}
        resampled_predictions: Dict[str, Dict[str, Any]] = {}
        for copy_index, index in enumerate(sample):
            key = keys[index]
            unique = f"{key}__bootstrap_{copy_index}"
            resampled_groundtruth[unique] = groundtruth[key]
            resampled_predictions[unique] = predictions.get(
                key, {"bounding_boxes": []}
            )
        result = evaluate_predictions(
            predictions=resampled_predictions,
            groundtruth=resampled_groundtruth,
            mode=mode,
            eval_iou=eval_iou,
            size_metrics=False,
        )
        for name in available:
            estimates[name].append(float(result[name]))

    return {
        "enabled": True,
        "unit": "image",
        "method": "percentile",
        "confidence": confidence,
        "n_resamples": n_resamples,
        "seed": seed,
        "metrics": {
            name: ci_from_estimates(
                estimates[name],
                estimate=float(metrics[name]),
                confidence=confidence,
                n_resamples=n_resamples,
                seed=seed,
            )
            for name in available
        },
        "caveat": (
            "Intervals resample evaluated images, not detections. They describe "
            "sampling variability for this manifest; they do not correct a "
            "biased protocol, a non-official split, or an unmatched compute budget."
        ),
    }


# ---------------------------------------------------------------------------
# Artifacts and ledger
# ---------------------------------------------------------------------------


def _write_json(path: Path, value: Any, *, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        if compact:
            json.dump(
                value,
                handle,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
        else:
            json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def _artifact_set(run_dir: Path) -> Dict[str, Dict[str, Any]]:
    artifacts: Dict[str, Dict[str, Any]] = {}
    for path in sorted(run_dir.iterdir()):
        if path.is_file() and not path.name.endswith(".lock"):
            artifacts[path.name] = artifact_descriptor(path, relative_to=REPO_ROOT)
            if not artifacts[path.name].get("exists"):
                artifacts[path.name]["path"] = _display_path(path)
    return artifacts


def _summary_text(
    *,
    run_id: str,
    dataset: Dict[str, Any],
    method: Dict[str, Any],
    metrics: Dict[str, Any],
    latency: Dict[str, Any],
    errors: Sequence[Dict[str, Any]],
    run_dir: Path,
    ledger: Path | None,
    protocol: Dict[str, Any] | None = None,
) -> str:
    lines = [
        "=" * 68,
        f" YOLF Benchmark Run: {run_id}",
        "=" * 68,
        f" Dataset     : {dataset.get('name')} ({dataset.get('split')})",
        f" Images      : {dataset.get('images')} "
        f"(population {dataset.get('population_size')})",
        f" Method      : {method.get('name') or method.get('variant')} "
        f"[{method.get('mode')}]",
        f" Device      : {method.get('device')}",
        f" Model       : {method.get('model')}",
    ]
    plugin = method.get("plugin") or {}
    if plugin:
        digest = str(plugin.get("sha256") or "")[:12]
        lines.append(
            f" Plugin      : {plugin.get('spec')} "
            f"({plugin.get('factory')}, sha256 {digest or 'unavailable'})"
        )
    if protocol:
        lines.append(
            f" Protocol    : {protocol.get('name')} "
            f"({str(protocol.get('sha256'))[:12]})"
        )
    uncertainty = (metrics.get("uncertainty") or {}).get("metrics") or {}
    if metrics.get("mAP") is not None:
        lines.extend(
            [
                f" mAP         : {metrics.get('mAP'):.4f}",
                f" mAP@50      : {metrics.get('mAP50'):.4f}",
                f" mAP@75      : {metrics.get('mAP75'):.4f}",
            ]
        )
        for name in ("mAP", "mAP50", "mAP75"):
            interval = uncertainty.get(name)
            if interval and interval.get("lower") is not None:
                confidence = int(round(100 * interval["confidence"]))
                lines.append(
                    f" {name:<9} CI: [{interval['lower']:.4f}, "
                    f"{interval['upper']:.4f}] ({confidence}%)"
                )
    if metrics.get("AP") is not None:
        lines.extend(
            [
                f" AP@{metrics.get('iou_threshold')} : {metrics.get('AP'):.4f}",
                f" Precision   : {metrics.get('precision'):.4f}",
                f" Recall      : {metrics.get('recall'):.4f}",
                f" F1          : {metrics.get('f1'):.4f}",
            ]
        )
        for name in ("AP", "precision", "recall", "f1"):
            interval = uncertainty.get(name)
            if interval and interval.get("lower") is not None:
                confidence = int(round(100 * interval["confidence"]))
                lines.append(
                    f" {name:<9} CI: [{interval['lower']:.4f}, "
                    f"{interval['upper']:.4f}] ({confidence}%)"
                )
    compute = metrics.get("compute") or {}
    if compute.get("available"):
        parts = []
        patches = compute.get("detector_patches_per_image") or {}
        if patches.get("mean") is not None:
            parts.append(
                f"{patches['mean']:.1f} patches/image "
                f"(p95 {patches.get('p95') or 0:.1f})"
            )
        tiles = compute.get("tiles_per_image") or {}
        if tiles.get("mean") is not None:
            parts.append(f"{tiles['mean']:.1f} tiles/image")
        if compute.get("pixels_processed_total") is not None:
            parts.append(f"{compute['pixels_processed_total']} pixels")
        amplification = (compute.get("pixel_amplification") or {}).get("mean")
        if amplification is not None:
            parts.append(f"{amplification:.2f}x amplification")
        lines.append(" Compute     : " + (", ".join(parts) or "reported"))
    if metrics.get("AP_small") is not None:
        lines.extend(
            [
                f" AP_small    : {metrics.get('AP_small'):.4f}",
                f" AP_medium   : {metrics.get('AP_medium'):.4f}",
                f" AP_large    : {metrics.get('AP_large'):.4f}",
            ]
        )
    if latency.get("mean") is not None:
        lines.extend(
            [
                f" Latency     : {latency.get('mean'):.1f} ms mean, "
                f"{latency.get('median'):.1f} ms median, "
                f"{latency.get('p95'):.1f} ms p95",
                f" Throughput  : {latency.get('images_per_second'):.2f} images/s",
            ]
        )
    lines.extend(
        [
            f" Detections  : {metrics.get('num_predictions')} "
            f"for {metrics.get('num_groundtruth')} GT objects",
            f" Failures    : {len(errors)}",
            f" Artifacts   : {_display_path(run_dir)}",
            f" Ledger      : {_display_path(ledger) if ledger else 'disabled'}",
            "=" * 68,
        ]
    )
    return "\n".join(lines)


def _sanitize_run_id(value: str) -> str:
    cleaned = RUN_ID_PATTERN.sub("-", value).strip("-._")
    # A run id is used as a directory name.  Reject traversal names rather than
    # silently redirecting a run outside ``--output-dir``.
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError(
            "run id must contain at least one letter or digit and cannot be "
            "'.' or '..'"
        )
    return cleaned


def _default_run_id(dataset: str, method: str, status: str) -> str:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return _sanitize_run_id(f"{dataset}-{method}-{status}-{stamp}")


PROTOCOL_COMPARE_FIELDS = {
    "dataset": "dataset",
    "split": "split",
    "sample_size": "sample_size",
    "seed": "seed",
    "method": "method",
    "variant": "variant",
    "preset": "preset",
    "model": "model",
    "device": "device",
    "backend": "backend",
    "provider": "provider",
    "confidence": "confidence",
    "iou_threshold": "iou_threshold",
    "base_pass_iou": "base_pass_iou",
    "fusion_iou": "global_nms_threshold",
    "gnms_mode": "gnms_mode",
    "mode": "mode",
    "eval_iou": "eval_iou",
    "size_metrics": "size_metrics",
    "bootstrap": "bootstrap",
    "bootstrap_seed": "bootstrap_seed",
    "confidence_level": "confidence_level",
    "warmup": "warmup",
}


def _protocol_overrides(
    args: argparse.Namespace, protocol: Mapping[str, Any]
) -> Dict[str, Dict[str, Any]]:
    """Compare explicitly supplied CLI values with the frozen protocol."""
    overrides: Dict[str, Dict[str, Any]] = {}
    for destination, field in PROTOCOL_COMPARE_FIELDS.items():
        explicit = getattr(args, destination, None)
        if explicit is None:
            continue
        expected = protocol.get(field)
        if destination == "method" and expected is None:
            expected = "yolf"
        if explicit != expected:
            overrides[destination] = {
                "requested": explicit,
                "protocol": expected,
            }
    return overrides


def _apply_protocol(args: argparse.Namespace) -> tuple[
    Dict[str, Any] | None, Dict[str, Any] | None
]:
    """Load, validate, and apply a protocol; return (document, metadata)."""
    value = getattr(args, "protocol", None)
    if not value:
        if args.status == "current":
            raise ValueError(
                "status=current requires --protocol; freeze a protocol before "
                "collecting citable results"
            )
        return None, None

    path = resolve_protocol_path(value)
    protocol = load_protocol(path)
    overrides = _protocol_overrides(args, protocol)

    if args.status == "current":
        if not protocol["official_split"]:
            raise ValueError(
                f"protocol {protocol['name']!r} is not an official split and "
                "cannot certify a current run"
            )
        if (
            protocol.get("method", "yolf") in ("yolf", "server")
            and protocol["model"] is None
        ):
            raise ValueError(
                "a current YOLF run requires a frozen model identifier in the "
                "protocol"
            )
        if protocol["bootstrap"] < 1:
            raise ValueError(
                "a current run requires a positive bootstrap resample count"
            )
        if args.no_hash_images:
            raise ValueError("a current run requires image hashing")
        if args.no_ledger:
            raise ValueError("a current run requires the result ledger")
        if overrides:
            details = ", ".join(
                f"{key} (requested {value['requested']!r}, "
                f"protocol {value['protocol']!r})"
                for key, value in sorted(overrides.items())
            )
            raise ValueError(
                "explicit values contradict the protocol: " + details
            )

    for destination, protocol_value in protocol_defaults(protocol).items():
        if getattr(args, destination, None) is None:
            setattr(args, destination, protocol_value)

    metadata = protocol_metadata(protocol, path)
    metadata["overrides"] = overrides
    return protocol, metadata


def run_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute one benchmark run and return its summary document."""
    if args.status not in VALID_STATUSES:
        raise ValueError(f"status must be one of {VALID_STATUSES}")

    explicit_before_protocol = {
        destination
        for destination in PROTOCOL_COMPARE_FIELDS
        if getattr(args, destination, None) is not None
    }
    protocol, protocol_meta = _apply_protocol(args)
    explicit_model = "model" in explicit_before_protocol
    args.method = str(args.method or "yolf").strip()
    plugin_mode = not is_builtin_method(args.method)
    plugin_loaded = load_plugin(args.method) if plugin_mode else None
    method_args: Dict[str, Any] = {}
    if args.method_args:
        try:
            parsed_method_args = json.loads(args.method_args)
        except json.JSONDecodeError as exc:
            raise ValueError(f"--method-args is not valid JSON: {exc}") from exc
        if not isinstance(parsed_method_args, dict):
            raise ValueError("--method-args must be a JSON object")
        method_args = parsed_method_args

    dataset_name = str(args.dataset or "visdrone")
    args.dataset = dataset_name
    args.seed = args.seed if args.seed is not None else 42
    args.variant = args.variant or "base"
    args.mode = args.mode or "map"
    args.eval_iou = args.eval_iou if args.eval_iou is not None else 0.5
    args.size_metrics = bool(args.size_metrics)
    args.bootstrap = args.bootstrap if args.bootstrap is not None else 0
    args.bootstrap_seed = (
        args.bootstrap_seed if args.bootstrap_seed is not None else 42
    )
    args.confidence_level = (
        args.confidence_level if args.confidence_level is not None else 0.95
    )
    args.warmup = args.warmup if args.warmup is not None else 0
    split = args.split or infer_split(dataset_name, args.data_dir)
    args.split = split

    images_dir = args.images_dir
    if not images_dir and args.data_dir:
        discovered = infer_images_dir(dataset_name, args.data_dir, split)
        if discovered is not None:
            images_dir = str(discovered)
    if not images_dir:
        raise ValueError(
            "YOLF benchmarking requires an image directory; pass --images-dir "
            "or --data-dir with a discoverable images folder"
        )

    manifest = build_image_manifest(
        images_dir,
        sample_size=args.sample_size,
        seed=args.seed,
        hash_images=not args.no_hash_images,
    )

    groundtruth: Dict[str, List[Dict[str, Any]]] = {}
    gt_source: Dict[str, Any] = {}
    if args.data_dir or args.gt_json:
        groundtruth, gt_source = load_groundtruth(
            dataset=dataset_name,
            data_dir=args.data_dir,
            gt_json=args.gt_json,
        )

    if protocol is not None and args.status == "current":
        selected_count = int(manifest.get("selected_count") or 0)
        min_images = int(protocol["min_images"])
        if selected_count < min_images:
            raise ValueError(
                f"current run selected {selected_count} images but protocol "
                f"{protocol['name']!r} requires at least {min_images}"
            )

    key_mapping, missing_gt, unmatched_gt = align_manifest_to_groundtruth(
        manifest, groundtruth
    )
    if not key_mapping and groundtruth:
        raise ValueError(
            "no manifest images match the ground-truth keys; check --images-dir"
        )
    # Evaluate only the sampled images.  Otherwise unsampled GT would be
    # counted as false negatives, which is a silent and severe bias.
    evaluated_groundtruth: Dict[str, List[Dict[str, Any]]] = {
        key: groundtruth[key] for key in sorted(set(key_mapping.values()))
    }
    if not evaluated_groundtruth:
        raise ValueError(
            "evaluation needs ground truth for at least one selected image; "
            "pass --data-dir or --gt-json"
        )

    methods = {
        "server": args.api_url is not None or args.method.lower() == "server",
    }
    if plugin_mode and args.api_url is not None:
        raise ValueError("--method plugin cannot be combined with --api-url")
    if args.method.lower() == "server" and args.api_url is None:
        raise ValueError("--method server requires --api-url")

    params: Dict[str, Any] = (
        protocol_params(protocol) if protocol is not None else {}
    )
    if args.params_file:
        with open(args.params_file, encoding="utf-8-sig") as handle:
            params.update(json.load(handle))
    if args.params:
        inline = json.loads(args.params)
        if not isinstance(inline, dict):
            raise ValueError("--params must be a JSON object")
        params.update(inline)

    explicit = {
        "confidence": args.confidence,
        "iou_threshold": args.iou_threshold,
        "base_pass_iou": args.base_pass_iou,
        "global_nms_threshold": args.fusion_iou,
        "gnms_mode": args.gnms_mode,
    }
    for key, value in explicit.items():
        if value is not None:
            params[key] = value
    if args.preset:
        params["preset"] = args.preset
    elif "preset" not in params and args.variant in ("base", "a", "s"):
        params.setdefault("preset", None)

    if protocol is not None and protocol_meta is not None:
        declared = protocol_params(protocol)
        for key, expected in declared.items():
            if key in params and params[key] != expected:
                protocol_meta["overrides"][f"params.{key}"] = {
                    "requested": params[key],
                    "protocol": expected,
                }
        # Inference keys are part of the top-level protocol document; anything
        # else is an undeclared change to the experiment.
        allowed_params = set(declared) | {
            "confidence",
            "iou_threshold",
            "base_pass_iou",
            "global_nms_threshold",
            "gnms_mode",
            "preset",
        }
        extra = sorted(set(params) - allowed_params)
        if extra:
            protocol_meta["unprotocoled_params"] = extra
        if args.status == "current" and (
            protocol_meta["overrides"] or extra
        ):
            details = ", ".join(
                sorted(
                    list(protocol_meta["overrides"])
                    + [f"undeclared param {key}" for key in extra]
                )
            )
            raise ValueError(
                "current run changes parameters outside the protocol: " + details
            )

    if args.method_name:
        method_name = args.method_name
    elif plugin_loaded is not None:
        method_name = plugin_loaded.name
    else:
        method_name = f"yolf-{args.variant}"
    run_id = args.run_id or _default_run_id(dataset_name, method_name, args.status)
    run_id = _sanitize_run_id(run_id)
    run_dir = Path(args.output_dir or DEFAULT_RUNS_DIR) / run_id
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(
            f"run directory already exists and is not empty: {run_dir}. "
            "Choose a new --run-id or remove the old directory."
        )
    run_dir.mkdir(parents=True, exist_ok=True)

    ledger_target = None if args.no_ledger else ledger_path(args.ledger)
    if ledger_target is not None:
        report = verify_ledger(ledger_target)
        if not report["ok"]:
            raise RuntimeError(
                "refusing to append to a corrupt ledger: "
                + "; ".join(report["errors"])
            )

    resolved_model = args.model or os.environ.get("YOLF_MODEL", "yolov8x.pt")
    model_search_dirs = [
        REPO_ROOT,
        REPO_ROOT / "weights",
        os.environ.get("YOLF_WEIGHTS_DIR", ""),
    ]
    provenance = collect_provenance(
        repo_root=REPO_ROOT,
        # A remote YOLF server may use a different checkpoint than this client;
        # record its reported model in the server branch instead of guessing.
        model=(
            (args.model if explicit_model else None)
            if methods["server"]
            else (None if plugin_mode else resolved_model)
        ),
        model_search_dirs=model_search_dirs,
        device=args.device,
        # Importing torch initializes CUDA on some systems; that is wasted work
        # for remote-server and user-plugin benchmarking, where the method owns
        # its own runtime.
        include_torch=not (methods["server"] or plugin_mode),
        command=getattr(
            args,
            "_benchmark_command",
            [sys.executable, "-m", "benchmarks", "run"],
        ),
    )
    provenance["run"] = {
        "run_id": run_id,
        "status": args.status,
        "notes": args.notes,
        "protocol": protocol_meta,
        "dataset": {
            "name": dataset_name,
            "split": split,
            "data_dir": args.data_dir,
            "gt_json": args.gt_json,
            "manifest_sha256": manifest.get("sha256"),
            "groundtruth": gt_source,
            # Never inline an entire dataset's worth of names: a sampled run
            # would otherwise copy tens of thousands of untouched GT keys into
            # every provenance document and ledger entry.
            "images_without_groundtruth": len(missing_gt),
            "images_without_groundtruth_examples": missing_gt[:20],
            "groundtruth_outside_manifest": len(unmatched_gt),
            "groundtruth_outside_manifest_examples": unmatched_gt[:20],
        },
        "evaluation": {
            "mode": args.mode,
            "eval_iou": args.eval_iou,
            "size_metrics": bool(args.size_metrics),
            "label_namespace": "coco",
            "bootstrap": args.bootstrap,
            "bootstrap_seed": args.bootstrap_seed,
            "confidence_level": args.confidence_level,
        },
        "requested_params": params,
        "method_spec": args.method,
        "method_args": method_args,
    }

    method: Dict[str, Any]
    errors: List[Dict[str, Any]]
    records: List[Dict[str, Any]]
    predictions: Dict[str, Dict[str, Any]]

    if methods["server"]:
        predictions, errors, records, method = run_server(
            manifest=manifest,
            images_dir=images_dir,
            api_url=args.api_url,
            params=params,
            api_key=args.api_key or os.environ.get("YOLF_SERVER_API_KEY"),
            timeout=args.timeout,
            variant=args.variant,
            warmup=args.warmup,
        )
        # The server reports its checkpoint in ``/info``; record that
        # instead of this client's default model identifier.
        provenance["model"] = (
            model_provenance(method["model"], search_dirs=model_search_dirs)
            if method.get("model")
            else None
        )
        if provenance["model"] is None:
            provenance.pop("model", None)
    elif plugin_mode:
        plugin_cfg = plugin_config(
            dataset=dataset_name,
            split=split,
            images_dir=str(images_dir),
            device=args.device,
            model=args.model,
            params=params,
            method_args=method_args,
        )
        plugin_cfg["method"] = args.method
        predictions, errors, records, method = run_plugin_method(
            manifest=manifest,
            images_dir=images_dir,
            method_spec=args.method,
            method_args=method_args,
            config=plugin_cfg,
            warmup=args.warmup,
            loaded=plugin_loaded,
        )
        if method.get("model"):
            provenance["model"] = model_provenance(
                method["model"], search_dirs=model_search_dirs
            )
        else:
            provenance.pop("model", None)
    else:
        if args.variant not in ("base", "a", "s"):
            raise ValueError("variant must be base, a, or s")
        predictions, errors, records, method = run_in_process(
            manifest=manifest,
            images_dir=images_dir,
            variant=args.variant,
            model=resolved_model,
            device=args.device,
            params=params,
            warmup=args.warmup,
            backend=args.backend,
            provider=args.provider,
        )

    predictions, dropped = _filter_to_groundtruth(
        predictions, evaluated_groundtruth, key_mapping
    )
    method["name"] = method_name
    method["prediction_images_dropped_without_gt"] = dropped

    latency = summarize_latency(
        records,
        bootstrap=args.bootstrap,
        confidence=args.confidence_level,
        seed=args.bootstrap_seed,
    )

    metrics = evaluate_predictions(
        predictions=predictions,
        groundtruth=evaluated_groundtruth,
        mode=args.mode,
        eval_iou=args.eval_iou,
        size_metrics=args.size_metrics,
    )
    metrics["uncertainty"] = bootstrap_metrics(
        predictions=predictions,
        groundtruth=evaluated_groundtruth,
        metrics=metrics,
        mode=args.mode,
        eval_iou=args.eval_iou,
        n_resamples=args.bootstrap,
        confidence=args.confidence_level,
        seed=args.bootstrap_seed,
    )
    compute_records = list(records) or _compute_records_from_predictions(
        predictions
    )
    metrics["compute"] = summarize_compute(compute_records)
    if protocol is not None:
        budget = (protocol.get("compute") or {}).get("max_patches_per_image")
        measured = (
            metrics["compute"].get("detector_patches_per_image") or {}
        ).get("mean")
        if budget is not None and measured is not None and measured > budget:
            message = (
                f"mean detector patches per image {measured:.2f} exceeds the "
                f"protocol ceiling {budget}"
            )
            if args.status == "current":
                raise ValueError(message)
            metrics["compute"]["protocol_warning"] = message
    metrics["latency_ms"] = latency
    metrics["failures"] = len(errors)
    if method.get("label_canonicalization_renames"):
        metrics["label_canonicalization_renames"] = method[
            "label_canonicalization_renames"
        ]

    dataset_record = {
        "name": dataset_name,
        "split": split,
        "images": manifest.get("selected_count"),
        "population_size": manifest.get("population_size"),
        "manifest_sha256": manifest.get("sha256"),
        "groundtruth_sha256": gt_source.get("sha256"),
        "groundtruth_images": len(evaluated_groundtruth),
        "groundtruth_objects": sum(
            len(boxes) for boxes in evaluated_groundtruth.values()
        ),
        "groundtruth_source_images": len(groundtruth),
        "groundtruth_source_objects": sum(
            len(boxes) for boxes in groundtruth.values()
        ),
        "groundtruth_outside_manifest": len(unmatched_gt),
        "images_without_groundtruth": len(missing_gt),
        "sampling": manifest.get("sampling"),
    }
    provenance["method"] = method
    provenance["dataset"] = dataset_record
    provenance["metrics"] = metrics

    _write_json(run_dir / "manifest.json", manifest)
    _write_json(run_dir / "provenance.json", provenance)
    _write_json(run_dir / "predictions.json", predictions, compact=True)
    _write_json(run_dir / "metrics.json", metrics)
    if errors:
        _write_json(run_dir / "errors.json", errors)

    summary = _summary_text(
        run_id=run_id,
        dataset=dataset_record,
        method=method,
        metrics=metrics,
        latency=latency,
        errors=errors,
        run_dir=run_dir,
        ledger=ledger_target,
        protocol=protocol_meta,
    )
    (run_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")

    ledger_entry = None
    if ledger_target is not None:
        artifacts = _artifact_set(run_dir)
        ledger_entry = append_entry(
            {
                "run_id": run_id,
                "created_at": utc_now(),
                "status": args.status,
                "dataset": dataset_record,
                "method": method,
                "protocol": protocol_meta,
                "evaluation": provenance["run"]["evaluation"],
                "metrics": metrics,
                "git": provenance.get("git"),
                "versions": provenance.get("dependencies"),
                "device": method.get("device"),
                "artifacts": artifacts,
                "run_dir": _display_path(run_dir),
                "provenance_sha256": sha256_json(provenance),
                "notes": args.notes,
            },
            ledger_target,
        )

    document = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "status": args.status,
        "dataset": dataset_record,
        "method": method,
        "protocol": protocol_meta,
        "metrics": metrics,
        "ledger": None if ledger_entry is None else {
            "path": str(ledger_target),
            "sequence": ledger_entry["sequence"],
            "entry_sha256": ledger_entry["entry_sha256"],
        },
    }
    # ``run.json`` is written after the ledger append because it contains the
    # ledger sequence and digest; it is therefore intentionally absent from the
    # ledger's own artifact list.  Every other artifact is hashed in the entry.
    _write_json(run_dir / "run.json", document)
    return document


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks run",
        description=(
            "Run a reproducible YOLF benchmark and append it to the hash-chained "
            "ledger.  Numbers are not citable unless status is 'current'."
        ),
    )
    data = parser.add_argument_group("dataset")
    data.add_argument(
        "--dataset",
        default=None,
        choices=["visdrone", "dota", "xview", "tinyperson"],
        help="Dataset name (default: visdrone or the protocol value)",
    )
    data.add_argument("--data-dir", default=None, help="Dataset root directory")
    data.add_argument(
        "--gt-json",
        default=None,
        help="Pre-exported ground-truth JSON (alternative to --data-dir)",
    )
    data.add_argument(
        "--images-dir",
        default=None,
        help="Image directory (inferred from --data-dir when omitted)",
    )
    data.add_argument("--split", default=None, help="Dataset split (default: inferred)")
    data.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Deterministic random sample size (default: all images)",
    )
    data.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Sampling seed (default: 42 or the protocol value)",
    )
    data.add_argument(
        "--no-hash-images",
        action="store_true",
        help="Skip per-image SHA-256 hashing (faster, weaker provenance)",
    )
    method = parser.add_argument_group("method")
    method.add_argument(
        "--method",
        default=None,
        help=(
            "Built-in 'yolf' (default), 'server', or a user method: a name in "
            "benchmarks/methods/<name>.py, a path, or module:factory"
        ),
    )
    method.add_argument(
        "--method-args",
        default=None,
        help="JSON object passed to a user method's create_method(config)",
    )
    method.add_argument(
        "--variant",
        choices=["base", "a", "s"],
        default=None,
        help="YOLF pipeline variant (default: base or the protocol value)",
    )
    method.add_argument(
        "--model",
        default=None,
        help="YOLF checkpoint path or identifier (default: $YOLF_MODEL or yolov8x.pt)",
    )
    method.add_argument("--device", default=None, help="Device override, e.g. cuda:0")
    method.add_argument(
        "--backend",
        default=None,
        help="Inference backend: auto, ultralytics, onnxruntime, tensorrt, openvino, rknn",
    )
    method.add_argument(
        "--provider",
        default=None,
        help="ONNX Runtime provider: cpu, cuda, tensorrt, openvino, dml, coreml, qnn, rocm",
    )
    method.add_argument("--preset", default=None, help="Named preset, e.g. campaign_v3")
    method.add_argument(
        "--protocol",
        default=None,
        help="Frozen protocol name or JSON path (required for --status current)",
    )
    method.add_argument("--params", default=None, help="JSON object of extra parameters")
    method.add_argument("--params-file", default=None, help="JSON file of extra parameters")
    method.add_argument("--confidence", type=float, default=None)
    method.add_argument(
        "--iou-threshold",
        type=float,
        default=None,
        help="Detector NMS IoU (not the evaluation IoU)",
    )
    method.add_argument("--base-pass-iou", type=float, default=None)
    method.add_argument(
        "--fusion-iou",
        type=float,
        default=None,
        help="Fusion/global NMS IoU (alias: fusion_iou_threshold)",
    )
    method.add_argument(
        "--gnms-mode",
        default=None,
        help="Centrality kernel, e.g. gaussian, corridor, projection, distance",
    )
    method.add_argument(
        "--method-name",
        default=None,
        help=(
            "Run label recorded in the ledger (default: yolf-<variant>, or the "
            "plugin name)"
        ),
    )

    runtime = parser.add_argument_group("runtime")
    runtime.add_argument("--api-url", default=None, help="Benchmark a running server")
    runtime.add_argument("--api-key", default=None, help="Bearer token for --api-url")
    runtime.add_argument("--timeout", type=float, default=300.0, help="HTTP timeout seconds")
    runtime.add_argument(
        "--warmup",
        type=int,
        default=None,
        help="Untimed warmup iterations on the first N images",
    )

    evaluation = parser.add_argument_group("evaluation")
    evaluation.add_argument(
        "--mode",
        choices=["map", "ap"],
        default=None,
        help="mAP across IoU or single AP (default: map or the protocol value)",
    )
    evaluation.add_argument(
        "--eval-iou",
        type=float,
        default=None,
        help="Evaluation IoU for --mode ap and size metrics (default: 0.5)",
    )
    evaluation.add_argument(
        "--size-metrics", action="store_true", default=None
    )
    evaluation.add_argument(
        "--bootstrap",
        type=int,
        default=None,
        help=(
            "Image-level bootstrap resamples for confidence intervals "
            "(default: 0, or the protocol value)"
        ),
    )
    evaluation.add_argument(
        "--bootstrap-seed",
        type=int,
        default=None,
        help="Bootstrap seed (default: 42 or the protocol value)",
    )
    evaluation.add_argument(
        "--confidence-level",
        type=float,
        default=None,
        help="Confidence level for intervals (default: 0.95)",
    )

    output = parser.add_argument_group("output")
    output.add_argument("--output-dir", default=None, help="Run directory root")
    output.add_argument("--run-id", default=None, help="Explicit run identifier")
    output.add_argument(
        "--ledger",
        default=None,
        help=f"Ledger path (default: {DEFAULT_LEDGER})",
    )
    output.add_argument("--no-ledger", action="store_true", help="Do not append a ledger entry")
    output.add_argument(
        "--status",
        choices=list(VALID_STATUSES),
        default="development",
        help="Evidence status (default: development; only 'current' is citable)",
    )
    output.add_argument("--notes", default=None, help="Free-form note stored in the ledger")
    output.add_argument("--json", action="store_true", help="Print the run document as JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    forwarded = list(argv) if argv is not None else sys.argv[1:]
    args = parser.parse_args(forwarded)
    args._benchmark_command = [
        sys.executable,
        "-m",
        "benchmarks",
        "run",
        *forwarded,
    ]
    try:
        document = run_benchmark(args)
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        print(f"benchmark failed: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(document, indent=2, sort_keys=True))
    else:
        summary_path = Path(document["run_dir"]) / "summary.txt"
        print(summary_path.read_text(encoding="utf-8"), end="")
        ledger = document.get("ledger")
        if ledger:
            print(
                f"Ledger entry: {ledger['sequence']} "
                f"({ledger['entry_sha256'][:12]})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
