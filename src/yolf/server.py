# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for the full license text.

"""YOLF REST API server.

The server exposes the Python API over HTTP for container and standalone
deployments.  It deliberately treats every request field and uploaded filename
as untrusted input:

* request bodies are capped (``YOLF_MAX_UPLOAD_BYTES``),
* remote image URLs and server-local paths are denied unless explicitly enabled
  (``YOLF_ALLOW_REMOTE_IMAGES`` / ``YOLF_ALLOW_LOCAL_PATHS``),
* remote hosts are resolved and screened against loopback, private, link-local,
  reserved, and multicast ranges,
* optional bearer-token authentication is available through
  ``YOLF_SERVER_API_KEY``,
* per-client sliding-window rate limiting is available through
  ``YOLF_SERVER_RATE_LIMIT`` (requests per minute; ``0`` disables it).

Parameter precedence is: server startup defaults -> query string -> form fields
-> JSON body.  Later layers win, and both canonical names and historical
aliases are accepted.  See :mod:`yolf.params` for the canonical spelling.

Security note: ``fetch_remote_image`` uses single-resolution DNS-pinned
connections to prevent DNS rebinding (TOCTOU) SSRF.  Run the server with
``allow_remote_images=False`` (the default) whenever remote image input is not
required.
"""

from __future__ import annotations

import base64
import binascii
import hmac
import io
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, Mapping, Optional, Tuple

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request
from PIL import Image

from yolf import __version__
from yolf.api import SCHEMA_VERSION, YOLF, DetectionResult
from yolf.common.device import get_device_info
from yolf.common.image_loader import fetch_remote_image
from yolf.common.logger import get_logger, log_inference_summary, log_server_request
from yolf.common.weights import resolve_model_weights
from yolf.errors import (
    ConfigurationError,
    InvalidImageError,
    ServerRuntimeError,
    YOLFError,
)
from yolf.params import (
    KNOWN_HYPERPARAM_KEYS,
    add_hyperparameter_args,
    extract_hyperparameters,
    extract_params_from_dict,
    normalize_params,
    parse_param_value,
    to_bool,
)

logger = get_logger("yolf.server")

#: Default maximum request-body size (32 MiB).  Override with
#: ``YOLF_MAX_UPLOAD_BYTES`` or ``create_app(max_upload_bytes=...)``.
DEFAULT_MAX_UPLOAD_BYTES = 32 * 1024 * 1024

#: Default maximum decoded image size (100 megapixels).
DEFAULT_MAX_IMAGE_PIXELS = 100_000_000

#: Request paths that never require authentication or rate limiting.
PUBLIC_PATHS = frozenset({"/health"})


def resolve_model_path(model_identifier: Any, weights_dir: Optional[str] = None) -> Any:
    """Resolve model path against local paths, volume mounts, and weights folder.

    Kept as a public helper for backwards compatibility with callers that used
    the old server module directly.
    """
    return resolve_model_weights(model_identifier, weights_dir=weights_dir)


# ---------------------------------------------------------------------------
# Error helpers
# ---------------------------------------------------------------------------
def _json_error(
    message: str,
    code: str,
    status_code: int,
    *,
    remediation: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
) -> Tuple[Response, int]:
    """Build the structured JSON error envelope used by the REST server."""
    return (
        jsonify(
            {
                "error": {
                    "type": "ServerError",
                    "code": code,
                    "message": message,
                    "details": details or {},
                    "remediation": remediation
                    or "Consult the YOLF documentation for request examples.",
                },
                "status": "error",
                "success": False,
            }
        ),
        status_code,
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _metric_label(value: Any) -> str:
    """Escape a Prometheus label value."""
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace('"', '\\"')
    )


class ServerMetrics:
    """Thread-safe, dependency-free Prometheus text-format metrics."""

    def __init__(self, variant: str, device: str) -> None:
        self.variant = str(variant)
        self.device = str(device)
        self.started_at = time.monotonic()
        self._lock = threading.Lock()
        self._requests: Dict[Tuple[str, str, str], int] = {}
        self._inference_total = 0
        self._inference_errors = 0
        self._detections_total = 0
        self._latency_sum = 0.0
        self._latency_count = 0
        self._info_labels = (
            f'yolf_server_info{{version="{_metric_label(__version__)}",'
            f'variant="{_metric_label(self.variant)}",'
            f'device="{_metric_label(self.device)}"}} 1'
        )

    def record_request(self, method: str, endpoint: str, status: int) -> None:
        key = (str(method), str(endpoint), str(status))
        with self._lock:
            self._requests[key] = self._requests.get(key, 0) + 1

    def record_inference(
        self, latency_seconds: float, detections: int, success: bool = True
    ) -> None:
        with self._lock:
            self._inference_total += 1
            if not success:
                self._inference_errors += 1
            else:
                self._detections_total += max(0, int(detections))
            self._latency_sum += max(0.0, float(latency_seconds))
            self._latency_count += 1

    def render(self) -> str:
        with self._lock:
            requests = dict(self._requests)
            inference_total = self._inference_total
            inference_errors = self._inference_errors
            detections_total = self._detections_total
            latency_sum = self._latency_sum
            latency_count = self._latency_count
        uptime = max(0.0, time.monotonic() - self.started_at)
        lines = [
            "# HELP yolf_server_info Build and runtime information.",
            "# TYPE yolf_server_info gauge",
            self._info_labels,
            "# HELP yolf_server_uptime_seconds Seconds since server startup.",
            "# TYPE yolf_server_uptime_seconds gauge",
            f"yolf_server_uptime_seconds {uptime:.3f}",
            "# HELP yolf_server_requests_total HTTP requests processed.",
            "# TYPE yolf_server_requests_total counter",
        ]
        for (method, endpoint, status), count in sorted(requests.items()):
            lines.append(
                f'yolf_server_requests_total{{method="{_metric_label(method)}",'
                f'endpoint="{_metric_label(endpoint)}",'
                f'status="{_metric_label(status)}"}} {count}'
            )
        lines.extend(
            [
                "# HELP yolf_inference_requests_total Inference requests started.",
                "# TYPE yolf_inference_requests_total counter",
                f"yolf_inference_requests_total {inference_total}",
                "# HELP yolf_inference_errors_total Inference requests that failed.",
                "# TYPE yolf_inference_errors_total counter",
                f"yolf_inference_errors_total {inference_errors}",
                "# HELP yolf_detections_total Detections returned to clients.",
                "# TYPE yolf_detections_total counter",
                f"yolf_detections_total {detections_total}",
                "# HELP yolf_inference_latency_seconds End-to-end inference latency.",
                "# TYPE yolf_inference_latency_seconds summary",
                f"yolf_inference_latency_seconds_sum {latency_sum:.6f}",
                f"yolf_inference_latency_seconds_count {latency_count}",
            ]
        )
        return "\n".join(lines) + "\n"


class SlidingWindowRateLimiter:
    """Per-key sliding-window limiter (requests per minute)."""

    def __init__(self, limit: int, window_seconds: float = 60.0) -> None:
        self.limit = max(0, int(limit))
        self.window_seconds = float(window_seconds)
        self._lock = threading.Lock()
        self._events: Dict[str, Deque[float]] = {}

    def check(self, key: str) -> Tuple[bool, float]:
        """Return ``(allowed, retry_after_seconds)``."""
        if self.limit <= 0:
            return True, 0.0
        now = time.monotonic()
        cutoff = now - self.window_seconds
        key = str(key)
        with self._lock:
            events = self._events.get(key)
            if events is None:
                events = deque()
                self._events[key] = events
            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= self.limit:
                retry_after = max(0.0, self.window_seconds - (now - events[0]))
                return False, retry_after
            events.append(now)
            # Opportunistically drop idle keys so a long-lived server does not
            # accumulate one deque per client address forever.
            while len(self._events) > 4096:
                stale = [
                    k for k, q in self._events.items() if not q or q[-1] <= cutoff
                ]
                for k in stale:
                    self._events.pop(k, None)
                if len(self._events) > 4096:
                    self._events.pop(next(iter(self._events)), None)
            return True, 0.0


# ---------------------------------------------------------------------------
# Input security helpers
# ---------------------------------------------------------------------------
def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return to_bool(raw, default=default)


def _validate_image_size(image: np.ndarray, max_pixels: int) -> None:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise InvalidImageError(
            "Decoded image is empty.",
            code="EMPTY_IMAGE",
            remediation="Provide a non-empty JPEG, PNG, or BMP image.",
        )
    if image.ndim < 2:
        raise InvalidImageError(
            "Decoded image has an invalid shape.",
            code="INVALID_IMAGE_SHAPE",
            details={"shape": list(image.shape)},
        )
    height, width = int(image.shape[0]), int(image.shape[1])
    if height <= 0 or width <= 0:
        raise InvalidImageError(
            "Decoded image has zero dimensions.",
            code="EMPTY_IMAGE",
            details={"width": width, "height": height},
        )
    if max_pixels > 0 and height * width > max_pixels:
        raise InvalidImageError(
            f"Image is too large: {width}x{height} exceeds the "
            f"{max_pixels} pixel server limit.",
            code="IMAGE_TOO_LARGE",
            details={"width": width, "height": height, "max_pixels": max_pixels},
            remediation=(
                "Resize the image before upload or raise YOLF_MAX_IMAGE_PIXELS "
                "after reviewing the server's memory budget. See "
                "SECURITY.md (Upload and pixel limits)."
            ),
            status_code=413,
        )


def _decode_image_bytes(
    data: bytes,
    *,
    max_pixels: int,
    source_desc: str,
    max_bytes: Optional[int] = None,
) -> np.ndarray:
    if not data:
        raise InvalidImageError(
            f"Empty image payload from {source_desc}.",
            code="EMPTY_IMAGE",
            remediation="Provide a non-empty JPEG, PNG, or BMP image.",
        )
    if max_bytes and len(data) > max_bytes:
        raise InvalidImageError(
            f"Image payload from {source_desc} exceeds the "
            f"{max_bytes} byte limit.",
            code="IMAGE_TOO_LARGE",
            details={"bytes": len(data), "max_bytes": max_bytes},
            status_code=413,
        )
    if max_pixels:
        try:
            with Image.open(io.BytesIO(data)) as probe:
                width, height = probe.size
        except Image.DecompressionBombError as exc:
            raise InvalidImageError(
                "Image payload exceeds the server pixel limit.",
                code="IMAGE_TOO_LARGE",
                details={"max_pixels": max_pixels},
                status_code=413,
            ) from exc
        except Exception:
            pass
        else:
            if width * height > max_pixels:
                raise InvalidImageError(
                    "Image payload exceeds the server pixel limit.",
                    code="IMAGE_TOO_LARGE",
                    details={
                        "width": width,
                        "height": height,
                        "max_pixels": max_pixels,
                    },
                    status_code=413,
                )
    nparr = np.frombuffer(data, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise InvalidImageError(
            f"Failed to decode image binary payload from {source_desc}.",
            code="IMAGE_DECODE_FAILED",
            details={"source": source_desc, "bytes": len(data)},
            remediation="Ensure the payload is a valid, uncorrupted JPEG, PNG, or BMP image.",
        )
    _validate_image_size(image, max_pixels)
    return image


def _decode_base64_image(
    raw: str, *, max_pixels: int, max_bytes: Optional[int] = None
) -> np.ndarray:
    text = raw.strip()
    if max_bytes and max_bytes > 0 and len(text) > (max_bytes * 2) + 256:
        raise InvalidImageError(
            "Base64 image payload exceeds the server byte limit.",
            code="IMAGE_TOO_LARGE",
            details={"max_bytes": max_bytes},
            status_code=413,
        )
    if text.startswith("data:"):
        if ";base64," not in text:
            raise InvalidImageError(
                "Malformed data URL: expected ';base64,' separator.",
                code="BASE64_DECODE_FAILED",
            )
        text = text.split(";base64,", 1)[1]
    # RFC 4648 permits line breaks in encoded data, but not arbitrary
    # characters. Strip whitespace, then validate the alphabet strictly.
    text = "".join(text.split())
    if max_bytes and max_bytes > 0 and len(text) > (max_bytes * 4 // 3) + 4:
        raise InvalidImageError(
            "Base64 image payload exceeds the server byte limit.",
            code="IMAGE_TOO_LARGE",
            details={"max_bytes": max_bytes},
            status_code=413,
        )
    try:
        data = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidImageError(
            f"Base64 image decode failed: {exc}",
            code="BASE64_DECODE_FAILED",
            details={"error": str(exc)},
            remediation="Ensure image is valid RFC 4648 base64-encoded image data.",
        ) from exc
    return _decode_image_bytes(
        data,
        max_pixels=max_pixels,
        source_desc="base64_string",
        max_bytes=max_bytes,
    )


def _validate_local_path(
    path_value: Any,
    input_dir: Optional[str],
    *,
    max_pixels: int = 0,
    max_bytes: int = 0,
) -> str:
    if not isinstance(path_value, (str, os.PathLike)):
        raise ConfigurationError(
            "image_path must be a filesystem path string.",
            code="INVALID_IMAGE_PATH",
            details={"type": type(path_value).__name__},
        )
    raw = os.fspath(path_value)
    if not raw.strip():
        raise ConfigurationError(
            "image_path may not be empty.",
            code="INVALID_IMAGE_PATH",
        )
    if "\x00" in raw:
        raise ServerRuntimeError(
            "Local image paths may not contain NUL bytes.",
            code="LOCAL_PATH_DISABLED",
            status_code=403,
            remediation="Send image bytes instead of a local filesystem path.",
        )
    basepath = os.path.realpath(os.path.expanduser(input_dir or os.getcwd()))
    base_prefix = basepath.rstrip(os.sep) + os.sep
    expanded = os.path.expanduser(raw)
    fullpath = os.path.normpath(
        expanded if os.path.isabs(expanded) else os.path.join(basepath, expanded)
    )
    if not fullpath.startswith(basepath):
        raise ServerRuntimeError(
            "Requested image path is outside the configured input directory.",
            code="LOCAL_PATH_OUTSIDE_INPUT_DIR",
            details={"input_dir": basepath},
            status_code=403,
            remediation=(
                "Place the image inside YOLF_SERVER_INPUT_DIR or upload "
                "it. See SECURITY.md (Local path inputs)."
            ),
        )
    if fullpath != basepath and not fullpath.startswith(base_prefix):
        raise ServerRuntimeError(
            "Requested image path is outside the configured input directory.",
            code="LOCAL_PATH_OUTSIDE_INPUT_DIR",
            details={"input_dir": basepath},
            status_code=403,
            remediation=(
                "Place the image inside YOLF_SERVER_INPUT_DIR or upload "
                "it. See SECURITY.md (Local path inputs)."
            ),
        )
    resolved_str = os.path.realpath(fullpath)
    if not resolved_str.startswith(basepath):
        raise ServerRuntimeError(
            "Requested image path is outside the configured input directory.",
            code="LOCAL_PATH_OUTSIDE_INPUT_DIR",
            details={"input_dir": basepath},
            status_code=403,
            remediation=(
                "Place the image inside YOLF_SERVER_INPUT_DIR or upload "
                "it. See SECURITY.md (Local path inputs)."
            ),
        )
    if resolved_str != basepath and not resolved_str.startswith(base_prefix):
        raise ServerRuntimeError(
            "Requested image path is outside the configured input directory.",
            code="LOCAL_PATH_OUTSIDE_INPUT_DIR",
            details={"input_dir": basepath},
            status_code=403,
            remediation=(
                "Place the image inside YOLF_SERVER_INPUT_DIR or upload "
                "it. See SECURITY.md (Local path inputs)."
            ),
        )
    resolved = Path(resolved_str)
    if not resolved.is_file():
        raise InvalidImageError(
            "Local image path does not exist or is not a file.",
            code="IMAGE_NOT_FOUND",
            details={"path": _safe_log_value(path_value)},
            remediation="Verify the path or upload the image bytes.",
        )
    if max_bytes and resolved.stat().st_size > max_bytes:
        raise InvalidImageError(
            "Local image file exceeds the server byte limit.",
            code="IMAGE_TOO_LARGE",
            details={"max_bytes": max_bytes},
            status_code=413,
        )
    if max_pixels:
        try:
            with Image.open(resolved) as probe:
                width, height = probe.size
        except Image.DecompressionBombError as exc:
            raise InvalidImageError(
                "Local image exceeds the server pixel limit.",
                code="IMAGE_TOO_LARGE",
                details={"max_pixels": max_pixels},
                status_code=413,
            ) from exc
        except Exception:
            pass
        else:
            if width * height > max_pixels:
                raise InvalidImageError(
                    "Local image exceeds the server pixel limit.",
                    code="IMAGE_TOO_LARGE",
                    details={
                        "width": width,
                        "height": height,
                        "max_pixels": max_pixels,
                    },
                    status_code=413,
                )
    return str(resolved)


def _source_from_mapping(
    mapping: Mapping[str, Any],
    *,
    allow_local_paths: bool,
    allow_remote_images: bool,
    input_dir: Optional[str],
    allowed_hosts: Iterable[str],
    max_pixels: int,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> Tuple[Optional[Any], str]:
    """Extract an image source from JSON/form fields with security guards."""
    if mapping.get("image_path"):
        if not allow_local_paths:
            raise ServerRuntimeError(
                "Server-local image paths are disabled.",
                code="LOCAL_PATHS_DISABLED",
                status_code=403,
                remediation=(
                    "Upload image bytes, or restart with "
                    "YOLF_ALLOW_LOCAL_PATHS=1 and a restricted "
                    "YOLF_SERVER_INPUT_DIR. See SECURITY.md "
                    "(Built-in Server Security Controls)."
                ),
            )
        return _validate_local_path(
            mapping["image_path"],
            input_dir,
            max_pixels=max_pixels,
            max_bytes=max_upload_bytes,
        ), (f"path({_safe_log_value(mapping['image_path'])})")

    url_value = mapping.get("image_url") or mapping.get("url")
    if url_value:
        if not allow_remote_images:
            raise ServerRuntimeError(
                "Remote image URLs are disabled.",
                code="REMOTE_IMAGES_DISABLED",
                status_code=403,
                remediation=(
                    "Upload image bytes, or restart with "
                    "YOLF_ALLOW_REMOTE_IMAGES=1 after reviewing SSRF exposure. "
                    "See SECURITY.md (Built-in Server Security Controls)."
                ),
            )
        try:
            bgr_img, _, _ = fetch_remote_image(
                url_value,
                allowed_hosts=allowed_hosts,
                timeout=30.0,
                max_bytes=max_upload_bytes,
                max_pixels=max_pixels,
            )
        except InvalidImageError as exc:
            if exc.code in ("URL_HOST_NOT_ALLOWED", "URL_SCHEME_NOT_ALLOWED"):
                raise ServerRuntimeError(
                    exc.message,
                    code=exc.code,
                    details=exc.details,
                    status_code=403,
                    remediation=exc.remediation
                    or "Use a public host or upload image bytes.",
                ) from exc
            if exc.code == "IMAGE_TOO_LARGE":
                raise ServerRuntimeError(
                    exc.message,
                    code=exc.code,
                    details=exc.details,
                    status_code=413,
                ) from exc
            raise
        return bgr_img, f"url({_safe_log_value(url_value)})"

    raw_data = (
        mapping.get("image_base64")
        or mapping.get("base64")
        or mapping.get("image")
    )
    if isinstance(raw_data, str) and raw_data.strip():
        return (
            _decode_base64_image(
                raw_data,
                max_pixels=max_pixels,
                max_bytes=max_upload_bytes,
            ),
            "base64_string",
        )
    return None, "unknown"


def _safe_log_value(value: Any, limit: int = 160) -> str:
    """Strip control characters from untrusted values before logging."""
    text = "".join(
        ch if ch.isprintable() else " " for ch in str(value)
    ).strip()
    return text[:limit]


def _api_params(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract request parameters and fold ``threshold`` into the public name.

    At the public boundary the detector-NMS key is ``iou_threshold``.  The
    pipeline's historical ``threshold`` spelling is accepted, but folding it
    here (per layer) lets a request-level ``threshold`` override a server-level
    ``iou_threshold`` without canonical-name precedence hiding the override.
    """
    params = extract_params_from_dict(raw)
    if "threshold" in params and "iou_threshold" not in params:
        params["iou_threshold"] = params.pop("threshold")
    else:
        params.pop("threshold", None)
    return params


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------
def create_app(
    variant: Optional[str] = None,
    model: Optional[str] = None,
    device: Optional[str] = None,
    *,
    backend: Optional[str] = None,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    rate_limit: Optional[int] = None,
    rate_window_seconds: float = 60.0,
    max_upload_bytes: Optional[int] = None,
    max_image_pixels: Optional[int] = None,
    allow_local_paths: Optional[bool] = None,
    allow_remote_images: Optional[bool] = None,
    input_dir: Optional[str] = None,
    allowed_hosts: Optional[Iterable[str]] = None,
    **server_startup_hyperparams: Any,
) -> Flask:
    """Create an isolated Flask application for YOLF inference.

    Args:
        variant: ``base``, ``a``, or ``s``.  Falls back to ``YOLF_VARIANT``.
        model: Model identifier, path, or detection-model instance. Required;
            falls back to ``YOLF_MODEL``. There is no default checkpoint.
        device: Requested compute device; ``None`` auto-selects.
        backend: Inference backend (``auto``, ``ultralytics``,
            ``onnxruntime``, ``tensorrt``, ``openvino``, or ``rknn``).
        provider: ONNX Runtime execution provider.
        api_key: Optional bearer token.  Falls back to
            ``YOLF_SERVER_API_KEY`` (legacy: ``YOLF_API_KEY``).  When set, every
            endpoint except ``/health`` requires ``Authorization: Bearer ...``
            or ``X-API-Key``.
        rate_limit: Requests per client per window.  ``0`` disables the
            limiter.  Falls back to ``YOLF_SERVER_RATE_LIMIT`` (default 120).
        rate_window_seconds: Sliding-window length in seconds (default 60).
        max_upload_bytes: Request-body cap.  Falls back to
            ``YOLF_MAX_UPLOAD_BYTES`` (default 32 MiB).
        max_image_pixels: Decoded-image pixel cap.  Falls back to
            ``YOLF_MAX_IMAGE_PIXELS`` (default 100 MP).
        allow_local_paths: Permit ``image_path`` inputs.  Defaults to
            ``YOLF_ALLOW_LOCAL_PATHS`` (false).
        allow_remote_images: Permit ``image_url`` inputs.  Defaults to
            ``YOLF_ALLOW_REMOTE_IMAGES`` (false).
        input_dir: Optional root that local paths must stay beneath.
        allowed_hosts: Optional hostname allowlist for remote image URLs.
        **server_startup_hyperparams: Baseline hyperparameters for every
            request.  Request query/form/JSON values override them.
    """
    eff_variant = str(
        variant or os.environ.get("YOLF_VARIANT", "base")
    ).strip().lower()
    raw_model = model or os.environ.get("YOLF_MODEL")
    if not raw_model or not str(raw_model).strip():
        raise ConfigurationError(
            "The server cannot start because no model was provided.",
            code="MODEL_REQUIRED",
            details={"model": model},
            remediation=(
                "Pass model= to create_app()/run_server() or set YOLF_MODEL.\n"
                "  - CLI: yolf serve --model yolo26s.pt\n"
                "  - Docker: docker run -e YOLF_MODEL=yolo26s.pt ...\n"
                "  - Compose: export YOLF_MODEL=yolo26s.pt\n"
                "Accepted forms: a local checkpoint or OpenVINO IR directory, "
                "an Ultralytics name (downloaded on first use), "
                "torchvision:<model>, a Hugging Face ID, or a detector "
                "instance. No checkpoint is bundled or defaulted.\n"
                "Docs: https://auraflaa.github.io/yolf/installation/"
            ),
        )
    eff_model = resolve_model_path(raw_model)
    eff_device = device or os.environ.get("YOLF_DEVICE", None)
    eff_backend = backend or os.environ.get("YOLF_BACKEND", None)
    eff_provider = provider or os.environ.get("YOLF_PROVIDER", None)

    if api_key is None:
        api_key = os.environ.get("YOLF_SERVER_API_KEY") or os.environ.get(
            "YOLF_API_KEY"
        )
    eff_api_key = str(api_key).strip() if api_key else ""

    if rate_limit is None:
        rate_limit = _env_int("YOLF_SERVER_RATE_LIMIT", 120)
    if max_upload_bytes is None:
        max_upload_bytes = _env_int(
            "YOLF_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES
        )
    if max_image_pixels is None:
        max_image_pixels = _env_int(
            "YOLF_MAX_IMAGE_PIXELS", DEFAULT_MAX_IMAGE_PIXELS
        )
    if allow_local_paths is None:
        allow_local_paths = _env_bool("YOLF_ALLOW_LOCAL_PATHS", False)
    if allow_remote_images is None:
        allow_remote_images = _env_bool("YOLF_ALLOW_REMOTE_IMAGES", False)
    if input_dir is None:
        input_dir = os.environ.get("YOLF_SERVER_INPUT_DIR") or None
    if allowed_hosts is None:
        raw_hosts = os.environ.get("YOLF_ALLOWED_HOSTS", "")
        allowed_hosts = [h for h in raw_hosts.split(",") if h.strip()]

    app = Flask(__name__)
    _max_upload_cap = max(0, int(max_upload_bytes))
    app.config["MAX_CONTENT_LENGTH"] = _max_upload_cap if _max_upload_cap > 0 else None
    app.config["YOLF_MAX_UPLOAD_BYTES"] = app.config["MAX_CONTENT_LENGTH"]
    app.config["YOLF_MAX_IMAGE_PIXELS"] = max(0, int(max_image_pixels))
    app.config["YOLF_ALLOW_LOCAL_PATHS"] = bool(allow_local_paths)
    app.config["YOLF_ALLOW_REMOTE_IMAGES"] = bool(allow_remote_images)
    app.config["YOLF_SERVER_INPUT_DIR"] = input_dir
    app.config["YOLF_ALLOWED_HOSTS"] = tuple(allowed_hosts)
    app.config["YOLF_API_KEY"] = eff_api_key
    app.config["YOLF_RATE_LIMIT"] = max(0, int(rate_limit))
    app.config["YOLF_SCHEMA_VERSION"] = SCHEMA_VERSION

    # Clean server startup defaults (canonical names, typed values).
    parsed_server_defaults = _api_params(server_startup_hyperparams)
    parsed_server_defaults["variant"] = eff_variant
    if eff_device:
        parsed_server_defaults["device"] = eff_device

    init_kwargs = dict(parsed_server_defaults)
    init_kwargs.pop("variant", None)
    init_kwargs.pop("device", None)

    detector = YOLF(
        model=eff_model,
        variant=eff_variant,
        device=eff_device,
        backend=eff_backend,
        provider=eff_provider,
        # Aggregate counters keep /info analytics; per-run history is unnecessary
        # in the server and would grow with request volume.
        max_history=0,
        retain_source_image=False,
        **init_kwargs,
    )

    metrics = ServerMetrics(eff_variant, detector.device)
    limiter = SlidingWindowRateLimiter(
        app.config["YOLF_RATE_LIMIT"], window_seconds=rate_window_seconds
    )
    inference_lock = threading.Lock()

    app.config["YOLF_DETECTOR"] = detector
    app.config["YOLF_INFERENCE_LOCK"] = inference_lock
    app.config["YOLF_VARIANT"] = eff_variant
    app.config["YOLF_MODEL"] = _safe_log_value(raw_model)
    app.config["YOLF_DEVICE"] = str(detector.device)
    app.config["YOLF_BACKEND"] = detector.backend
    app.config["YOLF_PROVIDER"] = detector.provider
    app.config["SERVER_DEFAULTS"] = parsed_server_defaults
    app.config["YOLF_METRICS"] = metrics
    app.config["YOLF_LIMITER"] = limiter

    logger.info(
        "Initialized YOLF server | Model: %s | Variant: %s | Device: %s | "
        "Auth: %s | Rate limit: %s/min | Local paths: %s | Remote URLs: %s",
        app.config["YOLF_MODEL"],
        eff_variant,
        detector.device,
        "enabled" if eff_api_key else "disabled",
        app.config["YOLF_RATE_LIMIT"] or "unlimited",
        bool(allow_local_paths),
        bool(allow_remote_images),
    )

    # -- Request guards -----------------------------------------------------
    @app.before_request
    def _guard_request():
        if request.path in PUBLIC_PATHS:
            return None

        client_ip = request.remote_addr or "unknown"
        allowed, retry_after = limiter.check(client_ip)
        if not allowed:
            response, status = _json_error(
                "Rate limit exceeded.",
                "RATE_LIMIT_EXCEEDED",
                429,
                details={"limit": limiter.limit, "window_seconds": rate_window_seconds},
                remediation=(
                    "Retry later or raise YOLF_SERVER_RATE_LIMIT (0 disables "
                    "the limiter). See SECURITY.md (Rate limiting)."
                ),
            )
            response.headers["Retry-After"] = str(max(1, int(retry_after + 0.5)))
            return response, status

        if eff_api_key:
            provided = ""
            auth_header = request.headers.get("Authorization", "")
            if auth_header.lower().startswith("bearer "):
                provided = auth_header[7:].strip()
            if not provided:
                provided = request.headers.get("X-API-Key", "").strip()
            if not provided or not hmac.compare_digest(provided, eff_api_key):
                response, status = _json_error(
                    "Authentication required.",
                    "UNAUTHORIZED",
                    401,
                    remediation=(
                        "Send 'Authorization: Bearer <key>' or "
                        "'X-API-Key: <key>'. Configure the key with "
                        "YOLF_SERVER_API_KEY or --api-key; see SECURITY.md "
                        "(Bearer authentication)."
                    ),
                )
                response.headers["WWW-Authenticate"] = "Bearer"
                return response, status
        return None

    @app.after_request
    def _record_request(response):
        endpoint = request.url_rule.rule if request.url_rule else "<unmatched>"
        metrics.record_request(request.method, endpoint, response.status_code)
        return response

    # -- Error handlers -----------------------------------------------------
    @app.errorhandler(YOLFError)
    def _handle_yolf_error(err: YOLFError):
        logger.warning(
            "Domain error [%s]: %s (HTTP %s)",
            err.code,
            err.message,
            err.status_code,
        )
        return jsonify(err.to_dict()), err.status_code

    @app.errorhandler(400)
    def _handle_bad_request(err):
        return _json_error(
            getattr(err, "description", str(err)),
            "BAD_REQUEST",
            400,
            remediation="Verify request payload schema, form keys, or JSON formatting.",
        )

    @app.errorhandler(401)
    def _handle_unauthorized(err):
        return _json_error(
            "Authentication required.",
            "UNAUTHORIZED",
            401,
            remediation=(
            "Send 'Authorization: Bearer <key>' or 'X-API-Key: <key>'. "
            "Configure the key with YOLF_SERVER_API_KEY or --api-key; see "
            "SECURITY.md (Bearer authentication)."
        ),
        )

    @app.errorhandler(404)
    def _handle_not_found(err):
        return _json_error(
            getattr(err, "description", str(err)),
            "ENDPOINT_NOT_FOUND",
            404,
            remediation=(
                "Available endpoints: POST /predict, GET /health, GET /info, "
                "GET /metrics. See https://auraflaa.github.io/yolf/api/ (REST API reference)."
            ),
        )

    @app.errorhandler(405)
    def _handle_method_not_allowed(err):
        return _json_error(
            "HTTP method not allowed for this endpoint.",
            "METHOD_NOT_ALLOWED",
            405,
            remediation="Check the endpoint documentation for supported methods.",
        )

    @app.errorhandler(413)
    def _handle_payload_too_large(err):
        return _json_error(
            "Request payload exceeds the server limit.",
            "PAYLOAD_TOO_LARGE",
            413,
            details={"max_upload_bytes": app.config["MAX_CONTENT_LENGTH"]},
            remediation=(
                "Reduce the image size or raise YOLF_MAX_UPLOAD_BYTES after "
                "reviewing the server's memory budget. See SECURITY.md "
                "(Upload and pixel limits)."
            ),
        )

    @app.errorhandler(429)
    def _handle_rate_limited(err):
        return _json_error(
            "Rate limit exceeded.",
            "RATE_LIMIT_EXCEEDED",
            429,
            remediation=(
                "Retry later or raise YOLF_SERVER_RATE_LIMIT (0 disables the "
                "limiter). See SECURITY.md (Rate limiting)."
            ),
        )

    @app.errorhandler(500)
    def _handle_internal_error(err):
        logger.exception("Internal 500 server error")
        return _json_error(
            "An internal server error occurred.",
            "INTERNAL_SERVER_ERROR",
            500,
            remediation=(
                "Check server console logs for details, then see "
                "docs-src/troubleshooting.md and docs-src/errors.md. File an issue "
                "if the problem persists."
            ),
        )

    # -- Read-only endpoints ------------------------------------------------
    @app.route("/", methods=["GET"])
    def index():
        return jsonify(
            {
                "name": "YOLF Inference Server",
                "version": __version__,
                "variant": app.config["YOLF_VARIANT"],
                "model": app.config["YOLF_MODEL"],
                "device": app.config["YOLF_DEVICE"],
                "backend": app.config["YOLF_BACKEND"],
                "provider": app.config["YOLF_PROVIDER"],
                "schema_version": SCHEMA_VERSION,
                "server_defaults": app.config["SERVER_DEFAULTS"],
                "security": {
                    "authentication": bool(app.config["YOLF_API_KEY"]),
                    "rate_limit_per_minute": app.config["YOLF_RATE_LIMIT"],
                    "allow_local_paths": app.config["YOLF_ALLOW_LOCAL_PATHS"],
                    "allow_remote_images": app.config["YOLF_ALLOW_REMOTE_IMAGES"],
                    "max_upload_bytes": app.config["MAX_CONTENT_LENGTH"],
                },
                "endpoints": {
                    "predict": "POST /predict",
                    "health": "GET /health",
                    "info": "GET /info",
                    "metrics": "GET /metrics",
                },
            }
        )

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify(
            {
                "status": "healthy",
                "version": __version__,
                "variant": app.config["YOLF_VARIANT"],
                "device": app.config["YOLF_DEVICE"],
                "backend": app.config["YOLF_BACKEND"],
                "provider": app.config["YOLF_PROVIDER"],
                "model": app.config["YOLF_MODEL"],
            }
        ), 200

    @app.route("/info", methods=["GET"])
    def info():
        active_detector = app.config["YOLF_DETECTOR"]
        with inference_lock:
            analytics_snapshot = active_detector.get_analytics()
        return jsonify(
            {
                "version": __version__,
                "schema_version": SCHEMA_VERSION,
                "variant": app.config["YOLF_VARIANT"],
                "model": app.config["YOLF_MODEL"],
                "device": app.config["YOLF_DEVICE"],
                "backend": app.config["YOLF_BACKEND"],
                "provider": app.config["YOLF_PROVIDER"],
                "config": active_detector.get_config(),
                "server_defaults": app.config["SERVER_DEFAULTS"],
                "device_info": get_device_info(),
                "server_analytics": analytics_snapshot,
            }
        ), 200

    @app.route("/metrics", methods=["GET"])
    def metrics_endpoint():
        return Response(
            metrics.render(),
            status=200,
            mimetype="text/plain; version=0.0.4; charset=utf-8",
        )

    # -- Inference endpoint -------------------------------------------------
    @app.route("/predict", methods=["POST"])
    @app.route("/predict_yolf", methods=["POST"])
    @app.route("/predict_yolf_a", methods=["POST"])
    @app.route("/predict_yolf_s", methods=["POST"])
    def predict_endpoint():
        cfg = app.config
        active_detector = cfg["YOLF_DETECTOR"]
        client_ip = request.remote_addr or "unknown"
        source_desc = "unknown"
        source = None
        started = time.perf_counter()

        variant_override = _variant_for_path(request.path)
        effective_params: Dict[str, Any] = dict(
            cfg.get("SERVER_DEFAULTS", {})
        )

        # 1. Query-string overrides.
        if request.args:
            effective_params.update(_api_params(request.args.to_dict()))

        # 2. Multipart uploads and form fields.
        if request.files or request.form:
            file_obj = request.files.get("file")
            if file_obj is None:
                file_obj = request.files.get("image")
            if file_obj is not None:
                filename = _safe_log_value(file_obj.filename or "upload")
                source_desc = f"multipart_file({filename})"
                source = _decode_image_bytes(
                    file_obj.read(),
                    max_pixels=cfg["YOLF_MAX_IMAGE_PIXELS"],
                    source_desc=source_desc,
                    max_bytes=cfg["YOLF_MAX_UPLOAD_BYTES"],
                )
            if request.form:
                effective_params.update(_api_params(request.form.to_dict()))
            if source is None and request.form:
                source, source_desc = _source_from_mapping(
                    request.form,
                    allow_local_paths=cfg["YOLF_ALLOW_LOCAL_PATHS"],
                    allow_remote_images=cfg["YOLF_ALLOW_REMOTE_IMAGES"],
                    input_dir=cfg["YOLF_SERVER_INPUT_DIR"],
                    allowed_hosts=cfg["YOLF_ALLOWED_HOSTS"],
                    max_pixels=cfg["YOLF_MAX_IMAGE_PIXELS"],
                    max_upload_bytes=cfg["YOLF_MAX_UPLOAD_BYTES"],
                )

        # 3. JSON body.
        elif request.is_json:
            json_data = request.get_json(silent=True)
            if json_data is None:
                raise ConfigurationError(
                    "Malformed or empty JSON body.",
                    code="INVALID_JSON",
                    remediation=(
                        "Send a valid JSON object, upload image bytes, or use "
                        "multipart/form-data. See https://auraflaa.github.io/yolf/api/ (Endpoints)."
                    ),
                )
            if not isinstance(json_data, dict):
                raise ConfigurationError(
                    "JSON body must be an object.",
                    code="INVALID_JSON",
                    details={"type": type(json_data).__name__},
                    remediation=(
                        "Wrap fields in a top-level JSON object, e.g. "
                        '{"image_base64": "..."}. See https://auraflaa.github.io/yolf/api/ (Endpoints).'
                    ),
                )
            source, source_desc = _source_from_mapping(
                json_data,
                allow_local_paths=cfg["YOLF_ALLOW_LOCAL_PATHS"],
                allow_remote_images=cfg["YOLF_ALLOW_REMOTE_IMAGES"],
                input_dir=cfg["YOLF_SERVER_INPUT_DIR"],
                allowed_hosts=cfg["YOLF_ALLOWED_HOSTS"],
                max_pixels=cfg["YOLF_MAX_IMAGE_PIXELS"],
                max_upload_bytes=cfg["YOLF_MAX_UPLOAD_BYTES"],
            )
            effective_params.update(_api_params(json_data))

        # 4. Raw image bytes in the request body.
        elif request.data:
            data = request.data
            content_type = (request.content_type or "").lower()
            if (
                content_type.startswith("image/")
                or content_type == "application/octet-stream"
                or data
            ):
                source_desc = f"raw_bytes({len(data)} bytes)"
                source = _decode_image_bytes(
                    data,
                    max_pixels=cfg["YOLF_MAX_IMAGE_PIXELS"],
                    source_desc=source_desc,
                    max_bytes=cfg["YOLF_MAX_UPLOAD_BYTES"],
                )

        if source is None:
            raise InvalidImageError(
                "No valid image found in request payload.",
                code="NO_IMAGE_PROVIDED",
                remediation=(
                    "Provide a multipart file upload ('file'), raw image bytes, "
                    "or JSON with 'image_base64'.  Local paths and remote URLs "
                    "must be enabled explicitly by the operator."
                ),
            )

        # Endpoint alias wins over a body-supplied variant.
        if variant_override is not None:
            effective_params["variant"] = variant_override

        # Canonicalize aliases once more after all layers are merged.  The
        # detector API maps ``threshold`` to ``iou_threshold``.
        effective_params = normalize_params(effective_params)

        log_server_request(
            logger,
            method=request.method,
            path=request.path,
            client_ip=client_ip,
            source_info=source_desc,
            variant=effective_params.get("variant", cfg["YOLF_VARIANT"]),
            overrides=effective_params,
        )

        try:
            with inference_lock:
                res: DetectionResult = active_detector.predict(
                    source, **effective_params
                )
        except Exception:
            metrics.record_inference(
                time.perf_counter() - started, 0, success=False
            )
            raise

        metrics.record_inference(
            time.perf_counter() - started, res.count, success=True
        )
        log_inference_summary(
            logger,
            variant=res.metadata.get("variant", cfg["YOLF_VARIANT"]),
            shape=res.orig_shape,
            count=res.count,
            small_count=res.small_objects,
            latency_ms=res.latency_ms,
            fps=res.fps,
            device=res.metadata.get("device", cfg["YOLF_DEVICE"]),
        )

        return jsonify(
            {
                "status": "success",
                "success": True,
                "schema_version": SCHEMA_VERSION,
                "variant": res.metadata.get("variant", cfg["YOLF_VARIANT"]),
                "image_shape": res.orig_shape,
                "total_detections": res.count,
                "bounding_boxes": res.to_dict(),
                "analytics": res.analytics,
                "effective_parameters": effective_params,
                "timings": res.timings,
                "stats": res.stats,
                "diagnostics": res.metadata.get("diagnostics"),
            }
        ), 200

    return app


def _variant_for_path(path: str) -> Optional[str]:
    """Map an endpoint alias to a variant, or ``None`` for generic /predict."""
    if path.endswith("_yolf_a"):
        return "a"
    if path.endswith("_yolf_s"):
        return "s"
    if path.endswith("_yolf"):
        return "base"
    return None


def run_server(
    host: str = "127.0.0.1",
    port: int = 5000,
    variant: str = "base",
    model: Optional[str] = None,
    device: Optional[str] = None,
    *,
    backend: Optional[str] = None,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    rate_limit: Optional[int] = None,
    max_upload_bytes: Optional[int] = None,
    max_image_pixels: Optional[int] = None,
    allow_local_paths: Optional[bool] = None,
    allow_remote_images: Optional[bool] = None,
    input_dir: Optional[str] = None,
    allowed_hosts: Optional[Iterable[str]] = None,
    **detector_kwargs: Any,
):
    """Entrypoint to launch the standalone HTTP endpoint server."""
    app = create_app(
        variant=variant,
        model=model,
        device=device,
        backend=backend,
        provider=provider,
        api_key=api_key,
        rate_limit=rate_limit,
        max_upload_bytes=max_upload_bytes,
        max_image_pixels=max_image_pixels,
        allow_local_paths=allow_local_paths,
        allow_remote_images=allow_remote_images,
        input_dir=input_dir,
        allowed_hosts=allowed_hosts,
        **detector_kwargs,
    )
    banner = [
        "=" * 64,
        f"  YOLF Inference REST Server v{__version__}",
        f"  Listening on:   http://{host}:{port}",
        f"  Model:          {app.config['YOLF_MODEL']}",
        f"  Variant:        {app.config['YOLF_VARIANT'].upper()}",
        f"  Active Device:  {app.config['YOLF_DEVICE']}",
        f"  Backend:        {app.config['YOLF_BACKEND']} "
        f"({app.config['YOLF_PROVIDER'] or 'default provider'})",
        f"  Auth:           {'enabled' if app.config['YOLF_API_KEY'] else 'disabled'}",
        f"  Rate limit:     {app.config['YOLF_RATE_LIMIT'] or 'unlimited'} req/min",
        f"  Active Defaults:{app.config.get('SERVER_DEFAULTS', {})}",
        "=" * 64,
    ]
    print("\n" + "\n".join(banner) + "\n", flush=True)
    logger.info("Starting server on http://%s:%s", host, port)
    app.run(host=host, port=port)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="YOLF Isolated REST API Server with Full Hyperparameter CLI"
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("YOLF_SERVER_HOST")
        or os.environ.get("YOLF_HOST", "127.0.0.1"),
        help="Host address",
    )
    parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=_env_int(
            "YOLF_SERVER_PORT", _env_int("YOLF_PORT", 5000)
        ),
        help="Port number",
    )
    parser.add_argument(
        "--variant",
        "-V",
        default=os.environ.get("YOLF_VARIANT", "base"),
        choices=["base", "a", "s"],
        help="YOLF variant",
    )
    parser.add_argument(
        "--model",
        "-m",
        default=os.environ.get("YOLF_MODEL"),
        metavar="MODEL",
        help=(
            "Required unless YOLF_MODEL is set. A local checkpoint or "
            "OpenVINO IR directory, an Ultralytics name such as yolo26s.pt "
            "(downloaded on first use), torchvision:<model>, or a Hugging "
            "Face ID. There is no default checkpoint. Docs: "
            "https://auraflaa.github.io/yolf/guide/custom-models/"
        ),
    )
    parser.add_argument(
        "--device",
        "-d",
        default=os.environ.get("YOLF_DEVICE", None),
        help="Hardware device (cuda, mps, xpu, cpu, openvino, intel:gpu, intel:cpu)",
    )
    parser.add_argument(
        "--backend",
        default=os.environ.get("YOLF_BACKEND"),
        help="Inference backend (auto, ultralytics, onnxruntime, tensorrt, openvino, rknn)",
    )
    parser.add_argument(
        "--provider",
        default=os.environ.get("YOLF_PROVIDER"),
        help="ONNX Runtime provider (cpu, cuda, tensorrt, openvino, dml, coreml, qnn, rocm)",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("YOLF_SERVER_API_KEY") or os.environ.get("YOLF_API_KEY"),
        help="Require this bearer token on all non-health endpoints",
    )
    parser.add_argument(
        "--rate-limit",
        type=int,
        default=_env_int("YOLF_SERVER_RATE_LIMIT", 120),
        help="Requests per minute per client (0 disables)",
    )
    parser.add_argument(
        "--max-upload-bytes",
        type=int,
        default=_env_int("YOLF_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES),
        help="Maximum request-body size in bytes",
    )
    parser.add_argument(
        "--max-image-pixels",
        type=int,
        default=_env_int("YOLF_MAX_IMAGE_PIXELS", DEFAULT_MAX_IMAGE_PIXELS),
        help="Maximum decoded-image pixels",
    )
    parser.add_argument(
        "--allow-local-paths",
        action="store_true",
        default=_env_bool("YOLF_ALLOW_LOCAL_PATHS", False),
        help="Allow image_path inputs (restrict with --input-dir)",
    )
    parser.add_argument(
        "--allow-remote-images",
        action="store_true",
        default=_env_bool("YOLF_ALLOW_REMOTE_IMAGES", False),
        help="Allow image_url inputs after SSRF screening",
    )
    parser.add_argument(
        "--input-dir",
        default=os.environ.get("YOLF_SERVER_INPUT_DIR") or None,
        help="Root directory local image paths must stay beneath",
    )
    parser.add_argument(
        "--allowed-hosts",
        default=os.environ.get("YOLF_ALLOWED_HOSTS") or None,
        help="Comma-separated allowlist of remote image hostnames",
    )
    add_hyperparameter_args(parser)
    args = parser.parse_args()

    if not args.model or not str(args.model).strip():
        parser.error("--model is required (or set YOLF_MODEL)")

    allowed_hosts = None
    if args.allowed_hosts:
        allowed_hosts = [
            host.strip()
            for host in str(args.allowed_hosts).split(",")
            if host.strip()
        ]

    hyperparams = extract_hyperparameters(args)
    run_server(
        host=args.host,
        port=args.port,
        variant=args.variant,
        model=args.model,
        device=args.device,
        backend=args.backend,
        provider=args.provider,
        api_key=args.api_key,
        rate_limit=args.rate_limit,
        max_upload_bytes=args.max_upload_bytes,
        max_image_pixels=args.max_image_pixels,
        allow_local_paths=args.allow_local_paths,
        allow_remote_images=args.allow_remote_images,
        input_dir=args.input_dir,
        allowed_hosts=allowed_hosts,
        **hyperparams,
    )


__all__ = [
    "create_app",
    "run_server",
    "resolve_model_path",
    "ServerMetrics",
    "SlidingWindowRateLimiter",
    "KNOWN_HYPERPARAM_KEYS",
    "parse_param_value",
    "extract_params_from_dict",
    "add_hyperparameter_args",
    "extract_hyperparameters",
]
