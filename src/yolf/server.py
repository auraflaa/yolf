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
YOLF REST API Server
====================
Provides an isolated, production-ready HTTP endpoint server for YOLF, YOLF-A, and YOLF-S.
Supports:
  - Modality 2: Containerized Docker server with volume-mounted model weights.
  - Modality 3: Standalone host system endpoint service.

Parameter Precedence:
  Server Launch Defaults (CLI flags / environment) -> Per-Request Overrides (URL args, form, JSON).
  What comes last takes priority.
"""

import os
import sys
import time
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional
import cv2
import numpy as np
from flask import Flask, request, jsonify

try:
    from yolf.api import YOLF, YOLFA, YOLFS, DetectionResult
    from yolf import __version__
    from common.device import select_device, get_device_info
    from common.weights import resolve_model_weights, get_weights_dir, download_model_weights
    from common.logger import get_logger, log_server_request, log_inference_summary
    from common.exceptions import (
        YOLFError,
        InvalidImageError,
        ConfigurationError,
        ModelNotFoundError,
        ModelLoadError,
        InferenceError,
        ServerRuntimeError,
    )
except ImportError:
    from src.yolf.api import YOLF, YOLFA, YOLFS, DetectionResult
    from src.yolf import __version__
    from src.common.device import select_device, get_device_info
    from src.common.weights import resolve_model_weights, get_weights_dir, download_model_weights
    from src.common.logger import get_logger, log_server_request, log_inference_summary
    from src.common.exceptions import (
        YOLFError,
        InvalidImageError,
        ConfigurationError,
        ModelNotFoundError,
        ModelLoadError,
        InferenceError,
        ServerRuntimeError,
    )

logger = get_logger("yolf.server")

# Parameter keys recognized as YOLF hyperparameters
KNOWN_HYPERPARAM_KEYS = {
    "confidence": float,
    "conf": float,
    "threshold": float,
    "iou_threshold": float,
    "iou": float,
    "grid_size": int,
    "tile_size": int,
    "zoom_size": int,
    "target_tile_size": int,
    "enable_zoom": bool,
    "overlap_ratio": float,
    "overlap": float,
    "alpha_c": float,
    "alpha": float,
    "radius": float,
    "ocl": str,
    "centrality_mode": str,
    "gnms_mode": str,
    "fusion": str,
    "fusion_centrality_weight": float,
    "sigma_scale": float,
    "tau_scale": float,
    "max_targets": int,
    "max_patch": int,
    "target_select": str,
    "target_min_count": int,
    "uncertain_max_score": float,
    "uncertain_max_size": int,
    "cluster_eps": float,
    "cluster_min_samples": int,
    "routing": bool,
    "route_conf": float,
    "r_eff_threshold": float,
    "zoom_filter": bool,
    "zoom_max_box": int,
    "edge_px": int,
    "base_trust_px": int,
    "base_centrality_scale": float,
    "fragment_contain": float,
    "grid_edge_drop": bool,
    "frs": bool,
    "frs_dynamic": bool,
    "class_aware": bool,
    "variant": str,
    "device": str,
}


def parse_param_value(key: str, val: Any) -> Any:
    """Parse string/raw parameter value into its target Python type."""
    if val is None:
        return None
    target_type = KNOWN_HYPERPARAM_KEYS.get(key)
    if target_type == bool:
        if isinstance(val, bool):
            return val
        return str(val).lower().strip() in ("1", "true", "yes", "on", "enable")
    if target_type == int:
        try:
            return int(val)
        except (ValueError, TypeError):
            return val
    if target_type == float:
        try:
            return float(val)
        except (ValueError, TypeError):
            return val
    if target_type == str:
        return str(val).strip()
    return val


def extract_params_from_dict(raw_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Extract and parse known YOLF parameters from a dictionary."""
    parsed = {}
    for k, v in raw_dict.items():
        clean_k = k.lower().replace("-", "_")
        if clean_k in KNOWN_HYPERPARAM_KEYS:
            parsed[clean_k] = parse_param_value(clean_k, v)
        elif k in KNOWN_HYPERPARAM_KEYS:
            parsed[k] = parse_param_value(k, v)
    return parsed


def resolve_model_path(model_identifier: Any, weights_dir: Optional[str] = None) -> Any:
    """Resolve model path against local paths, volume mounts, and proper weights folder."""
    return resolve_model_weights(model_identifier, weights_dir=weights_dir)


def create_app(
    variant: Optional[str] = None,
    model: Optional[str] = None,
    device: Optional[str] = None,
    **server_startup_hyperparams,
) -> Flask:
    """
    Application factory creating an isolated Flask server for YOLF inference.
    Stores server startup hyperparameters as the baseline defaults, which can
    be overridden on a per-request basis by API call arguments.
    """
    app = Flask(__name__)

    # Priority for server initialization: Function arguments -> Environment variables -> Defaults
    eff_variant = variant or os.environ.get("YOLF_VARIANT", "base")
    raw_model = model or os.environ.get("YOLF_MODEL", "yolov8x.pt")
    eff_model = resolve_model_path(raw_model)
    eff_device = device or os.environ.get("YOLF_DEVICE", None)

    # Clean server startup defaults (extract known hyperparams)
    parsed_server_defaults = extract_params_from_dict(server_startup_hyperparams)
    parsed_server_defaults["variant"] = eff_variant
    if eff_device:
        parsed_server_defaults["device"] = eff_device

    init_kwargs = dict(parsed_server_defaults)
    init_kwargs.pop("variant", None)
    init_kwargs.pop("device", None)

    # Instantiate underlying unified YOLF engine with server baseline settings
    detector = YOLF(
        model=eff_model,
        variant=eff_variant,
        device=eff_device,
        **init_kwargs,
    )

    app.config["YOLF_DETECTOR"] = detector
    app.config["YOLF_VARIANT"] = eff_variant
    app.config["YOLF_MODEL"] = str(raw_model)
    app.config["YOLF_DEVICE"] = str(detector.device)
    app.config["SERVER_DEFAULTS"] = parsed_server_defaults

    logger.info(
        f"Initialized YOLF Server Engine | Model: {raw_model} | Variant: {eff_variant} | "
        f"Device: {detector.device} | Server Defaults: {parsed_server_defaults}"
    )

    @app.route("/", methods=["GET"])
    def index():
        return jsonify({
            "name": "YOLF Inference Server",
            "version": __version__,
            "variant": app.config["YOLF_VARIANT"],
            "model": app.config["YOLF_MODEL"],
            "device": app.config["YOLF_DEVICE"],
            "server_defaults": app.config["SERVER_DEFAULTS"],
            "endpoints": {
                "predict": "POST /predict",
                "health": "GET /health",
                "info": "GET /info",
            },
        })

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({
            "status": "healthy",
            "version": __version__,
            "variant": app.config["YOLF_VARIANT"],
            "device": app.config["YOLF_DEVICE"],
            "model": app.config["YOLF_MODEL"],
        }), 200

    @app.route("/info", methods=["GET"])
    def info():
        active_detector = app.config["YOLF_DETECTOR"]
        return jsonify({
            "version": __version__,
            "variant": app.config["YOLF_VARIANT"],
            "model": app.config["YOLF_MODEL"],
            "config": active_detector.get_config(),
            "server_defaults": app.config["SERVER_DEFAULTS"],
            "device_info": get_device_info(),
            "server_analytics": active_detector.get_analytics(),
        }), 200

    @app.errorhandler(YOLFError)
    def handle_yolf_error(err: YOLFError):
        """Global RFC 7807 handler for all domain-specific YOLF exceptions."""
        logger.warning(f"Domain error [{err.code}]: {err.message} (HTTP {err.status_code})")
        return jsonify(err.to_dict()), err.status_code

    @app.errorhandler(400)
    def handle_bad_request(err):
        return jsonify({
            "error": {
                "code": "BAD_REQUEST",
                "message": getattr(err, "description", str(err)),
                "remediation": "Verify request payload schema, form keys, or JSON formatting.",
            },
            "status": "error",
            "status_code": 400,
        }), 400

    @app.errorhandler(404)
    def handle_not_found(err):
        return jsonify({
            "error": {
                "code": "ENDPOINT_NOT_FOUND",
                "message": getattr(err, "description", str(err)),
                "remediation": "Available endpoints: POST /predict, GET /health, GET /info.",
            },
            "status": "error",
            "status_code": 404,
        }), 404

    @app.errorhandler(500)
    def handle_internal_error(err):
        logger.exception("Internal 500 server error")
        return jsonify({
            "error": {
                "code": "INTERNAL_SERVER_ERROR",
                "message": "An internal server error occurred.",
                "remediation": "Check server console logs for details.",
            },
            "status": "error",
            "status_code": 500,
        }), 500

    @app.route("/predict", methods=["POST"])
    @app.route("/predict_yolf", methods=["POST"])
    @app.route("/predict_yolt", methods=["POST"])
    @app.route("/predict_yolf_a", methods=["POST"])
    @app.route("/predict_yolf_s", methods=["POST"])
    def predict_endpoint():
        active_detector = app.config["YOLF_DETECTOR"]
        client_ip = request.remote_addr or "unknown"
        source_desc = "unknown"
        source = None

        # Build effective parameters with strict precedence:
        # Base Defaults -> Server Startup Defaults -> Query Args -> Form -> JSON Body (Priority on what comes last)
        effective_params = dict(app.config.get("SERVER_DEFAULTS", {}))

        # Check endpoint alias for variant override
        if request.path.endswith("_yolf_a"):
            effective_params["variant"] = "a"
        elif request.path.endswith("_yolf_s"):
            effective_params["variant"] = "s"
        elif request.path.endswith("_yolf"):
            effective_params["variant"] = "base"

        # 1. Merge Query String Arguments (e.g. ?confidence=0.3&enable_zoom=false)
        if request.args:
            effective_params.update(extract_params_from_dict(request.args.to_dict()))

        # 2. Extract image and parameters from Multipart Form-Data
        if request.files:
            file_obj = request.files.get("file") or request.files.get("image")
            if file_obj:
                source_desc = f"multipart_file({file_obj.filename})"
                file_bytes = file_obj.read()
                nparr = np.frombuffer(file_bytes, np.uint8)
                source = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if source is None:
                    raise InvalidImageError(
                        "Failed to decode uploaded image binary payload.",
                        code="IMAGE_DECODE_FAILED",
                        remediation="Ensure the uploaded file is a valid, uncorrupted JPEG, PNG, or BMP image.",
                    )
            # Merge form field parameters (overriding query args and server defaults)
            if request.form:
                effective_params.update(extract_params_from_dict(request.form.to_dict()))

        # 3. Extract image and parameters from JSON Body
        elif request.is_json:
            json_data = request.get_json(silent=True) or {}

            if "image_path" in json_data:
                source = json_data["image_path"]
                source_desc = f"path({source})"
            elif "image_url" in json_data or "url" in json_data:
                source = json_data.get("image_url") or json_data.get("url")
                source_desc = f"url({source})"
            elif "image_base64" in json_data or "base64" in json_data or "image" in json_data:
                raw_data = json_data.get("image_base64") or json_data.get("base64") or json_data.get("image")
                source_desc = "base64_string"
                if isinstance(raw_data, str) and raw_data.startswith("data:image"):
                    raw_data = raw_data.split(";base64,", 1)[1]
                if isinstance(raw_data, str):
                    import base64
                    try:
                        img_bytes = base64.b64decode(raw_data)
                        nparr = np.frombuffer(img_bytes, np.uint8)
                        source = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    except Exception as e:
                        raise InvalidImageError(
                            f"Base64 image decode failed: {e}",
                            code="BASE64_DECODE_FAILED",
                            details={"error": str(e)},
                            remediation="Ensure image string is valid RFC 4648 base64 encoded image data.",
                        )
                elif isinstance(raw_data, np.ndarray):
                    source = raw_data

            # Merge JSON body parameters (highest priority: overrides form, query args, and server defaults)
            effective_params.update(extract_params_from_dict(json_data))

        # 4. Extract raw image bytes directly from HTTP request body
        elif request.data:
            content_type = request.content_type or ""
            if content_type.startswith("image/") or content_type == "application/octet-stream" or len(request.data) > 0:
                nparr = np.frombuffer(request.data, np.uint8)
                source = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if source is not None:
                    source_desc = f"raw_bytes({len(request.data)} bytes)"

        if source is None:
            raise InvalidImageError(
                "No valid image found in request payload.",
                code="NO_IMAGE_PROVIDED",
                remediation="Provide multipart file upload ('file'), raw image bytes, or JSON with 'image_path', 'image_url', or 'image_base64'.",
            )

        log_server_request(
            logger,
            method=request.method,
            path=request.path,
            client_ip=client_ip,
            source_info=source_desc,
            variant=effective_params.get("variant", app.config["YOLF_VARIANT"]),
            overrides=effective_params,
        )

        # Execute prediction with full overridden parameter set
        res: DetectionResult = active_detector.predict(source, **effective_params)

        log_inference_summary(
            logger,
            variant=res.metadata.get("variant", app.config["YOLF_VARIANT"]),
            shape=res.orig_shape,
            count=res.count,
            small_count=res.small_objects,
            latency_ms=res.latency_ms,
            fps=res.fps,
            device=res.metadata.get("device", app.config["YOLF_DEVICE"]),
        )

        return jsonify({
            "status": "success",
            "success": True,
            "variant": res.metadata.get("variant", app.config["YOLF_VARIANT"]),
            "image_shape": res.orig_shape,
            "total_detections": res.count,
            "bounding_boxes": res.to_dict(),
            "analytics": res.analytics,
            "effective_parameters": effective_params,
            "timings": res.timings,
            "stats": res.stats,
        }), 200

    return app


def add_hyperparameter_args(parser):
    """Register all YOLF algorithmic and fusion hyperparameter CLI flags."""
    # Detection & Confidence
    parser.add_argument("--confidence", "--conf", "-c", type=float, default=None, help="Candidate detection confidence threshold (default: 0.25)")
    parser.add_argument("--iou-threshold", "--iou", "--threshold", type=float, default=None, help="Centrality NMS fusion IoU threshold (default: 0.4)")
    parser.add_argument("--fusion", choices=["centrality_nms", "legacy_gnms"], default=None, help="Fusion algorithm (default: centrality_nms)")
    parser.add_argument("--fusion-centrality-weight", type=float, default=None, help="Weight w in score ranking (default: 0.5)")
    parser.add_argument("--centrality-mode", "--gnms-mode", choices=["v4", "co_v4", "pe_v2", "pe_v4", "co_v2", "original"], default=None, help="Centrality kernel formula (default: v4)")
    parser.add_argument("--sigma-scale", type=float, default=None, help="Gaussian sigma scale for co_v4 (default: 0.25)")
    parser.add_argument("--tau-scale", type=float, default=None, help="Sigmoid temperature scale for pe_v4 (default: 0.3333)")
    parser.add_argument("--class-aware", dest="class_aware", action="store_true", default=None, help="Class-aware suppression")
    parser.add_argument("--class-agnostic", dest="class_aware", action="store_false", default=None, help="Class-agnostic suppression")

    # Grid & Slicing
    parser.add_argument("--grid-size", "--tile-size", type=int, default=None, help="Coverage grid slice size in pixels (default: 640)")
    parser.add_argument("--zoom-size", "--target-tile-size", type=int, default=None, help="Layer 2 zoom window crop size in pixels (default: 320)")
    parser.add_argument("--overlap-ratio", "--overlap", type=float, default=None, help="Tile overlap ratio (default: 0.2)")
    parser.add_argument("--enable-zoom", dest="enable_zoom", action="store_true", default=None, help="Enable Layer 2 zoom refinement")
    parser.add_argument("--no-zoom", dest="enable_zoom", action="store_false", default=None, help="Disable Layer 2 zoom refinement")
    parser.add_argument("--max-targets", type=int, default=None, help="Maximum dynamic zoom crop budget (default: 6)")
    parser.add_argument("--max-patch", type=int, default=None, help="Total patch ceiling budget")

    # Selection & Prior Clustering
    parser.add_argument("--target-select", choices=["uncertain", "score", "density"], default=None, help="Zoom allocation policy (default: uncertain)")
    parser.add_argument("--target-min-count", type=int, default=None, help="Minimum priors to anchor zoom window (default: 2)")
    parser.add_argument("--uncertain-max-score", type=float, default=None, help="Upper confidence for uncertain priors (default: 0.5)")
    parser.add_argument("--uncertain-max-size", type=int, default=None, help="Max box side px for uncertain priors (default: 64)")
    parser.add_argument("--cluster-eps", type=float, default=None, help="DBSCAN clustering distance eps (default: 120)")
    parser.add_argument("--cluster-min-samples", type=int, default=None, help="DBSCAN min samples (default: 2)")

    # Effective Radius & Routing
    parser.add_argument("--routing", dest="routing", action="store_true", default=None, help="Enable Tile Effective Radius routing")
    parser.add_argument("--no-routing", dest="routing", action="store_false", default=None, help="Disable Tile Effective Radius routing")
    parser.add_argument("--route-conf", type=float, default=None, help="Min confidence evaluated for routing radius (default: 0.05)")
    parser.add_argument("--r-eff-threshold", type=float, default=None, help="Effective Radius routing threshold (default: 0.35)")
    parser.add_argument("--alpha-c", type=float, default=None, help="Density scaling factor alpha_c (default: 1.0)")
    parser.add_argument("--alpha", type=float, default=None, help="Manual override for density alpha")
    parser.add_argument("--radius", type=float, default=None, help="Manual override for foveal radius")
    parser.add_argument("--ocl", choices=["image", "tile"], default=None, help="Operation calculation level (default: image)")

    # Boundary Filtering & Containment
    parser.add_argument("--zoom-filter", dest="zoom_filter", action="store_true", default=None, help="Enable zoom scale-aware filter")
    parser.add_argument("--no-zoom-filter", dest="zoom_filter", action="store_false", default=None, help="Disable zoom scale-aware filter")
    parser.add_argument("--zoom-max-box", type=int, default=None, help="Max box px allowed from zoom crops (default: 160)")
    parser.add_argument("--edge-px", type=int, default=None, help="Margin px to reject boundary edge boxes (default: 2)")
    parser.add_argument("--base-trust-px", type=int, default=None, help="Size px above which base boxes receive C=1.1 (default: 160)")
    parser.add_argument("--base-centrality-scale", type=float, default=None, help="Centrality multiplier for smaller base boxes (default: 0.5)")
    parser.add_argument("--fragment-contain", type=float, default=None, help="Containment threshold for dropping interior fragments (default: 0.8)")
    parser.add_argument("--grid-edge-drop", dest="grid_edge_drop", action="store_true", default=None, help="Drop boxes cut by inner grid seams")
    parser.add_argument("--no-grid-edge-drop", dest="grid_edge_drop", action="store_false", default=None, help="Keep boxes cut by grid seams")
    parser.add_argument("--frs", dest="frs", action="store_true", default=None, help="Enable Foveated Redundancy Suppression")
    parser.add_argument("--no-frs", dest="frs", action="store_false", default=None, help="Disable Foveated Redundancy Suppression")
    parser.add_argument("--frs-dynamic", dest="frs_dynamic", action="store_true", default=None, help="Enable dynamic rho sizing for FRS")
    parser.add_argument("--no-frs-dynamic", dest="frs_dynamic", action="store_false", default=None, help="Disable dynamic rho sizing for FRS")
    return parser


def extract_hyperparameters(args) -> Dict[str, Any]:
    """Extract non-None hyperparameter values from parsed CLI arguments namespace."""
    hyperparams = {}
    for key in KNOWN_HYPERPARAM_KEYS:
        if key in ("variant", "device", "model"):
            continue
        val = getattr(args, key, None)
        if val is not None:
            hyperparams[key] = val
    return hyperparams


def run_server(
    host: str = "0.0.0.0",
    port: int = 5000,
    variant: str = "base",
    model: str = "yolov8x.pt",
    device: Optional[str] = None,
    **detector_kwargs,
):
    """Entrypoint to launch the standalone HTTP endpoint server."""
    app = create_app(variant=variant, model=model, device=device, **detector_kwargs)
    banner = [
        "=" * 64,
        f"  YOLF Inference REST Server v{__version__}",
        f"  Listening on:   http://{host}:{port}",
        f"  Model:          {model}",
        f"  Variant:        {variant.upper()}",
        f"  Active Device:  {app.config['YOLF_DEVICE']}",
        f"  Active Defaults:{app.config.get('SERVER_DEFAULTS', {})}",
        "=" * 64,
    ]
    print("\n" + "\n".join(banner) + "\n", flush=True)
    logger.info(f"Starting server on http://{host}:{port}")
    app.run(host=host, port=port)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="YOLF Isolated REST API Server with Full Hyperparameter CLI")
    parser.add_argument("--host", default=os.environ.get("YOLF_HOST", "0.0.0.0"), help="Host address")
    parser.add_argument("--port", "-p", type=int, default=int(os.environ.get("YOLF_PORT", "5000")), help="Port number")
    parser.add_argument("--variant", "-V", default=os.environ.get("YOLF_VARIANT", "base"), choices=["base", "a", "s"], help="YOLF variant")
    parser.add_argument("--model", "-m", default=os.environ.get("YOLF_MODEL", "yolov8x.pt"), help="Model checkpoint path or name")
    parser.add_argument("--device", "-d", default=os.environ.get("YOLF_DEVICE", None), help="Hardware device (cuda, mps, xpu, cpu)")
    add_hyperparameter_args(parser)
    args = parser.parse_args()

    hyperparams = extract_hyperparameters(args)
    run_server(host=args.host, port=args.port, variant=args.variant, model=args.model, device=args.device, **hyperparams)
