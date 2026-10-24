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
YOLF-S Flask Server Runner
==========================
Provides HTTP REST endpoints for YOLF-S (Static-First Adaptive Inference).
Exposes configurable CLI flags for all hyperparameters, supporting runtime
overrides at both server-launch and per-request levels.
"""

import os
import sys
import gc
import time
import json
import argparse
import warnings
import concurrent.futures
from flask import Flask, request, jsonify

# Silence OpenVINO/device trace noise
os.environ["ZE_LOADER_DEBUG_TRACE"] = "0"
warnings.filterwarnings("ignore", category=UserWarning, message=".*XPU.*")
warnings.filterwarnings("ignore", category=UserWarning, module="torch.xpu")

# Ensure repository root is on sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.yolf_s.logger import Logger
from src.yolf_s.predictor import Predictor
from src.yolf_s import pipeline
from src.yolf_s.config import Config

app = Flask(__name__)
num_neurocores = 1
app_executor = concurrent.futures.ThreadPoolExecutor(max_workers=num_neurocores * 2)


@app.route('/sample', methods=['GET'])
@app.route('/health', methods=['GET'])
def health():
    return {'status': 'healthy', 'variant': 'yolf_s'}


@app.route('/predict_yolt', methods=['POST'])
@app.route('/predict_yolf_s', methods=['POST'])
@app.route('/predict', methods=['POST'])
def predict_endpoint():
    endpoint_start = time.perf_counter()
    req_json = request.get_json(force=True) or {}

    confs = {}
    for m in req_json.get('models', {}):
        confs[m] = float(req_json['models'][m]['confidence'])

    image_id = req_json.get('image_path') or req_json.get('image_url') or 'base64_upload'
    json_response = {
        "bounding_boxes": [],
        "min_confidence": confs,
        "predict_time": 0,
        "predicted": image_id,
        "status": "success",
        "variant": "yolf_s"
    }

    def _execute(dataset_name):
        return pipeline.run_pipeline(
            json_data=req_json,
            dataset=dataset_name,
            server_config=app.config
        )

    futures = {}
    for dataset in Predictor.datasets:
        fut = app_executor.submit(_execute, dataset)
        futures[fut] = dataset

    for fut in concurrent.futures.as_completed(futures):
        dataset = futures[fut]
        try:
            resp = fut.result()
            if resp.get('status') != 'success':
                Logger.error(f"Error in YOLF-S inference for {dataset}: {resp.get('message')}")
                json_response['status'] = 'partial_error'
                json_response.setdefault('errors', []).append(resp)
                continue

            json_response['bounding_boxes'].extend(resp.get('bounding_boxes', []))
            json_response['predict_time'] += resp.get('predict_time', 0.0)
            if 'predicted' in resp:
                json_response['predicted'] = resp['predicted']
            if 'stage_metrics' in resp:
                json_response.setdefault('stage_metrics', {})[dataset] = resp['stage_metrics']
            if 'diagnostics' in resp:
                json_response.setdefault('diagnostics', {})[dataset] = resp['diagnostics']
        except Exception as e:
            Logger.critical(f"Exception processing YOLF-S for {dataset}: {e}")
            json_response['status'] = 'critical_error'
            json_response.setdefault('errors', []).append({'dataset': dataset, 'message': str(e)})

    return jsonify(json_response)


def build_parser():
    parser = argparse.ArgumentParser(description='YOLF-S (Static-First) Inference Server')
    parser.add_argument('--port', type=int, default=None, help='Service port')
    parser.add_argument('--host', type=str, default=None, help='Host address')
    parser.add_argument('--model', type=str, default=None, help='Model name or checkpoint path')

    # Static Grid Hyperparameters
    parser.add_argument('--tile-size', type=int, default=None, help='Static tile size (default: 640)')
    parser.add_argument('--overlap', type=float, default=None, help='Static tile overlap fraction (default: 0.0)')
    parser.add_argument('--grid-size', type=str, default=None, help='Custom grid size as cols,rows or single integer')

    # Effective Radius & Routing Hyperparameters
    parser.add_argument('--routing', type=lambda x: str(x).lower() in ('true', '1', 'yes'), default=None,
                        help='Enable Effective Radius routing')
    parser.add_argument('--route-conf', type=float, default=None,
                        help='Confidence threshold for objects included in tile effective radius')
    parser.add_argument('--alpha-c', type=float, default=None, help='Effective radius density scaling coefficient')
    parser.add_argument('--alpha', type=float, default=None, help='Manual override for alpha')
    parser.add_argument('--radius', type=float, default=None, help='Manual override for radius')
    parser.add_argument('--ocl', type=str, choices=['tile', 'image'], default=None,
                        help='Operation calculation level (tile or image)')

    # Dynamic Zoom Hyperparameters
    parser.add_argument('--dynamic', type=lambda x: str(x).lower() in ('true', '1', 'yes'), default=None,
                        help='Enable dynamic refinement pass')
    parser.add_argument('--dynamic-select', type=str, choices=['uncertain', 'score', 'density', 'cover', 'frs'],
                        default=None, help='Dynamic crop placement policy')
    parser.add_argument('--target-tile-size', type=int, default=None,
                        help='Dynamic zoom refinement crop dimension (default: 320)')
    parser.add_argument('--max-targets', type=int, default=None,
                        help='Dynamic zoom crop budget (default: 6)')
    parser.add_argument('--zoom-filter', type=lambda x: str(x).lower() in ('true', '1', 'yes'), default=None,
                        help='Enable scale-aware filter on zoom crop detections')
    parser.add_argument('--zoom-max-box', type=float, default=None,
                        help='Max object dimension (px) allowed from zoom crops')
    parser.add_argument('--edge-px', type=int, default=None,
                        help='Margin (px) to reject truncated border objects in zoom crops')

    # Centrality NMS & Fusion Hyperparameters
    parser.add_argument('--fusion-centrality-weight', type=float, default=None,
                        help='Weight w_cent in centrality-weighted NMS ranking (default: 0.5)')
    parser.add_argument('--global-nms-threshold', type=float, default=None,
                        help='IoU threshold for global NMS suppression (default: 0.4)')
    parser.add_argument('--gnms-mode', type=str,
                        choices=['co_v4', 'pe_v2', 'co_v2', 'pe_v4', 'original', 'base'],
                        default=None, help='Centrality scoring kernel')
    parser.add_argument('--class-aware', type=lambda x: str(x).lower() in ('true', '1', 'yes'), default=None,
                        help='Run class-aware NMS (true) or class-agnostic NMS (false)')

    # Kernel Parameters
    parser.add_argument('--sigma-scale', type=float, default=None, help='co_v4 Gaussian kernel scale')
    parser.add_argument('--tau-scale', type=float, default=None, help='pe_v4 sigmoid temperature scale')
    parser.add_argument('--beta', type=float, default=None, help='Scale exponent for co_v2/pe_v2')
    parser.add_argument('--s-min', type=float, default=None, help='Scale floor for co_v2/pe_v2')
    parser.add_argument('--lambda-pe', type=float, default=None, help='PE penalty scaling')

    # Detection Thresholds
    parser.add_argument('--confidence', type=float, default=None, help='Model confidence threshold')
    parser.add_argument('--threshold', type=float, default=None, help='Model IoU threshold')
    parser.add_argument('--diagnostics', action='store_true', default=None, help='Enable routing and candidate diagnostics')

    return parser


if __name__ == '__main__':
    parser = build_parser()
    args = parser.parse_args()

    # Store CLI parameters in Flask config
    app.config['HOST'] = args.host
    app.config['PORT'] = args.port
    app.config['MODEL'] = args.model
    app.config['TILE_SIZE'] = args.tile_size
    app.config['OVERLAP'] = args.overlap
    app.config['GRID_SIZE'] = args.grid_size
    app.config['ROUTING'] = args.routing
    app.config['ROUTE_CONF'] = args.route_conf
    app.config['ALPHA_C'] = args.alpha_c
    app.config['ALPHA'] = args.alpha
    app.config['RADIUS'] = args.radius
    app.config['OCL'] = args.ocl
    app.config['DYNAMIC'] = args.dynamic
    app.config['DYNAMIC_SELECT'] = args.dynamic_select
    app.config['TARGET_TILE_SIZE'] = args.target_tile_size
    app.config['MAX_TARGETS'] = args.max_targets
    app.config['ZOOM_FILTER'] = args.zoom_filter
    app.config['ZOOM_MAX_BOX'] = args.zoom_max_box
    app.config['EDGE_PX'] = args.edge_px
    app.config['FUSION_CENTRALITY_WEIGHT'] = args.fusion_centrality_weight
    app.config['GLOBAL_NMS_THRESHOLD'] = args.global_nms_threshold
    app.config['GNMS_MODE'] = args.gnms_mode
    app.config['CLASS_AWARE'] = args.class_aware
    app.config['SIGMA_SCALE'] = args.sigma_scale
    app.config['TAU_SCALE'] = args.tau_scale
    app.config['BETA'] = args.beta
    app.config['S_MIN'] = args.s_min
    app.config['LAMBDA_PE'] = args.lambda_pe
    app.config['CONFIDENCE'] = args.confidence
    app.config['THRESHOLD'] = args.threshold
    app.config['DIAGNOSTICS'] = args.diagnostics

    # Initialize model
    Predictor.initialize(num_workers=num_neurocores, model_name=args.model)

    import torch
    cuda_available = torch.cuda.is_available()
    xpu_available = hasattr(torch, 'xpu') and torch.xpu.is_available()
    gpu_info = f"CUDA ({torch.cuda.get_device_name(0)})" if cuda_available else (
        f"XPU ({torch.xpu.get_device_name(0)})" if xpu_available else "CPU"
    )

    cfg_mgr = Config()
    eff = cfg_mgr.merge_params(server_config=app.config)

    host = eff.get('host', '0.0.0.0')
    port = int(eff.get('port', 8033))

    print("=" * 64)
    print("               YOLF-S SERVER ACTIVATION (STATIC-FIRST)")
    print("=" * 64)
    print(f"  Execution Device        : {gpu_info}")
    print(f"  Service Address         : http://{host}:{port}")
    print(f"  Active Model            : {eff.get('model')}")
    print("  STATIC GRID HYPERPARAMS :")
    print(f"    - Tile Size           : {eff.get('tile_size')} px")
    print(f"    - Overlap             : {eff.get('overlap')}")
    print(f"    - Grid Size           : {eff.get('grid_size') or 'auto'}")
    print("  ROUTING HYPERPARAMS     :")
    print(f"    - Routing Enabled     : {eff.get('routing')}")
    print(f"    - Route Confidence    : {eff.get('route_conf')}")
    print(f"    - OCL                 : {eff.get('ocl')}")
    print(f"    - Alpha_C             : {eff.get('alpha_c')}")
    print("  DYNAMIC ZOOM HYPERPARAMS:")
    print(f"    - Dynamic Enabled     : {eff.get('dynamic')}")
    print(f"    - Dynamic Select      : {eff.get('dynamic_select')}")
    print(f"    - Target Tile Size    : {eff.get('target_tile_size')} px")
    print(f"    - Max Targets (Budget): {eff.get('max_targets')}")
    print(f"    - Zoom Filter         : {eff.get('zoom_filter')}")
    print(f"    - Zoom Max Box        : {eff.get('zoom_max_box')} px")
    print("  FUSION HYPERPARAMS      :")
    print(f"    - GNMS Mode           : {eff.get('gnms_mode')}")
    print(f"    - Centrality Weight   : {eff.get('fusion_centrality_weight')}")
    print(f"    - Global NMS Thresh   : {eff.get('global_nms_threshold')}")
    print(f"    - Class Aware         : {eff.get('class_aware')}")
    print("=" * 64)

    try:
        app.run(host=host, port=port)
    except KeyboardInterrupt:
        Logger.info("YOLF-S server interrupted by user.")
    finally:
        Logger.info("YOLF-S predictor shutting down.")
        sys.exit(0)
