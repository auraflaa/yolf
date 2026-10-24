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
Yolf-A Flask Server Runner
==========================
Provides HTTP REST endpoints to run inference requests on the Yolf-A pipeline.
Supports local paths, URLs, and Base64-encoded image input formats.
"""

import os
import sys

# Ensure the project root is in the Python search path when run directly
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import warnings

# Silence OpenVINO/OneAPI trace environment variables
os.environ["ZE_LOADER_DEBUG_TRACE"] = "0"

# Ignore general / PyTorch XPU device warning noise
warnings.filterwarnings("ignore", category=UserWarning, message=".*XPU.*")
warnings.filterwarnings("ignore", category=UserWarning, module="torch.xpu")

import gc
import time
import json
import threading
from flask import Flask, request, jsonify, render_template
import concurrent.futures
from src.yolf_a import pipeline
import argparse

from src.yolf_a.logger import Logger
from src.yolf_a.predictor import Predictor

collect_call = 0
app = Flask(__name__)

num_neurocores = 1  
print(f"Using {num_neurocores} cores")

app_executor = concurrent.futures.ThreadPoolExecutor(max_workers=num_neurocores * 2)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict_yolt', methods=['POST'])
@app.route('/predict_yolf_a', methods=['POST'])
@app.route('/predict', methods=['POST'])
def yolt_prediction():
    endpoint_start = time.perf_counter()

    # parse datasets config
    confs = {}
    for m in request.json.get('models', {}):
        confs[m] = float(request.json['models'][m]['confidence'])
        
    json_response = {
        "bounding_boxes": [],
        "min_confidence": confs,
        "predict_time": 0,
        "predicted": request.json.get('image_path') or request.json.get('image_url') or 'base64_upload',
        "status": "success",
        "variant": "yolf_a"
    }
    
    def get_result(json_data, dataset):
        if 'ocl' not in json_data:
            json_data['ocl'] = app.config.get('DEFAULT_OCL', 'image')
        for key, conf_key in [
            ('gnms_mode', 'GNMS_MODE'), ('beta', 'GNMS_BETA'), ('s_min', 'GNMS_S_MIN'), 
            ('lambda_pe', 'GNMS_LAMBDA'), ('sigma_scale', 'GNMS_SIGMA_SCALE'), ('tau_scale', 'GNMS_TAU_SCALE'),
            ('confidence', 'CONFIDENCE'), 
            ('threshold', 'THRESHOLD'), ('global_nms_threshold', 'GLOBAL_NMS_THRESHOLD'),
            ('max_patch', 'MAX_PATCH'),
            ('target_select', 'TARGET_SELECT'), ('target_tile_size', 'TARGET_TILE_SIZE'),
            ('max_targets', 'MAX_TARGETS'), ('zoom_filter', 'ZOOM_FILTER'),
            ('zoom_max_box', 'ZOOM_MAX_BOX'), ('edge_px', 'EDGE_PX'),
            ('base_trust_px', 'BASE_TRUST_PX'), ('base_centrality_scale', 'BASE_CENTRALITY_SCALE'),
            ('fusion', 'FUSION'), ('fusion_centrality_weight', 'FUSION_CENTRALITY_WEIGHT'),
        ]:
            if app.config.get(conf_key) is not None and key not in json_data:
                json_data[key] = app.config[conf_key]
        return pipeline.run_pipeline(json_data, dataset, server_config=dict(app.config))

    futures = {}
    # Dispatch tasks to thread pool
    for dataset in Predictor.datasets:
        Logger.info(f'Submitting yolf_a task for {dataset}')
        fut = app_executor.submit(get_result, request.json, dataset)
        futures[fut] = dataset

    # gather results
    for fut in concurrent.futures.as_completed(futures):
        dataset = futures[fut]
        try:
            response = fut.result()
            if response['status'] != 'success':
                Logger.error(f"Error in yolf_a task for {dataset}: {response.get('message')}")
                json_response['status'] = 'partial_error'
                json_response.setdefault('errors', []).append(response)
                continue

            json_response['bounding_boxes'].extend(response['bounding_boxes'])
            json_response['predict_time'] += response['predict_time']
            if 'predicted' in response:
                json_response['predicted'] = response['predicted']
            if 'stage_metrics' in response:
                json_response.setdefault('stage_metrics', {})[dataset] = response['stage_metrics']
        except Exception as e:
            Logger.critical(f"Exception processing yolf_a future for {dataset}: {e}")
            json_response['status'] = 'critical_error'
            json_response.setdefault('errors', []).append({'dataset': dataset, 'message': str(e)})

    # Log metrics to jsonl
    try:
        log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'processing_metrics.jsonl')
        with open(log_path, 'a') as f:
            if json_response['status'] == 'success':
                endpoint_total = time.perf_counter() - endpoint_start
                log_data = {
                    'total_endpoint_time': endpoint_total,
                    'pipeline_core': json_response['predict_time'],
                    'stage_metrics': json_response.get('stage_metrics', {})
                }
                f.write(f"{json.dumps(log_data)}\n")
    except Exception as e:
        Logger.warning(f"Failed to record endpoint processing time: {e}")

    return jsonify(json_response)


@app.route('/sample', methods=['GET'])
@app.route('/health', methods=['GET'])
def sample():
    return {'text': 'success', 'status': 'healthy', 'variant': 'yolf_a'}


if __name__ == '__main__':
    from src.yolf_a.config import Config

    parser = argparse.ArgumentParser(description='YOLF-A Predict Runner')
    parser.add_argument('--port', type=int, default=None, help='Port to run the service on')
    parser.add_argument('--host', type=str, default=None, help='Host address to bind to')
    parser.add_argument('--model', type=str, default=None, help='Model name or path to run')
    parser.add_argument('--ocl', type=str, default=None, choices=['image', 'tile'], 
                        help='Operation calculation level for radius/centrality (image or tile)')
    parser.add_argument('--alpha_c', type=float, default=None, help='Effective radius density scaling coefficient')
    parser.add_argument('--alpha', type=float, default=None, help='Manual override for alpha')
    parser.add_argument('--radius', type=float, default=None, help='Manual override for radius')
    parser.add_argument('--gnms_mode', type=str, default=None, choices=['original', 'base', 'co', 'co_v1', 'co_v2', 'co_v4', 'pe', 'pe_v1', 'pe_v2', 'pe_v4'],
                        help='NMS centrality mode')
    parser.add_argument('--beta', type=float, default=None, help='Scale control exponent beta')
    parser.add_argument('--s_min', type=float, default=None, help='Minimum scale floor')
    parser.add_argument('--lambda_pe', type=float, default=None, help='PE scale multiplier lambda_pe')
    parser.add_argument('--sigma_scale', type=float, default=None, help='co_v4 Gaussian kernel sigma scale (sigma = sigma_scale * tile_dim)')
    parser.add_argument('--tau_scale', type=float, default=None, help='pe_v4 sigmoid temperature scale (tau = tau_scale * tile circumradius)')
    parser.add_argument('--confidence', type=float, default=None, help='Model confidence threshold')
    parser.add_argument('--threshold', type=float, default=None, help='Model prediction IoU threshold')
    parser.add_argument('--global_nms_threshold', type=float, default=None, help='Global NMS IoU threshold')
    parser.add_argument('--max_patch', type=int, default=None, help='Refinement tile budget')
    parser.add_argument('--grid_size', type=str, default=None, help='Grid dimensions [cols, rows]')

    # Modern Zooming & Fusion Hyperparameters
    parser.add_argument('--target_select', type=str, choices=['uncertain', 'score'], default=None,
                        help='Dynamic zoom targeting policy (uncertain or score)')
    parser.add_argument('--target_tile_size', type=int, default=None,
                        help='Targeted zoom crop size (e.g. 320 for 2x zoom into 640 detector)')
    parser.add_argument('--max_targets', type=int, default=None,
                        help='Max targeted zoom crops budget (default: 6)')
    parser.add_argument('--zoom_filter', type=lambda x: str(x).lower() in ('true', '1', 'yes'), default=None,
                        help='Filter truncated and oversized boxes from zoom crops')
    parser.add_argument('--zoom_max_box', type=float, default=None,
                        help='Max dimension (px) for detections kept from zoom crops')
    parser.add_argument('--edge_px', type=int, default=None,
                        help='Border margin (px) to reject truncated objects')
    parser.add_argument('--zoom_skip_large', type=float, default=None,
                        help='Skip zoom windows overlapping large detections')
    parser.add_argument('--zoom_skip_score', type=float, default=None,
                        help='Confidence floor for zoom_skip_large')
    parser.add_argument('--base_trust_px', type=float, default=None,
                        help='Threshold above which base-pass detections receive supreme trust (1.1)')
    parser.add_argument('--base_centrality_scale', type=float, default=None,
                        help='Centrality scaling factor for standard base-pass detections')
    parser.add_argument('--fusion', type=str, choices=['centrality_nms', 'legacy_gnms'], default=None,
                        help='Fusion method (centrality_nms or legacy_gnms)')
    parser.add_argument('--fusion_centrality_weight', type=float, default=None,
                        help='Centrality ranking weight in centrality_nms (default: 0.5)')
    parser.add_argument('--sort_by_centrality', action='store_true', default=None,
                        help='Sort initial discovery candidates by centrality')
    parser.add_argument('--diagnostics', action='store_true', default=None,
                        help='Enable detailed stage metrics')
    args = parser.parse_args()

    cfg_mgr = Config()
    eff = cfg_mgr.merge_params(server_config={k: v for k, v in vars(args).items() if v is not None})

    host = eff.get('host', '0.0.0.0')
    port = int(eff.get('port', 8001))
    model_name = eff.get('model')

    app.config['HOST'] = host
    app.config['PORT'] = port
    app.config['MODEL'] = model_name
    app.config['DEFAULT_OCL'] = eff.get('ocl')
    app.config['GNMS_MODE'] = eff.get('gnms_mode')
    app.config['GNMS_BETA'] = eff.get('beta')
    app.config['GNMS_S_MIN'] = eff.get('s_min')
    app.config['GNMS_LAMBDA'] = eff.get('lambda_pe')
    app.config['GNMS_SIGMA_SCALE'] = eff.get('sigma_scale')
    app.config['GNMS_TAU_SCALE'] = eff.get('tau_scale')
    app.config['CONFIDENCE'] = eff.get('confidence')
    app.config['THRESHOLD'] = eff.get('threshold')
    app.config['GLOBAL_NMS_THRESHOLD'] = eff.get('global_nms_threshold')
    app.config['MAX_PATCH'] = eff.get('max_patch')
    app.config['GRID_SIZE'] = eff.get('grid_size')
    app.config['GRID'] = eff.get('grid')
    app.config['TARGET_SELECT'] = eff.get('target_select')
    app.config['TARGET_TILE_SIZE'] = eff.get('target_tile_size')
    app.config['MAX_TARGETS'] = eff.get('max_targets')
    app.config['ZOOM_FILTER'] = eff.get('zoom_filter')
    app.config['ZOOM_MAX_BOX'] = eff.get('zoom_max_box')
    app.config['EDGE_PX'] = eff.get('edge_px')
    app.config['ZOOM_SKIP_LARGE'] = eff.get('zoom_skip_large')
    app.config['ZOOM_SKIP_SCORE'] = eff.get('zoom_skip_score')
    app.config['BASE_TRUST_PX'] = eff.get('base_trust_px')
    app.config['BASE_CENTRALITY_SCALE'] = eff.get('base_centrality_scale')
    app.config['FUSION'] = eff.get('fusion')
    app.config['FUSION_CENTRALITY_WEIGHT'] = eff.get('fusion_centrality_weight')
    app.config['ALPHA_C'] = eff.get('alpha_c')
    app.config['ALPHA'] = eff.get('alpha')
    app.config['RADIUS'] = eff.get('radius')
    app.config['SORT_BY_CENTRALITY'] = eff.get('sort_by_centrality')
    app.config['DIAGNOSTICS'] = eff.get('diagnostics')

    Predictor.initialize(num_workers=num_neurocores, model_name=model_name)

    # ── Device & Config diagnostics ──────────────────────────────────────────
    import torch
    
    xpu_available = hasattr(torch, 'xpu') and torch.xpu.is_available()
    cuda_available = torch.cuda.is_available()
    
    gpu_info = "None (CPU Fallback)"
    if cuda_available:
        gpu_info = f"CUDA ({torch.cuda.get_device_name(0)})"
    elif xpu_available:
        gpu_info = f"XPU ({torch.xpu.get_device_name(0)})"

    loaded_models = []
    for dname, ds in Predictor.datasets.items():
        m_path = getattr(ds, 'model_path', 'unknown')
        m_base = os.path.basename(m_path)
        loaded_models.append(f"{dname}: {m_base}")

    import yaml
    base_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(base_dir, 'config.yaml')
    with open(config_path, 'r') as f:
        config_yaml = yaml.safe_load(f)

    def get_effective(arg_val, yaml_key):
        return arg_val if arg_val is not None else config_yaml.get(yaml_key)

    print("="*60)
    print("                 YOLF-A SERVER ACTIVATION")
    print("="*60)
    print("  SOFTWARE & HARDWARE ENVIRONMENT:")
    print(f"    - PyTorch Version : {torch.__version__}")
    print(f"    - Execution GPU   : {gpu_info}")
    print(f"    - Cores Allocated : {num_neurocores}")
    print(f"    - Loaded Models   : {', '.join(loaded_models)}")
    print(f"    - Service Address : http://{host}:{port}")
    print("")
    print("  ACTIVE HYPERPARAMETERS:")
    print(f"    - Default OCL     : {eff.get('ocl')}")
    print(f"    - GNMS Mode       : {eff.get('gnms_mode')}")
    print(f"    - GNMS Beta       : {eff.get('beta')}")
    print(f"    - GNMS S_Min      : {eff.get('s_min')}")
    print(f"    - GNMS Lambda_PE  : {eff.get('lambda_pe')}")
    print(f"    - GNMS Sigma Scale: {eff.get('sigma_scale')}")
    print(f"    - GNMS Tau Scale  : {eff.get('tau_scale')}")
    print(f"    - Confidence Th.  : {eff.get('confidence')}")
    print(f"    - Match/IoU Th.   : {eff.get('threshold')}")
    print(f"    - Global NMS Th.  : {eff.get('global_nms_threshold')}")
    print(f"    - Max Patch (B)   : {eff.get('max_patch')}")
    print(f"    - Grid Size       : {eff.get('grid_size')}")
    print(f"    - Sort by Cent.   : {eff.get('sort_by_centrality')}")
    print(f"    - Target Select   : {eff.get('target_select')}")
    print(f"    - Target Tile Sz  : {eff.get('target_tile_size')}")
    print(f"    - Max Targets     : {eff.get('max_targets')}")
    print(f"    - Zoom Filter     : {eff.get('zoom_filter')}")
    print(f"    - Zoom Max Box    : {eff.get('zoom_max_box')}")
    print(f"    - Base Trust Px   : {eff.get('base_trust_px')}")
    print(f"    - Base Cent. Scale: {eff.get('base_centrality_scale')}")
    print(f"    - Fusion Mode     : {eff.get('fusion')}")
    print(f"    - Fusion Cent. Wt : {eff.get('fusion_centrality_weight')}")
    print("="*60)
    print("")
    try:
        app.run(host=host, port=port)
    except KeyboardInterrupt:
        Logger.info('Server interrupted by user (Ctrl+C).')
    finally:
        Logger.info('Yolf-A predictors stopping ...')
        sys.exit(0)
