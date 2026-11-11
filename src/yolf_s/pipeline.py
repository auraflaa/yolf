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
YOLF-S Standard Pipeline Execution
==================================
Static-First Adaptive Inference for Small-Object Detection.
Implements the 6-stage pipeline:
1. Static Grid Generation (n x m non-overlapping tiles)
2. Batched Static Inference
3. Tile-Level Effective Radius Routing (Direct vs Refinement)
4. Dynamic Object-Focused Tiling (320px Zoom Crops)
5. Dynamic Batched Inference & Scale-Aware Zoom Filtering
6. Single Shared Centrality NMS Fusion
"""

import base64
import os
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
import torch

from yolf.common.logger import Logger
from yolf.errors import InferenceError, InvalidImageError, YOLFError
from yolf.params import coalesce, to_bool
from yolf_s import utils
from yolf_s.config import Config
from yolf_s.predictor import Dataset, Predictor


def load_image(json_data: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    """Load an image from local file path, Base64 data, URL, or in-memory numpy array."""
    # 0. Direct in-memory numpy array
    if 'image' in json_data and isinstance(json_data['image'], np.ndarray):
        return json_data['image'], json_data.get('image_path', 'memory_image')

    # 1. Local path
    if 'image_path' in json_data and json_data['image_path']:
        image_path = json_data['image_path']
        if os.path.exists(image_path):
            img = cv2.imread(image_path)
            if img is not None:
                return img, image_path
            raise InvalidImageError(
                f"Failed to decode image at path: {image_path}",
                code="IMAGE_DECODE_FAILED",
                details={"path": image_path},
                remediation="Verify that the file is a readable JPEG/PNG/TIFF image.",
            )

    # 2. Base64 encoded string
    for key in ['image_base64', 'image']:
        if key in json_data and json_data[key]:
            data_str = json_data[key]
            if isinstance(data_str, str):
                if data_str.startswith('data:image'):
                    header, data_str = data_str.split(';base64,', 1)
                try:
                    img_bytes = base64.b64decode(data_str)
                    nparr = np.frombuffer(img_bytes, np.uint8)
                    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    if img is not None:
                        return img, "base64_upload"
                except Exception:
                    pass

    # 3. URL
    if 'image_url' in json_data and json_data['image_url']:
        url = json_data['image_url']
        try:
            resp = requests.get(url, timeout=10)
            if resp.status_code == 200:
                nparr = np.frombuffer(resp.content, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if img is not None:
                    return img, url
        except Exception as e:
            raise InvalidImageError(
                f"Failed to download image from URL: {url}",
                code="IMAGE_DOWNLOAD_FAILED",
                details={"url": url, "error": str(e)},
                remediation="Check the URL, network access, and that the response is an image.",
            ) from e

    raise InvalidImageError(
        "No valid image input found in request (provide image_path, image_base64, or image_url).",
        code="NO_IMAGE_INPUT",
        remediation="Pass a local path, a base64 payload, or an image URL.",
    )


def _to_candidates(
    per_crop_detections: List[List[Tuple[int, int, int, int, float, str]]],
    windows: List[Tuple[int, int, int, int]],
    ids: List[str],
    stage: str,
    gnms_mode: str,
    cfg: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Map crop-local detections to global candidates with provenance and geometric centrality."""
    cands = []
    for rows, win, cid in zip(per_crop_detections, windows, ids):
        for x1, y1, x2, y2, score, label in rows:
            gx1, gy1, gx2, gy2 = utils.map_patch_pred_frame_pred([x1, y1, x2, y2], win[0], win[1])
            cands.append({
                'bbox': [gx1, gy1, gx2, gy2],
                'local_bbox': [x1, y1, x2, y2],
                'score': float(score),
                'label': str(label),
                'stage': stage,
                'source_id': str(cid),
                'source_window': tuple(win),
                'centrality': float(utils.calculate_centrality(
                    [x1, y1, x2, y2], win, score, gnms_mode, cfg
                )),
            })
    return cands


def _extract_crops_results(
    dataset_instance: Dataset,
    detections_list: List[torch.Tensor],
    ratios: List[float],
    dwdhs: List[Tuple[float, float]]
) -> List[List[Tuple[int, int, int, int, float, str]]]:
    """Parse detector batch outputs into list of [x1, y1, x2, y2, score, label] per crop."""
    out = []
    for det, ratio, dwdh in zip(detections_list, ratios, dwdhs):
        det_np = det.detach().cpu().numpy()
        rows = []
        for d in det_np.reshape(-1, 6):
            bbox = (d[:4] - np.array(dwdh * 2)) / ratio
            x1, y1, x2, y2 = bbox.round().astype(np.int32).tolist()
            label = dataset_instance.label(int(d[5]))
            if label == 'p':
                label = 'person'
            if label not in dataset_instance.include:
                continue
            rows.append((x1, y1, x2, y2, float(d[4]), label))
        out.append(rows)
    return out


def run_pipeline(
    json_data: Dict[str, Any],
    dataset: str,
    dataset_instance: Optional[Dataset] = None,
    server_config: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Execute the YOLF-S Static-First adaptive inference pipeline."""
    pipeline_start = time.perf_counter()
    request_keys = set(json_data.keys())
    try:
        # Resolve dataset instance
        if dataset_instance is None:
            if Predictor.instance is None or dataset not in Predictor.datasets:
                Predictor.initialize(model_name=json_data.get('model'))
            dataset_instance = Predictor.datasets[dataset]

        # Resolve config with priority: config.yaml -> server CLI -> request payload
        cfg_mgr = Config()
        cfg = cfg_mgr.merge_params(server_config=server_config, request_payload=json_data)

        # Hyperparameters
        input_size = int(Predictor.input_size)
        # ``static_tile_size``/``static_overlap`` are the canonical YOLF-S
        # spellings used by the research harness; ``tile_size``/``overlap`` are
        # the productized aliases.
        tile_size = cfg.get('static_tile_size', cfg.get('tile_size', 640))
        target_tile = int(cfg.get('target_tile_size', 320))
        overlap = float(cfg.get('static_overlap', cfg.get('overlap', 0.0)))
        budget = max(0, int(cfg.get('max_targets', 6)))
        route_conf = float(cfg.get('route_conf', 0.05))
        alpha_c = float(cfg.get('alpha_c', 1.0))
        manual_alpha = cfg.get('alpha')
        manual_radius = cfg.get('radius')
        ocl = str(cfg.get('route_ocl', cfg.get('ocl', 'tile'))).lower()
        use_routing = bool(str(cfg.get('routing', True)).lower() in ('1', 'true', 'yes'))
        use_dynamic = bool(str(cfg.get('dynamic', True)).lower() in ('1', 'true', 'yes'))
        dynamic_select = str(cfg.get('dynamic_select', 'uncertain')).lower()
        zoom_filter = bool(str(cfg.get('zoom_filter', True)).lower() in ('1', 'true', 'yes'))
        zoom_max_box = float(cfg.get('zoom_max_box', target_tile / 2.0))
        edge_px = int(cfg.get('edge_px', 2))
        fusion_weight = float(cfg.get('fusion_centrality_weight', 0.5))
        global_nms_thresh = float(coalesce(
            json_data, cfg, 'global_nms_threshold', 'fusion_iou_threshold',
            default=0.4, explicit=request_keys,
        ))
        gnms_mode = str(cfg.get('gnms_mode', 'centrality')).lower()
        class_aware = bool(str(cfg.get('class_aware', True)).lower() in ('1', 'true', 'yes'))
        confidence = float(coalesce(
            json_data, cfg, 'confidence', default=0.25, explicit=request_keys
        ))
        threshold = float(coalesce(
            json_data, cfg, 'iou_threshold', 'threshold',
            default=0.45, explicit=request_keys,
        ))
        base_pass_iou = float(coalesce(
            json_data, cfg, 'base_pass_iou',
            default=threshold, explicit=request_keys,
        ))
        frs_enabled = to_bool(coalesce(
            json_data, cfg, 'frs', default=True, explicit=request_keys
        ), default=True)
        frs_dynamic = to_bool(coalesce(
            json_data, cfg, 'frs_dynamic', default=True, explicit=request_keys
        ), default=True)
        diagnostics = bool(str(cfg.get('diagnostics', False)).lower() in ('1', 'true', 'yes'))

        # Load image
        t_decode_start = time.perf_counter()
        image, image_identifier = load_image(json_data)
        decode_time = time.perf_counter() - t_decode_start
        height, width, _ = image.shape
        target_tile = max(64, min(target_tile, max(width, height)))

        # -------------------------------------------------------------------
        # Stage 1: Static Grid Generation
        # -------------------------------------------------------------------
        cols, rows = utils.parse_grid_size(cfg.get('grid_size'), width, height, input_size)
        tiles = utils.static_grid(width, height, cols, rows, tile_size, overlap)

        # -------------------------------------------------------------------
        # Stage 2: Batched Static Tile Inference
        # -------------------------------------------------------------------
        t0 = time.perf_counter()
        crops = [image[t['window'][1]:t['window'][3], t['window'][0]:t['window'][2]] for t in tiles]
        dets_list, ratios, dwdhs = dataset_instance.predict_batch(crops, conf=confidence, iou=threshold)
        static_raw = _extract_crops_results(dataset_instance, dets_list, ratios, dwdhs)
        static_time = time.perf_counter() - t0

        static_cands = _to_candidates(
            static_raw, [t['window'] for t in tiles], [t['id'] for t in tiles],
            'static', gnms_mode, cfg
        )
        static_pixels = sum((t['window'][2] - t['window'][0]) * (t['window'][3] - t['window'][1]) for t in tiles)

        # -------------------------------------------------------------------
        # Stage 3: Tile-Level Effective Radius Routing
        # -------------------------------------------------------------------
        t0 = time.perf_counter()
        radii = {}
        if use_routing:
            population = [c for c in static_cands if c['score'] >= route_conf]
            radii = utils.tile_radii(tiles, population, input_size, ocl, alpha_c, manual_alpha, manual_radius)
            direct, refine, unrouted = utils.route(static_cands, tiles, radii, route_conf)
        else:
            for c in static_cands:
                c['route'] = 'direct'
            direct, refine, unrouted = list(static_cands), [], []
        routing_time = time.perf_counter() - t0

        # -------------------------------------------------------------------
        # Stage 4: Dynamic Object-Focused Zoom Window Placement
        # -------------------------------------------------------------------
        t0 = time.perf_counter()
        frs_radius = 0.0 if not frs_enabled else 0.85
        if frs_enabled and frs_dynamic and refine:
            _, frs_radius = utils.effective_radius(
                [utils._obj_scale(c['bbox'], input_size) for c in direct + refine],
                alpha_c, manual_alpha, manual_radius
            )

        windows = []
        if use_dynamic and refine and budget > 0:
            windows = utils.dynamic_windows(
                refine, width, height, target_tile, budget, dynamic_select, frs_radius
            )

        # -------------------------------------------------------------------
        # Stage 5: Dynamic Batched Inference & Scale-Aware Zoom Filtering
        # -------------------------------------------------------------------
        dyn_cands = []
        dyn_dropped = 0
        dyn_pixels = 0
        if windows:
            dyn_crops = [image[w[1]:w[3], w[0]:w[2]] for w in windows]
            dyn_pixels = sum((w[2] - w[0]) * (w[3] - w[1]) for w in windows)
            d_dets, d_rats, d_pads = dataset_instance.predict_batch(dyn_crops, conf=confidence, iou=threshold)
            dyn_raw = _extract_crops_results(dataset_instance, d_dets, d_rats, d_pads)

            if zoom_filter:
                kept_raw = []
                for rows_, w in zip(dyn_raw, windows):
                    keep = [
                        r for r in rows_
                        if utils.keep_zoom_detection(r[:4], w, width, height, zoom_max_box, edge_px)
                    ]
                    dyn_dropped += len(rows_) - len(keep)
                    kept_raw.append(keep)
                dyn_raw = kept_raw

            dyn_cands = _to_candidates(
                dyn_raw, windows, [f'd{k}' for k in range(len(windows))],
                'dynamic', gnms_mode, cfg
            )
        dynamic_time = time.perf_counter() - t0

        # -------------------------------------------------------------------
        # Stage 6: Single Shared Centrality NMS Fusion
        # -------------------------------------------------------------------
        t0 = time.perf_counter()
        nms_inputs = direct + refine + unrouted + dyn_cands
        kept, suppressed, fusion_details = utils.global_nms(
            nms_inputs, iou_threshold=global_nms_thresh,
            centrality_weight=fusion_weight, class_aware=class_aware,
            return_details=True,
        )
        kept = [c for c in kept if c['score'] >= confidence]
        final_ids = {id(c) for c in kept}
        nms_time = time.perf_counter() - t0
        bounding_boxes = utils.to_output(kept)
        total_latency = time.perf_counter() - pipeline_start

        # Stage Metrics
        stage_metrics = {
            'variant': 'yolf_s',
            'image_decode': round(decode_time, 4),
            'tiles_count': len(tiles) + len(windows),
            'base_pass_inference': 0,
            'grid_tiles': len(tiles),
            'targeted_tiles': len(windows),
            'static_grid': [cols, rows],
            'static_tile_size': tile_size,
            'static_overlap': overlap,
            'static_tiles': len(tiles),
            'static_detections': len(static_cands),
            'direct_candidates': len(direct),
            'refinement_candidates': len(refine),
            'unrouted_candidates': len(unrouted),
            'refinement_uncovered': sum(1 for c in refine if c.get('crop_id') is None),
            'dynamic_crops': len(windows),
            'dynamic_detections': len(dyn_cands),
            'dynamic_dropped': dyn_dropped,
            'nms_inputs': len(nms_inputs),
            'final_detections': len(bounding_boxes),
            'static_inference': round(static_time, 4),
            'routing_time': round(routing_time, 4),
            'dynamic_inference': round(dynamic_time, 4),
            'global_nms': round(nms_time, 4),
            'total_latency': round(total_latency, 4),
            'crop_pixels': static_pixels + dyn_pixels,
            'scoring_method': utils.scoring_method(gnms_mode, fusion_weight),
            'gnms_mode': gnms_mode,
            'fusion_centrality_weight': fusion_weight,
            'global_nms_threshold': global_nms_thresh,
            'base_pass_iou': round(base_pass_iou, 4),
            'frs': frs_enabled,
            'frs_dynamic': frs_dynamic,
            'frs_radius': round(float(frs_radius), 4),
            'class_aware': class_aware,
            'routing': use_routing,
            'dynamic': use_dynamic,
            'route_conf': route_conf,
            'dynamic_select': dynamic_select,
            'target_tile_size': target_tile,
            'max_targets': budget,
            'zoom_filter': zoom_filter,
            'zoom_max_box': zoom_max_box,
            'tile_radius_list': sorted({round(r[1], 4) for r in radii.values()}) if radii else [],
            'tile_alpha_list': sorted({round(r[0], 4) for r in radii.values()}) if radii else [],
            'suppressed_centrality_list': [round(c, 4) for c in suppressed],
        }

        out = {
            'predicted': image_identifier,
            'predict_time': round(total_latency, 4),
            'min_confidence': confidence,
            'applied_threshold': threshold,
            'prediction_type': 'yolf_s',
            'stage_metrics': stage_metrics,
            'bounding_boxes': bounding_boxes,
            'status': 'success',
        }

        if diagnostics:
            detail_by_index = {int(d['index']): d for d in fusion_details}
            candidate_diagnostics = []
            for index, candidate in enumerate(nms_inputs):
                detail = detail_by_index.get(index, {})
                candidate_diagnostics.append({
                    'index': index,
                    'bbox': [round(float(value), 2) for value in candidate['bbox']],
                    'label': candidate['label'],
                    'score': round(float(candidate['score']), 4),
                    'centrality': round(float(candidate['centrality']), 4),
                    'stage': candidate.get('stage'),
                    'source_id': candidate.get('source_id'),
                    'source_window': (
                        list(candidate['source_window'])
                        if candidate.get('source_window') is not None
                        else None
                    ),
                    'route': candidate.get('route'),
                    'kept': bool(detail.get('kept', False)),
                    'final': id(candidate) in final_ids,
                    'rank': detail.get('rank'),
                    'suppressed_by': detail.get('suppressed_by'),
                    'iou_with_winner': detail.get('iou_with_winner'),
                })
            out['diagnostics'] = {
                'tiles': [{'id': t['id'], 'window': list(t['window']),
                           'radius': round(radii[t['id']][1], 4) if t['id'] in radii else None} for t in tiles],
                'dynamic_crops': [list(w) for w in windows],
                'dynamic_tiles': [
                    {'id': f'd{index}', 'window': list(window)}
                    for index, window in enumerate(windows)
                ],
                'routing': [{'bbox': c['bbox'], 'score': round(c['score'], 4), 'source_id': c['source_id'],
                             'route': c['route'], 'relevant_tiles': c.get('relevant_tiles'),
                             'crop_id': c.get('crop_id')} for c in static_cands],
                'candidates': candidate_diagnostics,
                'fusion': {
                    'mode': 'centrality_nms',
                    'iou_threshold': round(float(global_nms_thresh), 4),
                    'centrality_weight': round(float(fusion_weight), 4),
                    'class_aware': bool(class_aware),
                    'inputs': len(nms_inputs),
                    'nms_kept': sum(1 for d in fusion_details if d['kept']),
                    'suppressed': sum(1 for d in fusion_details if not d['kept']),
                    'final': len(kept),
                },
                'final': [{'bbox': c['bbox'], 'label': c['label'], 'score': c['score'],
                           'centrality': round(c['centrality'], 4), 'stage': c['stage'],
                           'source_id': c['source_id']} for c in kept],
            }

        Logger.info(f"YOLF-S predicted [{os.path.basename(str(image_identifier))}] in {total_latency:.2f}s "
                    f"({len(tiles)} static + {len(windows)} dynamic tiles, {len(bounding_boxes)} detections)")
        return out

    except YOLFError:
        raise
    except Exception as ex:
        traceback.print_exc()
        Logger.critical(f"Exception in yolf_s.run_pipeline: {ex}")
        raise InferenceError(
            f"YOLF-S inference failed: {ex}",
            code="PIPELINE_INFERENCE_FAILED",
            details={"error": str(ex)},
            remediation="Inspect the traceback, verify the model/device, and retry with --debug.",
        ) from ex
