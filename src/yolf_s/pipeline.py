# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for the full license text.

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

import os
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from yolf.common.image_loader import load_image_from_mapping
from yolf.common.logger import Logger
from yolf.common.spatial import resolve_grid_placement
from yolf.errors import ConfigurationError, InferenceError, YOLFError
from yolf.params import canonical_target_select, coalesce, normalize_params, parse_optional_float, to_bool
from yolf_s import utils
from yolf_s.config import Config
from yolf_s.predictor import Dataset, Predictor


def load_image(json_data: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    """Load an image from the pipeline payload fields.

    Delegates to the shared loader so remote URLs receive the same DNS-pinned
    SSRF checks and byte limits as the public API and REST server.
    """
    return load_image_from_mapping(json_data)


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
    include = dataset_instance.include
    label_fn = dataset_instance.label
    for det, ratio, dwdh in zip(detections_list, ratios, dwdhs):
        if det.numel() == 0:
            out.append([])
            continue
        det_np = det.detach().cpu().numpy().reshape(-1, 6)
        offset = np.asarray(dwdh, dtype=np.float64).reshape(-1)
        if offset.size == 2:
            offset = np.concatenate((offset, offset))
        offset = offset[:4] * 2.0
        boxes = np.round((det_np[:, :4] - offset) / ratio).astype(np.int32)
        rows = []
        for box, class_id, score in zip(boxes, det_np[:, 5], det_np[:, 4]):
            label = label_fn(int(class_id))
            if label == 'p':
                label = 'person'
            if label not in include:
                continue
            rows.append(
                (int(box[0]), int(box[1]), int(box[2]), int(box[3]), float(score), label)
            )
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
    request_keys = set(normalize_params(json_data))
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
        overlap = min(max(overlap, 0.0), 0.9)
        budget = max(0, int(cfg.get('max_targets', 6)))
        route_conf = float(cfg.get('route_conf', 0.05))
        alpha_c = float(cfg.get('alpha_c', 1.0))
        manual_alpha = cfg.get('alpha')
        manual_radius = cfg.get('radius')
        ocl = str(cfg.get('route_ocl', cfg.get('ocl', 'tile'))).lower()
        use_routing = to_bool(coalesce(json_data, cfg, 'routing', default=True, explicit=request_keys), default=True)
        dynamic_flag = to_bool(coalesce(json_data, cfg, 'dynamic', default=True, explicit=request_keys), default=True)
        enable_zoom_flag = to_bool(coalesce(json_data, cfg, 'enable_zoom', default=True, explicit=request_keys), default=True)
        use_dynamic = dynamic_flag and enable_zoom_flag
        raw_dynamic_select = coalesce(
            json_data, cfg, 'dynamic_select', default='uncertain', explicit=request_keys
        )
        if (
            'dynamic_select' not in request_keys
            and 'target_select' in request_keys
            and json_data.get('target_select') is not None
        ):
            raw_dynamic_select = json_data['target_select']
        try:
            dynamic_select = canonical_target_select(raw_dynamic_select)
        except ValueError as exc:
            raise ConfigurationError(
                str(exc),
                code='INVALID_DYNAMIC_SELECT',
                details={'dynamic_select': raw_dynamic_select},
                remediation="Choose 'uncertain' or 'effective_radius' (or legacy 'score'/'frs'/'cover'/'density').",
            ) from exc
        zoom_filter = bool(str(cfg.get('zoom_filter', True)).lower() in ('1', 'true', 'yes'))
        zoom_max_box = cfg.get('zoom_max_box')
        edge_px = int(cfg.get('edge_px', 2))
        grid_placement, boundary_shift_grid = resolve_grid_placement(json_data, cfg)
        grid_edge_drop = to_bool(coalesce(
            json_data, cfg, 'grid_edge_drop', default=False, explicit=request_keys
        ), default=False)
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
        zoom_max_box = float(
            zoom_max_box if zoom_max_box is not None else target_tile / 2.0
        )
        grid_reference = (
            int(tile_size)
            if isinstance(tile_size, (int, float)) and int(tile_size) > 0
            else input_size
        )

        # -------------------------------------------------------------------
        # Stage 1: Static Grid Generation
        # -------------------------------------------------------------------
        cols, rows = utils.parse_grid_size(
            cfg.get('grid_size'), width, height, grid_reference
        )
        tiles = utils.static_grid(
            width, height, cols, rows, tile_size, overlap,
            boundary_shift=boundary_shift_grid,
        )

        # -------------------------------------------------------------------
        # Stage 2: Batched Static Tile Inference
        # -------------------------------------------------------------------
        t0 = time.perf_counter()
        crops = [image[t['window'][1]:t['window'][3], t['window'][0]:t['window'][2]] for t in tiles]
        max_det_value = cfg.get('max_det', json_data.get('max_det'))
        detector_kwargs = {'max_det': int(max_det_value)} if max_det_value is not None else {}
        dets_list, ratios, dwdhs = dataset_instance.predict_batch(
            crops, conf=confidence, iou=threshold, **detector_kwargs
        )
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
        manual_rad_val = parse_optional_float(manual_radius)
        if not frs_enabled:
            frs_radius = 0.0
        elif manual_rad_val is not None:
            frs_radius = manual_rad_val
        elif (frs_dynamic or dynamic_select == 'effective_radius') and refine:
            _, frs_radius = utils.effective_radius(
                [utils._obj_scale(c['bbox'], input_size) for c in direct + refine],
                alpha_c, manual_alpha, manual_radius
            )
        else:
            frs_radius = 0.85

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
        dyn_start = time.perf_counter()
        if windows:
            dyn_crops = [image[w[1]:w[3], w[0]:w[2]] for w in windows]
            dyn_pixels = sum((w[2] - w[0]) * (w[3] - w[1]) for w in windows)
            d_dets, d_rats, d_pads = dataset_instance.predict_batch(
                dyn_crops, conf=confidence, iou=threshold, **detector_kwargs
            )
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
        dynamic_time = time.perf_counter() - dyn_start

        # -------------------------------------------------------------------
        # Stage 6: Single Shared Centrality NMS Fusion
        # -------------------------------------------------------------------
        t0 = time.perf_counter()
        static_pre_drop = direct + refine + unrouted
        grid_edge_dropped = 0
        if grid_edge_drop:
            static_kept = []
            for c in static_pre_drop:
                if utils.touches_inner_edge(c['local_bbox'], c['source_window'], width, height, edge_px):
                    grid_edge_dropped += 1
                else:
                    static_kept.append(c)
        else:
            static_kept = static_pre_drop
        nms_inputs = static_kept + dyn_cands
        nms_result = utils.global_nms(
            nms_inputs, iou_threshold=global_nms_thresh,
            centrality_weight=fusion_weight, class_aware=class_aware,
            return_details=diagnostics,
        )
        if diagnostics:
            kept, suppressed, fusion_details = nms_result
        else:
            kept, suppressed = nms_result
            fusion_details = []
        nms_time = time.perf_counter() - t0
        kept = [c for c in kept if c['score'] >= confidence]
        final_ids = {id(c) for c in kept}
        bounding_boxes = utils.to_output(kept)
        total_latency = time.perf_counter() - pipeline_start
        refinement_uncovered = (
            sum(1 for c in refine if c.get('crop_id') is None)
            if use_dynamic and budget > 0
            else 0
        )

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
            'refinement_uncovered': refinement_uncovered,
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
            'grid_placement': grid_placement,
            'boundary_shift_grid': boundary_shift_grid,
            'grid_edge_drop': grid_edge_drop,
            'grid_edge_dropped': grid_edge_dropped,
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
