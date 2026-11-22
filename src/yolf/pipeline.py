# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

"""
Yolf Standard Pipeline Execution
================================
Implements the standard two-layer balanced compute allocation algorithm (Yolf).
Includes Global Discovery, Coverage-First Grid, and Object-Centric Targeted Refinement.
Supports local paths, URLs, and Base64-encoded image input formats.
"""

import math
import os
import time
import traceback

import numpy as np
import yaml

from yolf import utils
from yolf.common.image_loader import load_image_from_mapping
from yolf.common.logger import Logger
from yolf.common.runtime import maybe_empty_cuda_cache
from yolf.common.spatial import grid_windows, target_window
from yolf.errors import ConfigurationError, InferenceError, YOLFError
from yolf.params import coalesce, normalize_params, to_bool
from yolf.predictor import Dataset, Predictor


def load_image(json_data):
    """Load an image from the pipeline payload fields.

    Delegates to the shared loader so remote URLs receive the same DNS-pinned
    SSRF checks and byte limits as the public API and REST server.
    """
    return load_image_from_mapping(json_data)





def run_pipeline(json_data, dataset="default", dataset_instance=None, server_config=None):
    """
    Execute the standard Yolf balanced pipeline.

    For convenience, a raw payload with ``variant: "a"`` or ``variant: "s"``
    is routed to the corresponding sibling pipeline.  The public API already
    dispatches before calling this function; this keeps direct ``run_yolf``
    callers consistent with ``YOLF.predict``.
    """
    variant = str(json_data.get("variant") or "base").lower().strip()
    if variant == "a":
        from yolf_a.pipeline import run_pipeline as run_pipeline_a

        return run_pipeline_a(json_data, dataset, dataset_instance, server_config)
    if variant in ("s", "yolf_s", "small"):
        from yolf_s.pipeline import run_pipeline as run_pipeline_s

        return run_pipeline_s(json_data, dataset, dataset_instance, server_config)

    # Canonical request keys make the per-dataset override guards see aliases
    # such as ``conf``/``iou`` as their canonical spellings.
    request_keys = set(normalize_params(json_data))
    collect_raw_candidates = to_bool(
        json_data.get('collect_raw_candidates', False), default=False
    )
    try:
        t_decode_start = time.perf_counter()
        image, image_identifier = load_image(json_data)
        height, width, _ = image.shape
        decode_time = round(time.perf_counter() - t_decode_start, 4)

        # --- PIPELINE START ---
        pipeline_start = time.perf_counter()
        # Read-only alias: every consumer only slices ``masked``.  Avoid a full
        # image copy on 100+ MP inputs (P5789 OOM regression).
        masked = image

        # Load hyperparameters with priority: config.yaml -> server_config -> request payload
        from yolf.config import Config
        cfg_mgr = Config()
        merged_cfg = cfg_mgr.merge_params(server_config=server_config, request_payload=json_data)
        for k, v in merged_cfg.items():
            if k not in json_data or json_data[k] is None:
                json_data[k] = v

        gnms_mode = str(json_data.get('gnms_mode', os.getenv('GNMS_MODE', 'centrality'))).lower()

        if dataset_instance is None:
            model_override = json_data.get('model_name')
            if model_override:
                cache_key = f"{dataset}_{model_override}"
                if cache_key not in Predictor.datasets:
                    base_dir = os.path.dirname(os.path.abspath(__file__))
                    yaml_path = os.path.join(base_dir, 'data', f"{dataset}.yaml")
                    if not os.path.exists(yaml_path):
                        data_files = os.listdir(os.path.join(base_dir, 'data'))
                        yaml_path = os.path.join(base_dir, 'data', [f for f in data_files if f.endswith('.yaml')][0])
                    with open(yaml_path) as f:
                        dataset_config = yaml.safe_load(f)
                    ref_device = getattr(list(Predictor.datasets.values())[0], 'device', None) if Predictor.datasets else None
                    Predictor.datasets[cache_key] = Dataset(
                        dataset=cache_key,
                        model_path=model_override,
                        names=dataset_config['names'],
                        include=dataset_config.get('include'),
                        device=ref_device
                    )
                dataset_instance = Predictor.datasets[cache_key]
            else:
                dataset_instance = Predictor.datasets.get(dataset)
        # Resolve confidence
        confidence = float(coalesce(
            json_data, merged_cfg, 'confidence', default=0.25, explicit=request_keys
        ))
        per_dataset_cfg = {}
        if isinstance(json_data.get('models'), dict):
            per_dataset_cfg = normalize_params(
                json_data['models'].get(dataset) or {}
            )
        if 'confidence' not in request_keys and 'confidence' in per_dataset_cfg:
            confidence = float(per_dataset_cfg['confidence'])

        # Resolve detector NMS IoU.  ``iou_threshold`` is the public canonical
        # name; ``threshold`` is the historical pipeline name retained for
        # backwards compatibility and for the config/preset layers.
        threshold = float(coalesce(
            json_data, merged_cfg, 'iou_threshold', 'threshold',
            default=0.45, explicit=request_keys,
        ))
        per_dataset_threshold = per_dataset_cfg.get(
            'threshold', per_dataset_cfg.get('iou_threshold')
        )
        if (
            'threshold' not in request_keys
            and 'iou_threshold' not in request_keys
            and per_dataset_threshold is not None
        ):
            threshold = float(per_dataset_threshold)
        base_pass_iou = float(coalesce(
            json_data, merged_cfg, 'base_pass_iou',
            default=threshold, explicit=request_keys,
        ))
        # Discovery runs below the final confidence so wide, weak detections
        # can still seed refinement tiles.  Only candidates that clear
        # ``confidence`` survive into the fused output.
        base_pass_conf = min(confidence, float(coalesce(
            json_data, merged_cfg, 'base_pass_conf',
            default=0.05, explicit=request_keys,
        )))

        # Resolve global fusion NMS threshold.
        global_nms_threshold = float(coalesce(
            json_data, merged_cfg, 'global_nms_threshold', 'fusion_iou_threshold',
            default=0.4, explicit=request_keys,
        ))

        # Foveated Redundancy Suppression controls.
        frs_enabled = to_bool(coalesce(
            json_data, merged_cfg, 'frs', default=True, explicit=request_keys
        ), default=True)
        frs_dynamic = to_bool(coalesce(
            json_data, merged_cfg, 'frs_dynamic', default=True, explicit=request_keys
        ), default=True)

        # Coverage-grid overlap (fraction of the tile size).
        overlap = float(coalesce(
            json_data, merged_cfg, 'overlap', 'overlap_ratio',
            default=0.0, explicit=request_keys,
        ))
        overlap = min(max(overlap, 0.0), 0.9)

        stage_metrics = {
            'image_decode': decode_time,
            'tile_radius_list': [],
            'tile_alpha_list': [],
            'suppressed_centrality_list': []
        }

        ocl = json_data.get('ocl', 'image')
        max_det_value = json_data.get('max_det', merged_cfg.get('max_det'))
        detector_kwargs = (
            {'max_det': int(max_det_value)}
            if max_det_value is not None
            else {}
        )

        # --- GLOBAL DISCOVERY (BASE PASS) ---
        t0 = time.perf_counter()
        base_detections = []
        detections, ratio, dwdh = dataset_instance.predict(
            masked, conf=base_pass_conf, iou=base_pass_iou, **detector_kwargs
        )

        # Parse discovery results.  Convert each detection tensor once and
        # round the whole box array instead of allocating per box.
        include = dataset_instance.include
        label_fn = dataset_instance.label
        offset = np.asarray(dwdh, dtype=np.float64).reshape(-1)
        if offset.size == 2:
            offset = np.concatenate((offset, offset))
        offset = offset[:4] * 2.0
        for det in detections:
            arr = det.detach().cpu().numpy()
            if arr.size == 0:
                continue
            boxes = np.round((arr[:, :4] - offset) / ratio).astype(np.int32)
            for bbox, bclass, score in zip(boxes, arr[:, 5], arr[:, 4]):
                bclass_label = label_fn(int(bclass))
                if bclass_label == 'p':
                    bclass_label = 'person'

                if bclass_label not in include:
                    continue

                base_detections.append({
                    'label': bclass_label,
                    'class_id': int(bclass),
                    'score': float(score),
                    'orig_bbox': [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])]
                })

        # Sort target queue by centrality if enabled, otherwise by score
        sort_by_centrality = json_data.get('sort_by_centrality', merged_cfg.get('sort_by_centrality', False))
        if sort_by_centrality:
            tile_dim = Predictor.input_size
            for obj in base_detections:
                x1, y1, x2, y2 = obj['orig_bbox']
                bw, bh = x2 - x1, y2 - y1
                if bw > tile_dim or bh > tile_dim:
                    obj['centrality'] = 1.1
                else:
                    Q = utils.calculate_centrality([x1, y1, x2, y2], [0, 0, width, height], float(obj['score']), gnms_mode, json_data)
                    obj['centrality'] = Q * 0.5
            target_queue = sorted(base_detections, key=lambda x: x['centrality'], reverse=True)
        else:
            target_queue = sorted(base_detections, key=lambda x: x['score'], reverse=True)

        # Density-Aware Tiling Pre-calculations
        min_tile_dim = Predictor.input_size
        ALPHA_C = float(json_data.get('alpha_c', merged_cfg.get('alpha_c', 1.0)))
        manual_alpha = json_data.get('alpha', merged_cfg.get('alpha'))
        manual_radius = json_data.get('radius', merged_cfg.get('radius'))

        for obj in target_queue:
            x1, y1, x2, y2 = obj['orig_bbox']
            obj['cx'] = (x1 + x2) / 2.0
            obj['cy'] = (y1 + y2) / 2.0
            obj['obj_scale'] = max(x2 - x1, y2 - y1) / min_tile_dim

        stage_metrics['base_pass'] = round(time.perf_counter() - t0, 4)
        stage_metrics['base_pass_pixels'] = int(Predictor.input_size) ** 2

        # --- TILE PREPARATION PHASE ---
        t1 = time.perf_counter()
        indx = 0
        win_size_x = Predictor.input_size
        win_size_y = Predictor.input_size
        slide_window = []
        batch_im_id_list = []
        batch_img_bytes_list = []

        # Only the legacy debug plotter mutates its image argument.
        image_copy = masked.copy() if utils._debug_enabled() else masked

        # Dynamic Grid Coverage (Layer 1) - Override from config/request if provided
        req_grid = json_data.get('grid_size')
        if req_grid is not None:
            if isinstance(req_grid, (list, tuple)) and len(req_grid) >= 2:
                g0, g1 = int(req_grid[0]), int(req_grid[1])
                if g0 > 16:
                    win_size_x, win_size_y = g0, g1
                    grid_size = (max(1, math.ceil(width / win_size_x)), max(1, math.ceil(height / win_size_y)))
                else:
                    grid_size = (g0, g1)
            elif isinstance(req_grid, (int, float)):
                g = int(req_grid)
                if g > 16:
                    win_size_x, win_size_y = g, g
                    grid_size = (max(1, math.ceil(width / win_size_x)), max(1, math.ceil(height / win_size_y)))
                else:
                    grid_size = (g, g)
            else:
                try:
                    if ',' in str(req_grid):
                        parts = str(req_grid).split(',')
                        g0, g1 = int(parts[0]), int(parts[1])
                        if g0 > 16:
                            win_size_x, win_size_y = g0, g1
                            grid_size = (max(1, math.ceil(width / win_size_x)), max(1, math.ceil(height / win_size_y)))
                        else:
                            grid_size = (g0, g1)
                    else:
                        g = int(req_grid)
                        if g > 16:
                            win_size_x, win_size_y = g, g
                            grid_size = (max(1, math.ceil(width / win_size_x)), max(1, math.ceil(height / win_size_y)))
                        else:
                            grid_size = (g, g)
                except Exception:
                    grid_size = (max(1, math.ceil(width / win_size_x)), max(1, math.ceil(height / win_size_y)))
        else:
            grid_size = (max(1, math.ceil(width / win_size_x)), max(1, math.ceil(height / win_size_y)))

        # ``grid: false`` is an ablation knob: skip the native-resolution
        # coverage grid and let targeted refinement windows be the only tiles.
        # The full-image discovery pass still covers large objects.
        use_grid = to_bool(
            json_data.get('grid', merged_cfg.get('grid', True)), default=True
        )
        stage_metrics['grid'] = use_grid
        if use_grid:
            # The helper expands each cell by ``overlap`` and grows the window
            # to the cell size for explicit grid counts.
            slide_window.extend(
                grid_windows(
                    width, height, grid_size, win_size_x, win_size_y, overlap
                )
            )

        # Dynamic targeted tile placement (Layer 2)
        enable_zoom = to_bool(
            json_data.get('enable_zoom', merged_cfg.get('enable_zoom', True)),
            default=True,
        )
        if json_data.get('max_patch') is not None:
            tile_budget_raw = json_data.get('max_patch')
        elif json_data.get('patches') is not None:
            tile_budget_raw = json_data.get('patches')
        else:
            tile_budget_raw = None
        n1 = len(slide_window)
        min_coverage_tiles = grid_size[0] * grid_size[1] if use_grid else 0

        if not enable_zoom:
            n2_budget = 0
            n_total_slides = n1
            target_queue = []
        elif tile_budget_raw is not None:
            if str(tile_budget_raw).strip().lower() == 'grid':
                n_total_slides = min_coverage_tiles
            else:
                n_total_slides = int(tile_budget_raw)
            if n_total_slides < min_coverage_tiles:
                raise ConfigurationError(
                    f"Requested tile budget ({n_total_slides}) is smaller than "
                    f"the minimum coverage grid ({min_coverage_tiles}) for "
                    f"image {width}x{height}.",
                    code="TILE_BUDGET_TOO_SMALL",
                    details={"tile_budget": n_total_slides, "minimum": min_coverage_tiles},
                    remediation="Increase max_patch or reduce the coverage grid size.",
                )
            n2_budget = n_total_slides - n1
        else:
            n_total_slides = (grid_size[0] + 1) * (grid_size[1] + 1) * 2
            n2_budget = n_total_slides - n1

        stage_metrics['tile_budget'] = n_total_slides
        stage_metrics['min_coverage_tiles'] = min_coverage_tiles
        stage_metrics['grid_overlap'] = round(overlap, 4)
        stage_metrics['base_pass_iou'] = round(base_pass_iou, 4)
        stage_metrics['base_pass_conf'] = round(base_pass_conf, 4)
        stage_metrics['frs'] = frs_enabled
        stage_metrics['frs_dynamic'] = frs_dynamic

        if manual_alpha is not None and str(manual_alpha).lower() != 'auto':
            global_alpha = float(manual_alpha)
        else:
            global_alpha = ALPHA_C * math.log10(10 + len(target_queue))

        if manual_radius is not None and str(manual_radius).lower() != 'auto':
            global_radius = float(manual_radius)
        else:
            if len(target_queue) > 0:
                avg_scale = sum(obj['obj_scale'] for obj in target_queue) / len(target_queue)
                global_radius = max(0.1, 1.0 - global_alpha * avg_scale)
            else:
                global_radius = 0.85

        if ocl == 'image':
            stage_metrics['tile_alpha_list'].append(round(global_alpha, 4))
            stage_metrics['tile_radius_list'].append(round(global_radius, 4))

        # Targeted (layer-2) zoom tile size (defaults to config.yaml)
        target_tile = json_data.get('target_tile_size')
        try:
            target_tile = int(target_tile) if target_tile not in (None, '', 'auto') else int(merged_cfg.get('target_tile_size', 320))
        except (TypeError, ValueError):
            target_tile = int(merged_cfg.get('target_tile_size', 320))
        target_tile = max(64, min(target_tile, max(width, height)))
        stage_metrics['grid_tiles'] = n1
        stage_metrics['target_tile_size'] = target_tile

        # Target selection: 'uncertain' (default) or 'score'
        target_select = str(json_data.get('target_select', merged_cfg.get('target_select', 'uncertain'))).lower()
        stage_metrics['target_select'] = target_select
        max_t = json_data.get('max_targets', merged_cfg.get('max_targets'))
        if max_t not in (None, ''):
            n2_budget = min(n2_budget, max(0, int(max_t)))

        if target_select == 'uncertain':
            u_score = float(json_data.get('uncertain_max_score', merged_cfg.get('uncertain_max_score', 0.5)))
            u_size = float(json_data.get('uncertain_max_size', merged_cfg.get('uncertain_max_size', 64)))
            cands = [((o['orig_bbox'][0] + o['orig_bbox'][2]) / 2.0, (o['orig_bbox'][1] + o['orig_bbox'][3]) / 2.0)
                     for o in base_detections
                     if o['score'] < u_score and max(o['orig_bbox'][2] - o['orig_bbox'][0],
                                                     o['orig_bbox'][3] - o['orig_bbox'][1]) <= u_size]
            stage_metrics['uncertain_candidates'] = len(cands)
            t_min = int(json_data.get('target_min_count', merged_cfg.get('target_min_count', 2)))
            wins = utils.select_uncertain_windows(cands, width, height, target_tile, max(0, n2_budget), t_min)
            skip_large = float(json_data.get('zoom_skip_large', merged_cfg.get('zoom_skip_large', 0)) or 0)
            stage_metrics['zoom_skip_large'] = skip_large
            if skip_large > 0:
                skip_score = float(json_data.get('zoom_skip_score', merged_cfg.get('zoom_skip_score', 0.25)))
                large = [o['orig_bbox'] for o in base_detections
                         if o['score'] >= skip_score and max(o['orig_bbox'][2] - o['orig_bbox'][0],
                                                             o['orig_bbox'][3] - o['orig_bbox'][1]) >= skip_large]
                wins, stage_metrics['windows_skipped_large'] = utils.windows_clear_of_large(wins, large)
            for win in wins:
                slide_window.append(win)
            target_queue = []  # score/FRS loop bypassed in uncertain mode

        while n2_budget > 0 and len(target_queue) > 0:
            target = target_queue.pop(0)
            tx1, ty1, tx2, ty2 = target['orig_bbox']
            cx = (tx1 + tx2) / 2
            cy = (ty1 + ty2) / 2

            slide_window.append(
                target_window(cx, cy, target_tile, width, height)
            )
            n2_budget -= 1

            if ocl == 'tile':
                tile_alpha, tile_radius = utils.effective_radius(
                    [obj['obj_scale'] for obj in target_queue], ALPHA_C, manual_alpha, manual_radius
                )
                stage_metrics['tile_alpha_list'].append(round(tile_alpha, 4))
                stage_metrics['tile_radius_list'].append(round(tile_radius, 4))
                half_central = tile_radius / 2.0
            else:
                half_central = global_radius / 2.0

            # Foveated Redundancy Suppression (FRS).  ``frs_dynamic`` derives
            # the foveal coefficient from the object's scale relative to the
            # zoom tile; otherwise the tile-level effective radius is used.
            if frs_enabled:
                if frs_dynamic:
                    obj_w = max(1.0, float(tx2 - tx1))
                    obj_h = max(1.0, float(ty2 - ty1))
                    ratio = max(obj_w, obj_h) / max(1.0, float(target_tile))
                    half_central = max(0.0, min(1.0, 1.0 - ALPHA_C * ratio)) / 2.0
                effective_x1, effective_y1, effective_x2, effective_y2 = utils.foveal_suppression_zone(
                    tx1, ty1, tx2, ty2, half_central
                )

                new_queue = []
                for obj in target_queue:
                    ocx = (obj['orig_bbox'][0] + obj['orig_bbox'][2]) / 2
                    ocy = (obj['orig_bbox'][1] + obj['orig_bbox'][3]) / 2
                    if not utils.centroid_in_foveal_zone(ocx, ocy, (effective_x1, effective_y1, effective_x2, effective_y2)):
                        new_queue.append(obj)
                target_queue = new_queue

        # Crop sliding windows
        for (x1, y1, x2, y2) in slide_window:
            img_crop = masked[y1:y2, x1:x2]
            batch_im_id_list.append(indx)
            batch_img_bytes_list.append(img_crop)
            indx += 1

        stage_metrics['tile_prep'] = round(time.perf_counter() - t1, 4)

        # --- BATCH INFERENCE ---
        inf_start = time.perf_counter()
        detections_list, ratios_list, dwdhs_list = dataset_instance.predict_batch(
            batch_img_bytes_list, conf=confidence, iou=threshold, **detector_kwargs
        )
        stage_metrics['patch_inference'] = round(time.perf_counter() - inf_start, 4)

        # Scale-aware filter for targeted (zoom) windows
        zoom_filter = str(json_data.get('zoom_filter', merged_cfg.get('zoom_filter', True))).lower() in ('1', 'true', 'yes')
        zoom_max_value = json_data.get(
            'zoom_max_box', merged_cfg.get('zoom_max_box', 160.0)
        )
        zoom_max_box = float(
            zoom_max_value if zoom_max_value is not None else target_tile / 2.0
        )
        edge_px = int(json_data.get('edge_px', merged_cfg.get('edge_px', 2)))
        stage_metrics['zoom_filter'] = zoom_filter
        zoom_dropped = 0
        # EXP-015: grid tiles get the edge-touch test too (the zoom filter's
        # "grid tiles see objects whole" assumption fails at grid borders).
        grid_edge_drop = str(json_data.get('grid_edge_drop', merged_cfg.get('grid_edge_drop', False))).lower() in ('1', 'true', 'yes')
        grid_edge_dropped = 0
        trace_frag = str(json_data.get('trace_fragments', merged_cfg.get('trace_fragments', False))).lower() in ('1', 'true', 'yes')
        raw_src = []  # trace_fragments: (label, image xywh, origin, touches inner edge)
        raw_candidates = []

        tile_predictions = []
        for batch_im_id, batch_win_pos, detections, ratio, dwdh in zip(
            batch_im_id_list, slide_window, detections_list, ratios_list, dwdhs_list
        ):
            frame_def = {
                'frame_id': batch_im_id,
                'frame_pos': batch_win_pos,
            }
            bbox_list = []
            if detections.shape[0] == 0:
                frame_def['bounding_boxes'] = bbox_list
                tile_predictions.append(frame_def)
                continue
            det = detections.detach().cpu().numpy()
            if det.shape[0] > 0:
                tile_offset = np.asarray(dwdh, dtype=np.float64).reshape(-1)
                if tile_offset.size == 2:
                    tile_offset = np.concatenate((tile_offset, tile_offset))
                tile_offset = tile_offset[:4] * 2.0
                boxes = np.round(
                    (det[:, :4] - tile_offset) / ratio
                ).astype(np.int32)
                centrality_values = utils.calculate_centrality_many(
                    boxes, batch_win_pos, det[:, 4], gnms_mode, json_data
                )
                for bbox, bclass, score, centrality in zip(
                    boxes, det[:, 5], det[:, 4], centrality_values
                ):
                    xywh = int(bbox[0]), int(bbox[1]), int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])

                    bclass_label = label_fn(int(bclass))
                    if bclass_label == 'p':
                        bclass_label = 'person'

                    if bclass_label not in include:
                        continue

                    is_grid = batch_im_id < n1
                    if collect_raw_candidates:
                        raw_candidates.append({
                            'image_id': str(image_identifier),
                            'x1': int(bbox[0] + batch_win_pos[0]),
                            'y1': int(bbox[1] + batch_win_pos[1]),
                            'x2': int(bbox[2] + batch_win_pos[0]),
                            'y2': int(bbox[3] + batch_win_pos[1]),
                            'score': float(score),
                            'class_id': int(bclass),
                            'label': bclass_label,
                            'source_type': 'grid' if is_grid else 'targeted',
                            'wx1': int(batch_win_pos[0]),
                            'wy1': int(batch_win_pos[1]),
                            'wx2': int(batch_win_pos[2]),
                            'wy2': int(batch_win_pos[3]),
                            'img_w': int(width),
                            'img_h': int(height),
                        })

                    # Apply scale-aware filter on targeted zoom crops (batch_im_id >= n1)
                    if zoom_filter and batch_im_id >= n1 and not utils.keep_zoom_detection(
                            bbox, batch_win_pos, width, height, zoom_max_box, edge_px):
                        zoom_dropped += 1
                        continue
                    if grid_edge_drop or trace_frag:
                        edge = utils.touches_inner_edge(bbox, batch_win_pos, width, height, edge_px)
                        if grid_edge_drop and is_grid and edge:
                            grid_edge_dropped += 1
                            continue
                        if trace_frag:
                            raw_src.append((bclass_label, (xywh[0] + batch_win_pos[0], xywh[1] + batch_win_pos[1], xywh[2], xywh[3]),
                                            'grid' if is_grid else 'zoom', bool(edge)))

                    # Calculate Centrality (Geometric Trust)
                    # ``centrality`` was computed for the whole tile above.
                    boundbox = {
                        'label': bclass_label,
                        'score': str(score),
                        'bbox': xywh,
                        'centrality': centrality
                    }
                    bbox_list.append(boundbox)

            frame_def['bounding_boxes'] = bbox_list
            tile_predictions.append(frame_def)

        # Inject ALL Base Pass objects with scale-aware trust
        base_pass_keepers = []
        tile_dim = Predictor.input_size
        base_trust_px = float(json_data.get('base_trust_px', merged_cfg.get('base_trust_px', 160.0)))
        base_scale = float(json_data.get('base_centrality_scale', merged_cfg.get('base_centrality_scale', 0.5)))
        stage_metrics['base_trust_px'] = base_trust_px
        stage_metrics['base_centrality_scale'] = base_scale
        base_eligible = [
            obj for obj in base_detections
            if float(obj['score']) >= confidence
        ]
        if base_eligible:
            base_boxes = np.asarray(
                [obj['orig_bbox'] for obj in base_eligible], dtype=np.float64
            ).reshape(-1, 4)
            base_scores = np.asarray(
                [float(obj['score']) for obj in base_eligible], dtype=np.float64
            )
            base_centralities = utils.calculate_centrality_many(
                base_boxes, [0, 0, width, height], base_scores, gnms_mode, json_data
            )
        else:
            base_centralities = np.zeros((0,), dtype=np.float64)
        for obj, base_q in zip(base_eligible, base_centralities):
            x1, y1, x2, y2 = obj['orig_bbox']
            bw, bh = x2 - x1, y2 - y1
            if bw > base_trust_px or bh > base_trust_px:
                centrality = 1.1  # Supreme trust for large objects
            else:
                centrality = float(base_q) * base_scale
            base_pass_keepers.append({
                'label': obj['label'],
                'score': str(obj['score']),
                'bbox': [x1, y1, bw, bh],
                'centrality': centrality
            })

        if base_pass_keepers:
            tile_predictions.append({
                'frame_id': 'base_pass_all',
                'frame_pos': [0, 0, width, height],
                'bounding_boxes': base_pass_keepers
            })

        if collect_raw_candidates:
            for obj in base_detections:
                if float(obj['score']) < confidence:
                    continue
                x1, y1, x2, y2 = obj['orig_bbox']
                raw_candidates.append({
                    'image_id': str(image_identifier),
                    'x1': int(x1),
                    'y1': int(y1),
                    'x2': int(x2),
                    'y2': int(y2),
                    'score': float(obj['score']),
                    'class_id': int(obj.get('class_id', -1)),
                    'label': obj['label'],
                    'source_type': 'discovery',
                    'wx1': 0,
                    'wy1': 0,
                    'wx2': int(width),
                    'wy2': int(height),
                    'img_w': int(width),
                    'img_h': int(height),
                })

        stage_metrics['layer1_grid'] = 0.0
        stage_metrics['layer2_grid'] = 0.0
        stage_metrics['grid_tiles'] = n1
        stage_metrics['tiles_count'] = len(slide_window)
        stage_metrics['targeted_tiles'] = len(slide_window) - n1
        stage_metrics['crop_pixels'] = int(sum(
            max(0, x2 - x1) * max(0, y2 - y1)
            for (x1, y1, x2, y2) in slide_window
        ))
        stage_metrics['zoom_dropped'] = zoom_dropped
        stage_metrics['base_pass_inference'] = 1

        del batch_img_bytes_list, detections_list, ratios_list, dwdhs_list

        # Merge patch predictions using Centrality NMS (or legacy GNMS)
        start1 = time.perf_counter()
        fusion_mode = str(json_data.get('fusion', merged_cfg.get('fusion', 'centrality_nms'))).lower()
        fusion_w = float(json_data.get('fusion_centrality_weight', merged_cfg.get('fusion_centrality_weight', 0.5)))
        stage_metrics['fusion'] = fusion_mode
        bounding_boxes = []
        all_suppressed_centralities = []
        rows_by_label = (
            utils.frames_to_rows_by_label(tile_predictions)
            if fusion_mode == 'centrality_nms'
            else {}
        )
        for label in dataset_instance.include:
            if fusion_mode == 'legacy_gnms':
                merged, suppressed_c = utils.merge_patch_predictions(
                    tile_predictions, label, image_copy, global_nms_threshold, sort_by_centrality=sort_by_centrality
                )
            elif fusion_mode == 'centrality_nms':
                merged, suppressed_c = utils.fuse_centrality_nms_from_rows(
                    rows_by_label.get(label, np.zeros((0, 6), dtype=float)),
                    label, global_nms_threshold, fusion_w
                )
            else:
                raise ConfigurationError(
                    f"Unknown fusion mode {fusion_mode!r}.",
                    code="INVALID_FUSION_MODE",
                    details={"fusion": fusion_mode},
                    remediation="Choose 'centrality_nms' or 'legacy_gnms'.",
                )
            bounding_boxes.extend(merged)
            all_suppressed_centralities.extend(suppressed_c)

        # EXP-015: drop fused boxes lying mostly inside a trusted base box.
        fragment_contain = float(json_data.get('fragment_contain', merged_cfg.get('fragment_contain', 0.0)) or 0)
        if grid_edge_drop:
            stage_metrics['grid_edge_dropped'] = grid_edge_dropped
        if fragment_contain > 0:
            bounding_boxes, n_frag = utils.drop_fragments(bounding_boxes, base_pass_keepers, fragment_contain, base_trust_px)
            stage_metrics['fragments_removed'] = n_frag
        if trace_frag:
            stage_metrics['fragment_origins'] = utils.fragment_origins(
                bounding_boxes, base_pass_keepers, raw_src, base_trust_px)

        bounding_boxes = [box for box in bounding_boxes if float(box['score']) >= confidence]
        stage_metrics['suppressed_centrality_list'] = [round(c, 4) for c in all_suppressed_centralities]
        stage_metrics['patch_merging'] = round(time.perf_counter() - start1, 4)

        img_basename = os.path.basename(str(image_identifier or 'memory_image.jpg'))
        Logger.info(f'YOLF Merging predictions of file [{img_basename}] in {time.perf_counter() - start1:.2f} sec'
        )
        Logger.info(f'YOLF successfully predicted file [{img_basename}] in {time.perf_counter() - pipeline_start:.2f} sec'
        )

        json_data_out = {
            'predicted': image_identifier,
            'predict_time': round(time.perf_counter() - pipeline_start, 4),
            'min_confidence': confidence,
            'applied_threshold': threshold,
            'prediction_type': 'yolf_balanced',
            'stage_metrics': stage_metrics,
            'bounding_boxes': bounding_boxes,
            'status': 'success'
        }
        if collect_raw_candidates:
            json_data_out['raw_candidates'] = raw_candidates

        # Cleanup
        del masked, image, image_copy, tile_predictions, batch_im_id_list, slide_window
        maybe_empty_cuda_cache()

        return json_data_out

    except YOLFError:
        # Configuration/validation errors already carry an actionable code,
        # remediation, and HTTP status; let callers handle them directly.
        raise
    except KeyError as ke:
        traceback.print_exc()
        Logger.critical(f'KeyError in pipeline execution: {ke}.')
        raise ConfigurationError(
            f'Configuration or request mismatch: missing key {ke}.',
            code='MISSING_CONFIG_KEY',
            details={'missing_key': str(ke)},
            remediation='Check the request payload and config.yaml for required fields.',
        ) from ke
    except Exception as ex:
        traceback.print_exc()
        Logger.critical(f'exception in pipeline execution : {ex}')
        raise InferenceError(
            f'YOLF inference failed: {ex}',
            code='PIPELINE_INFERENCE_FAILED',
            details={'error': str(ex)},
            remediation='Inspect the traceback, verify the model/device, and retry with --debug.',
        ) from ex
