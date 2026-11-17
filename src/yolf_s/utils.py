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
YOLF-S Geometric Utilities
==========================
Mathematical functions for Static Grid generation, Effective Radius routing,
Dynamic Zoom window placement, Scale-Aware Zoom filtering, and Centrality NMS.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from yolf.common.centrality import canonical_centrality_mode

SCORING_LABELS = {
    'gaussian': 'Gaussian',
    'projection': 'Projection',
    'centrality': 'Centrality',
}


def scoring_method(gnms_mode: str, centrality_weight: float) -> str:
    """Returns human-readable scoring label; 'confidence' when weight is 0."""
    if float(centrality_weight) == 0.0:
        return 'confidence'
    mode = canonical_centrality_mode(gnms_mode)
    return SCORING_LABELS.get(mode, mode)


def map_patch_pred_frame_pred(bbox: List[float], px: float, py: float) -> Tuple[float, float, float, float]:
    """Map patch-relative coordinates [x1, y1, x2, y2] to global frame coordinates."""
    return bbox[0] + px, bbox[1] + py, bbox[2] + px, bbox[3] + py


# ---------------------------------------------------------------------------
# Effective Radius & FRS Geometry
# ---------------------------------------------------------------------------
def centroid_in_foveal_zone(cx: float, cy: float, zone: Tuple[float, float, float, float]) -> bool:
    """True if centroid (cx, cy) lies strictly inside the foveal zone."""
    ex1, ey1, ex2, ey2 = zone
    return ex1 <= cx <= ex2 and ey1 <= cy <= ey2


def effective_radius(
    obj_scales: List[float],
    alpha_c: float = 1.0,
    manual_alpha: Any = None,
    manual_radius: Any = None
) -> Tuple[float, float]:
    """Density-aware effective radius (alpha, radius) of a tile or population.

        alpha  = alpha_c * log10(10 + N)                  (unless manual_alpha)
        radius = max(0.1, 1 - alpha * mean(obj_scales))   (unless manual_radius)
        radius = 0.85 when N == 0

    obj_scales: list of max(w, h) / detector_input_size.
    Returns (alpha, radius).
    """
    n = len(obj_scales)
    if manual_alpha is not None and str(manual_alpha).lower() not in ('auto', 'none', ''):
        alpha = float(manual_alpha)
    else:
        alpha = alpha_c * math.log10(10 + n)

    if manual_radius is not None and str(manual_radius).lower() not in ('auto', 'none', ''):
        radius = float(manual_radius)
    elif n > 0:
        radius = max(0.1, 1.0 - alpha * (sum(obj_scales) / n))
    else:
        radius = 0.85
    return alpha, radius


def foveal_suppression_zone(
    x1: float, y1: float, x2: float, y2: float, half_central: float
) -> Tuple[float, float, float, float]:
    """Axis-aligned foveal zone around a tile center:
    [c_x ± half_central * W_T] x [c_y ± half_central * H_T]
    where half_central = radius / 2.0.
    """
    w = x2 - x1
    h = y2 - y1
    return (
        x1 + w * (0.5 - half_central),
        y1 + h * (0.5 - half_central),
        x1 + w * (0.5 + half_central),
        y1 + h * (0.5 + half_central)
    )


# ---------------------------------------------------------------------------
# Stage 1: Static Grid Generation
# ---------------------------------------------------------------------------
def parse_grid_size(req_grid: Any, width: int, height: int, input_size: int) -> Tuple[int, int]:
    """Parse grid size into (cols, rows), defaulting to ceil(dim / input_size).
    If req_grid is given in pixels (>= 32), computes cell counts across image dimensions.
    """
    auto = (max(1, math.ceil(width / float(input_size))), max(1, math.ceil(height / float(input_size))))
    if req_grid is None:
        return auto
    if isinstance(req_grid, (list, tuple)) and len(req_grid) >= 2:
        c, r = int(req_grid[0]), int(req_grid[1])
        cols = max(1, math.ceil(width / float(c))) if c >= 32 else max(1, c)
        rows = max(1, math.ceil(height / float(r))) if r >= 32 else max(1, r)
        return cols, rows
    if isinstance(req_grid, (int, float)):
        if req_grid >= 32:
            return max(1, math.ceil(width / float(req_grid))), max(1, math.ceil(height / float(req_grid)))
        return max(1, int(req_grid)), max(1, int(req_grid))
    try:
        parts = str(req_grid).split(',')
        if len(parts) > 1:
            c, r = int(parts[0]), int(parts[1])
            if c >= 32 or r >= 32:
                return max(1, math.ceil(width / float(c))), max(1, math.ceil(height / float(r)))
            return max(1, c), max(1, r)
        val = int(parts[0])
        if val >= 32:
            return max(1, math.ceil(width / float(val))), max(1, math.ceil(height / float(val)))
        return max(1, val), max(1, val)
    except (TypeError, ValueError):
        return auto


def static_grid(
    width: int,
    height: int,
    cols: int,
    rows: int,
    tile_size: Any = 640,
    overlap: float = 0.0
) -> List[Dict[str, Any]]:
    """Static n x m grid covering the entire image:
    Returns list of dicts: [{'id', 'row', 'col', 'window', 'center'}].
    Guarantees full image coverage with optional overlap.
    """
    cols = min(max(1, int(cols)), max(1, int(width)))
    rows = min(max(1, int(rows)), max(1, int(height)))
    pw, ph = max(1, width // cols), max(1, height // rows)
    tiles = []
    for j in range(rows):
        for i in range(cols):
            cell_w = (width - i * pw) if i == cols - 1 else pw
            cell_h = (height - j * ph) if j == rows - 1 else ph
            cx = i * pw + cell_w / 2.0 if i == cols - 1 else (i + 0.5) * pw
            cy = j * ph + cell_h / 2.0 if j == rows - 1 else (j + 0.5) * ph
            base_w = cell_w if str(tile_size) == 'cell' else int(tile_size)
            base_h = cell_h if str(tile_size) == 'cell' else int(tile_size)
            win_w = max(base_w, math.ceil(cell_w * (1.0 + overlap)))
            win_h = max(base_h, math.ceil(cell_h * (1.0 + overlap)))
            x1 = max(0, int(cx - win_w / 2.0))
            y1 = max(0, int(cy - win_h / 2.0))
            x2 = min(width, int(math.ceil(cx + win_w / 2.0)))
            y2 = min(height, int(math.ceil(cy + win_h / 2.0)))
            tiles.append({
                'id': f's{j}_{i}',
                'row': j,
                'col': i,
                'window': (x1, y1, x2, y2),
                'center': ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            })
    return tiles


# ---------------------------------------------------------------------------
# Stage 3: Tile-Level Routing
# ---------------------------------------------------------------------------
def _centroid(b: List[float]) -> Tuple[float, float]:
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def _obj_scale(b: List[float], input_size: int) -> float:
    return max(b[2] - b[0], b[3] - b[1]) / float(input_size)


def tile_radii(
    tiles: List[Dict[str, Any]],
    population: List[Dict[str, Any]],
    input_size: int,
    ocl: str = 'tile',
    alpha_c: float = 1.0,
    manual_alpha: Any = None,
    manual_radius: Any = None
) -> Dict[str, Tuple[float, float]]:
    """Compute (alpha, radius) for each tile or globally across image."""
    if ocl == 'image':
        ar = effective_radius([_obj_scale(c['bbox'], input_size) for c in population],
                              alpha_c, manual_alpha, manual_radius)
        return {t['id']: ar for t in tiles}
    out = {}
    by_source = {}
    for candidate in population:
        by_source.setdefault(candidate['source_id'], []).append(
            _obj_scale(candidate['bbox'], input_size)
        )
    for t in tiles:
        out[t['id']] = effective_radius(
            by_source.get(t['id'], []), alpha_c, manual_alpha, manual_radius
        )
    return out


def route(
    cands: List[Dict[str, Any]],
    tiles: List[Dict[str, Any]],
    radii: Dict[str, Tuple[float, float]],
    route_conf: float = 0.05
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split static candidates into:
    - direct: centroid is within the foveal zone of all relevant tiles (proceeds directly to NMS)
    - refine: centroid is outside the foveal zone of relevant tiles (nominated for dynamic zoom)
    - unrouted: score < route_conf (too weak to spend a zoom crop; still enters global NMS)
    """
    zones = {t['id']: foveal_suppression_zone(*t['window'], radii[t['id']][1] / 2.0)
             for t in tiles}
    direct, refine, unrouted = [], [], []
    for c in cands:
        if c['score'] < route_conf:
            c['route'] = 'unrouted'
            unrouted.append(c)
            continue
        cx, cy = _centroid(c['bbox'])
        relevant = [t['id'] for t in tiles
                    if t['window'][0] <= cx <= t['window'][2] and t['window'][1] <= cy <= t['window'][3]]
        if c['source_id'] not in relevant:
            relevant.append(c['source_id'])
        c['relevant_tiles'] = relevant
        inside = [tid for tid in relevant if centroid_in_foveal_zone(cx, cy, zones[tid])]
        c['route'] = 'direct' if inside else 'refine'
        (direct if inside else refine).append(c)
    return direct, refine, unrouted


# ---------------------------------------------------------------------------
# Stage 4: Dynamic Object-Focused Zoom Window Placement
# ---------------------------------------------------------------------------
def select_uncertain_windows(
    candidates: List[Tuple[float, float]],
    width: int,
    height: int,
    tile: int,
    budget: int,
    min_count: int = 1
) -> List[Tuple[int, int, int, int]]:
    """Greedy max-coverage placement of zoom windows over candidate centroids."""
    if budget <= 0 or not candidates:
        return []
    pts = np.asarray(candidates, dtype=float).reshape(-1, 2)
    remaining = np.ones(len(pts), dtype=bool)
    half = tile / 2.0
    windows = []

    def clip_window(cx: float, cy: float) -> Tuple[int, int, int, int]:
        x1 = int(round(min(max(cx - half, 0), max(width - tile, 0))))
        y1 = int(round(min(max(cy - half, 0), max(height - tile, 0))))
        return x1, y1, min(width, x1 + int(tile)), min(height, y1 + int(tile))

    def covered(win: Tuple[int, int, int, int]) -> np.ndarray:
        x1, y1, x2, y2 = win
        return remaining & (pts[:, 0] >= x1) & (pts[:, 0] < x2) & (pts[:, 1] >= y1) & (pts[:, 1] < y2)

    while len(windows) < budget and remaining.any():
        best, best_mask = None, None
        best_count = -1
        for i in np.flatnonzero(remaining):
            mask = covered(clip_window(pts[i, 0], pts[i, 1]))
            count = int(mask.sum())
            if count > best_count:
                best, best_mask, best_count = i, mask, count
        if best_mask is None or best_mask.sum() < max(1, int(min_count)):
            break
        win = clip_window(*pts[best_mask].mean(axis=0))
        mask = covered(win)
        if mask.sum() < best_mask.sum():
            win, mask = clip_window(pts[best, 0], pts[best, 1]), best_mask
        windows.append(win)
        remaining &= ~mask
    return windows


def dynamic_windows(
    refine: List[Dict[str, Any]],
    width: int,
    height: int,
    crop: int,
    budget: int,
    method: str = 'uncertain',
    frs_radius: float = 0.85
) -> List[Tuple[int, int, int, int]]:
    """Generate dynamic zoom crops covering refinement candidates up to budget."""
    windows = []
    if budget > 0 and refine:
        method_norm = str(method).strip().lower()
        if method_norm in ('uncertain', 'cover'):
            windows = select_uncertain_windows(
                [_centroid(c['bbox']) for c in refine], width, height, crop, budget, 1
            )
        elif method_norm in ('score', 'frs'):
            half = crop / 2.0
            queue = sorted(refine, key=lambda c: c['score'], reverse=True)
            while queue and len(windows) < budget:
                cx, cy = _centroid(queue.pop(0)['bbox'])
                x1 = int(round(min(max(cx - half, 0), max(width - crop, 0))))
                y1 = int(round(min(max(cy - half, 0), max(height - crop, 0))))
                win = (x1, y1, min(width, x1 + int(crop)), min(height, y1 + int(crop)))
                windows.append(win)
                zone = foveal_suppression_zone(*win, frs_radius / 2.0)
                queue = [c for c in queue if not centroid_in_foveal_zone(*_centroid(c['bbox']), zone)]
        else:
            windows = select_uncertain_windows(
                [_centroid(c['bbox']) for c in refine], width, height, crop, budget, 1
            )

    # Assign crop_id to refinement candidates for traceability
    for c in refine:
        cx, cy = _centroid(c['bbox'])
        c['crop_id'] = next((f'd{k}' for k, w in enumerate(windows)
                             if w[0] <= cx < w[2] and w[1] <= cy < w[3]), None)
    return windows


def keep_zoom_detection(
    bbox_xyxy: List[float],
    win: Tuple[int, int, int, int],
    width: int,
    height: int,
    max_box: float,
    edge_px: int = 2
) -> bool:
    """Scale-aware zoom filter:
    Keeps box only if:
    (a) longer dimension is <= max_box in image coordinates
    (b) does not touch a zoom window boundary that is inside the original image
    """
    x1, y1, x2, y2 = bbox_xyxy
    if max(x2 - x1, y2 - y1) > max_box:
        return False
    wx1, wy1, wx2, wy2 = win
    ww, wh = wx2 - wx1, wy2 - wy1
    if (x1 <= edge_px and wx1 > 0) or (y1 <= edge_px and wy1 > 0):
        return False
    if (x2 >= ww - edge_px and wx2 < width) or (y2 >= wh - edge_px and wy2 < height):
        return False
    return True


def windows_clear_of_large(
    windows: List[Tuple[int, int, int, int]],
    large_boxes: List[List[float]]
) -> Tuple[List[Tuple[int, int, int, int]], int]:
    """Drops zoom windows that intersect a large object."""
    if not large_boxes:
        return list(windows), 0
    kept = []
    for w in windows:
        wx1, wy1, wx2, wy2 = w
        if any(bx1 < wx2 and bx2 > wx1 and by1 < wy2 and by2 > wy1
               for bx1, by1, bx2, by2 in large_boxes):
            continue
        kept.append(w)
    return kept, len(windows) - len(kept)


# ---------------------------------------------------------------------------
# Centrality & Geometry Calculations
# ---------------------------------------------------------------------------
def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _gaussian_box_mass(
    x1: float, x2: float, y1: float, y2: float,
    cx: float, cy: float, sigma_x: float, sigma_y: float
) -> float:
    mass_x = max(0.0, _normal_cdf((x2 - cx) / sigma_x) - _normal_cdf((x1 - cx) / sigma_x))
    mass_y = max(0.0, _normal_cdf((y2 - cy) / sigma_y) - _normal_cdf((y1 - cy) / sigma_y))
    return mass_x * mass_y


def calculate_centrality(
    bbox: List[float],
    frame_pos: Tuple[int, int, int, int],
    score: float,
    gnms_mode: str = 'centrality',
    cfg_data: Optional[Dict[str, Any]] = None
) -> float:
    """Computes geometric centrality of a detection relative to its frame/window."""
    gnms_mode = canonical_centrality_mode(gnms_mode)
    cfg = cfg_data or {}
    px1, py1, px2, py2 = frame_pos
    tile_w = float(px2 - px1)
    tile_h = float(py2 - py1)

    # Object center in local frame coordinates
    obj_cx = (bbox[0] + bbox[2]) / 2.0
    obj_cy = (bbox[1] + bbox[3]) / 2.0
    t_cx = tile_w / 2.0
    t_cy = tile_h / 2.0
    dist = math.sqrt((obj_cx - t_cx) ** 2 + (obj_cy - t_cy) ** 2)

    if gnms_mode == 'gaussian':
        sigma_scale = float(cfg.get('sigma_scale', 0.25))
        sigma_x = sigma_scale * tile_w
        sigma_y = sigma_scale * tile_h
        return float(_gaussian_box_mass(
            bbox[0], bbox[2], bbox[1], bbox[3], t_cx, t_cy, sigma_x, sigma_y
        ))

    if dist < 1e-6:
        R_dir = min(tile_w / 2.0, tile_h / 2.0)
        C = 1.0
        E = 0.0
        S = 0.05
    else:
        dx = obj_cx - t_cx
        dy = obj_cy - t_cy
        cos_theta = dx / dist
        sin_theta = dy / dist

        r_dir_x = (tile_w / 2.0) / abs(cos_theta) if cos_theta != 0 else float("inf")
        r_dir_y = (tile_h / 2.0) / abs(sin_theta) if sin_theta != 0 else float("inf")
        R_dir = min(r_dir_x, r_dir_y)
        C = max(0.0, 1.0 - (dist / R_dir))

        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        E = (w / 2.0) * abs(cos_theta) + (h / 2.0) * abs(sin_theta)

        if gnms_mode == "projection":
            beta = float(cfg.get('beta', 0.5))
            s_min = float(cfg.get('s_min', 0.05))
            S = max(s_min, ((w * h) / (tile_w * tile_h)) ** beta)
        else:
            S = 1.0

    if gnms_mode == 'centrality':
        return float(C)
    if gnms_mode == 'projection':
        lambda_pe = float(cfg.get('lambda_pe', 1.0))
        if lambda_pe < 0:
            return float(score)
        return float(C * (1.0 - lambda_pe * S * (E / R_dir)))
    return float(C)


# ---------------------------------------------------------------------------
# Centrality NMS Fusion
# ---------------------------------------------------------------------------
def _iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Continuous IoU of one xyxy box against an (M, 4) array."""
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area + areas - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def centrality_nms(
    rows: np.ndarray,
    iou_threshold: float = 0.4,
    centrality_weight: float = 0.5,
    return_details: bool = False,
):
    """Greedy NMS ranked by centrality-weighted confidence:
    rank = score * ((1 - w) + w * clip(centrality, 0, 1.5)).

    Returns ``(kept_rows, suppressed_centralities)``.  With
    ``return_details=True`` it also returns a per-row suppression trace used by
    the media diagnostics and audit tooling.
    """
    if len(rows) == 0:
        return (rows, [], []) if return_details else (rows, [])
    w = float(centrality_weight)
    # Keep the >1 base-pass trust sentinel; only floor negative kernels.
    rank = rows[:, 4] * ((1.0 - w) + w * np.clip(rows[:, 5], 0.0, 1.5))
    order = np.argsort(-rank, kind='mergesort')
    keep = []
    suppressed = []
    boxes = rows[:, :4]
    row_ids = (
        rows[:, 6].astype(int)
        if rows.shape[1] > 6
        else np.arange(len(rows), dtype=int)
    )
    details = (
        [
            {
                'index': int(row_ids[index]),
                'rank': round(float(rank[index]), 6),
                'kept': False,
                'suppressed_by': None,
                'iou_with_winner': None,
            }
            for index in range(len(rows))
        ]
        if return_details
        else None
    )
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if details is not None:
            details[i]['kept'] = True
        if order.size == 1:
            break
        ious = _iou_one_to_many(boxes[i], boxes[order[1:]])
        losers = order[1:][ious > iou_threshold]
        suppressed.extend([round(float(c), 4) for c in rows[losers, 5]])
        if details is not None:
            winner_id = int(row_ids[i])
            for position, candidate in enumerate(order[1:]):
                if ious[position] > iou_threshold:
                    details[candidate]['suppressed_by'] = winner_id
                    details[candidate]['iou_with_winner'] = round(
                        float(ious[position]), 6
                    )
        order = order[1:][ious <= iou_threshold]
    if return_details:
        return rows[keep], suppressed, details
    return rows[keep], suppressed


def global_nms(
    cands: List[Dict[str, Any]],
    iou_threshold: float = 0.4,
    centrality_weight: float = 0.5,
    class_aware: bool = True,
    return_details: bool = False,
):
    """Single shared Centrality NMS pass over all candidates (direct + refine + unrouted + dynamic)."""
    groups = {}
    for idx, c in enumerate(cands):
        key = c['label'] if class_aware else '__all__'
        groups.setdefault(key, []).append(idx)
    kept, suppressed = [], []
    details: List[Dict[str, Any]] = []
    for key in sorted(groups, key=str):
        rows = np.array([[*cands[i]['bbox'], cands[i]['score'], cands[i]['centrality'], i]
                         for i in groups[key]], dtype=float).reshape(-1, 7)
        if return_details:
            k, s, group_details = centrality_nms(
                rows, iou_threshold, centrality_weight, return_details=True
            )
            for item in group_details:
                item['group'] = key
            details.extend(group_details)
        else:
            k, s = centrality_nms(rows, iou_threshold, centrality_weight)
        kept.extend(cands[int(r[6])] for r in k)
        suppressed.extend(s)
    if return_details:
        return kept, suppressed, details
    return kept, suppressed


def to_output(kept: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert kept candidates to API output format: {'bbox': [x, y, w, h], 'label', 'score'}."""
    return [{'bbox': [int(c['bbox'][0]), int(c['bbox'][1]),
                      int(c['bbox'][2]) - int(c['bbox'][0]), int(c['bbox'][3]) - int(c['bbox'][1])],
             'label': c['label'], 'score': str(round(float(c['score']), 6))} for c in kept]
