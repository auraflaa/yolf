# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for the full license text.

"""Canonical GNMS kernels, spatial trust helpers, and seam-touch detection.

The public kernels describe *what the score measures*, not a version number:

- ``centrality``     -- plain normalized distance from the tile centre (default)
- ``projection``     -- scale-weighted projection-effective score
- ``corridor``       -- ray-corridor occupancy (far box edge)
- ``gaussian``       -- 2D Gaussian coverage integral
- ``inner_edge_cdf`` -- 2D soft inner-edge sigmoid (normal CDF reach)
- ``super_gaussian`` -- 4th-order super-Gaussian flat-top gate
"""

import math
import os
from typing import Any, Mapping, Optional, Sequence, Tuple

from yolf.errors import ConfigurationError

CENTRALITY_MODES: Tuple[str, ...] = (
    "centrality",
    "projection",
    "corridor",
    "gaussian",
    "inner_edge_cdf",
    "super_gaussian",
)

# Retained legacy alias: co_v1 is the original corridor kernel.
CENTRALITY_ALIASES = {
    "co_v1": "corridor",
}


def canonical_centrality_mode(value: str) -> str:
    """Return the canonical kernel name, or raise an actionable error."""
    mode = str(value).strip().lower().replace("-", "_")
    mode = CENTRALITY_ALIASES.get(mode, mode)
    if mode not in CENTRALITY_MODES:
        raise ConfigurationError(
            f"Unknown centrality kernel {value!r}.",
            code="INVALID_GNMS_MODE",
            details={"gnms_mode": value, "valid": list(CENTRALITY_MODES)},
            remediation=(
                "Choose one of: centrality (default), projection, corridor, "
                "gaussian, inner_edge_cdf, or super_gaussian."
            ),
        )
    return mode


def _normal_cdf(z: float) -> float:
    """Standard normal CDF: Phi(z) = 0.5 * (1 + erf(z / sqrt(2)))."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _gaussian_box_mass(
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    cx: float,
    cy: float,
    sigma_x: float,
    sigma_y: float,
) -> float:
    """Probability mass of 2D Gaussian N([cx, cy], diag(sigma_x^2, sigma_y^2)) in box."""
    sqrt2 = math.sqrt(2.0)
    sx = sqrt2 * sigma_x
    sy = sqrt2 * sigma_y
    delta_x = math.erf((xmax - cx) / sx) - math.erf((xmin - cx) / sx)
    delta_y = math.erf((ymax - cy) / sy) - math.erf((ymin - cy) / sy)
    return 0.25 * delta_x * delta_y


def touches_inner_edge(
    bbox_xyxy: Sequence[float],
    win: Sequence[float],
    width: int,
    height: int,
    edge_px: int = 2,
) -> bool:
    """True if a window-relative box touches an interior tile border."""
    x1, y1, x2, y2 = bbox_xyxy
    wx1, wy1, wx2, wy2 = win
    ww, wh = wx2 - wx1, wy2 - wy1
    if (x1 <= edge_px and wx1 > 0) or (y1 <= edge_px and wy1 > 0):
        return True
    return (x2 >= ww - edge_px and wx2 < width) or (y2 >= wh - edge_px and wy2 < height)


def calculate_centrality(
    bbox: Sequence[float],
    batch_win_pos: Sequence[float],
    score: float,
    gnms_mode: str = "centrality",
    json_data: Optional[Mapping[str, Any]] = None,
) -> float:
    """Compute geometric reliability weight for one tile-local detection box."""
    gnms_mode = canonical_centrality_mode(gnms_mode)
    cfg = json_data or {}
    tile_w = float(batch_win_pos[2] - batch_win_pos[0])
    tile_h = float(batch_win_pos[3] - batch_win_pos[1])
    t_cx, t_cy = tile_w / 2.0, tile_h / 2.0
    obj_cx = (bbox[0] + bbox[2]) / 2.0
    obj_cy = (bbox[1] + bbox[3]) / 2.0
    dist = math.hypot(obj_cx - t_cx, obj_cy - t_cy)

    if gnms_mode == "gaussian":
        sigma_scale = float(os.getenv("GNMS_SIGMA_SCALE", cfg.get("sigma_scale", 0.25)))
        sigma_x = sigma_scale * tile_w
        sigma_y = sigma_scale * tile_h
        return float(
            _gaussian_box_mass(
                bbox[0], bbox[2], bbox[1], bbox[3], t_cx, t_cy, sigma_x, sigma_y
            )
        )

    if gnms_mode == "inner_edge_cdf":
        tau_scale = float(os.getenv("GNMS_TAU_SCALE", cfg.get("tau_scale", 0.3333)))
        a = 0.5 * (bbox[2] - bbox[0])
        b = 0.5 * (bbox[3] - bbox[1])
        r_box = math.sqrt(a * a + b * b)
        r_tile = math.sqrt((0.5 * tile_w) ** 2 + (0.5 * tile_h) ** 2)
        tau = max(1e-6, tau_scale * r_tile)
        return float(_normal_cdf((r_box - dist) / tau))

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
            beta = float(os.getenv("GNMS_BETA", cfg.get("beta", 0.5)))
            s_min = float(os.getenv("GNMS_S_MIN", cfg.get("s_min", 0.05)))
            S = max(s_min, ((w * h) / (tile_w * tile_h)) ** beta)
        else:
            S = 1.0

    if gnms_mode == "centrality":
        return float(C)
    if gnms_mode == "super_gaussian":
        if dist < 1e-6:
            return 1.0
        tau_sg = float(os.getenv("GNMS_TAU_SG", cfg.get("tau_sg", 0.85)))
        d_norm = min(1.0, float(dist) / max(float(R_dir), 1e-6))
        return float(math.exp(-((d_norm / max(tau_sg, 1e-6)) ** 4)))
    if gnms_mode == "projection":
        lambda_pe = float(os.getenv("GNMS_LAMBDA", cfg.get("lambda_pe", 1.0)))
        if lambda_pe < 0:
            return float(score)
        return float(max(0.0, C * (1.0 - lambda_pe * S * (E / R_dir))))
    if gnms_mode == "corridor":
        return float(max(0.0, 1.0 - (dist + E) / R_dir))
    return float(C)


def calculate_centrality_many(
    boxes: Any,
    batch_win_pos: Sequence[float],
    scores: Any,
    gnms_mode: str = "centrality",
    json_data: Optional[Mapping[str, Any]] = None,
):
    """Vectorized :func:`calculate_centrality` for a batch of tile detections."""
    import numpy as np

    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if boxes.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)
    cfg = json_data or {}
    mode = canonical_centrality_mode(gnms_mode)
    if mode == "gaussian":
        tile_w = float(batch_win_pos[2] - batch_win_pos[0])
        tile_h = float(batch_win_pos[3] - batch_win_pos[1])
        if tile_w <= 0 or tile_h <= 0:
            return np.zeros((boxes.shape[0],), dtype=np.float64)
        sigma_scale = float(cfg.get("sigma_scale", cfg.get("sigma_ratio", 0.25)))
        sigma_x = max(1e-6, sigma_scale * tile_w)
        sigma_y = max(1e-6, sigma_scale * tile_h)
        t_cx = (float(batch_win_pos[0]) + float(batch_win_pos[2])) / 2.0
        t_cy = (float(batch_win_pos[1]) + float(batch_win_pos[3])) / 2.0
        return np.asarray(
            [
                _gaussian_box_mass(
                    float(box[0]), float(box[1]), float(box[2]), float(box[3]),
                    t_cx, t_cy, sigma_x, sigma_y,
                )
                for box in boxes
            ],
            dtype=np.float64,
        )

    tile_w = float(batch_win_pos[2] - batch_win_pos[0])
    tile_h = float(batch_win_pos[3] - batch_win_pos[1])
    t_cx, t_cy = tile_w / 2.0, tile_h / 2.0
    obj_cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    obj_cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
    dx = obj_cx - t_cx
    dy = obj_cy - t_cy
    dist = np.hypot(dx, dy)

    if mode == "inner_edge_cdf":
        tau_scale = float(os.getenv("GNMS_TAU_SCALE", cfg.get("tau_scale", 0.3333)))
        a = 0.5 * (boxes[:, 2] - boxes[:, 0])
        b = 0.5 * (boxes[:, 3] - boxes[:, 1])
        r_box = np.hypot(a, b)
        r_tile = math.sqrt((0.5 * tile_w) ** 2 + (0.5 * tile_h) ** 2)
        tau = max(1e-6, tau_scale * r_tile)
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        z = ((r_box - dist) / tau) * inv_sqrt2
        return np.fromiter(
            (0.5 * (1.0 + math.erf(float(v))) for v in z),
            dtype=np.float64,
            count=len(z),
        )

    centered = dist < 1e-6
    safe_dist = np.where(centered, 1.0, dist)
    cos_theta = np.divide(dx, safe_dist, out=np.zeros_like(dx), where=~centered)
    sin_theta = np.divide(dy, safe_dist, out=np.zeros_like(dy), where=~centered)
    abs_cos = np.abs(cos_theta)
    abs_sin = np.abs(sin_theta)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_dir_x = np.where(abs_cos > 0.0, (tile_w / 2.0) / abs_cos, np.inf)
        r_dir_y = np.where(abs_sin > 0.0, (tile_h / 2.0) / abs_sin, np.inf)
    r_dir = np.minimum(r_dir_x, r_dir_y)
    centrality = np.maximum(0.0, 1.0 - dist / r_dir)
    centrality[centered] = 1.0

    if mode == "centrality":
        return centrality
    if mode == "super_gaussian":
        tau_sg = float(os.getenv("GNMS_TAU_SG", cfg.get("tau_sg", 0.85)))
        d_norm = np.minimum(1.0, dist / np.maximum(r_dir, 1e-6))
        vals = np.exp(-((d_norm / max(tau_sg, 1e-6)) ** 4))
        vals[centered] = 1.0
        return vals

    width = boxes[:, 2] - boxes[:, 0]
    height = boxes[:, 3] - boxes[:, 1]
    extent = (width / 2.0) * abs_cos + (height / 2.0) * abs_sin
    if mode == "corridor":
        return np.maximum(0.0, 1.0 - (dist + extent) / r_dir)

    beta = float(os.getenv("GNMS_BETA", cfg.get("beta", 0.5)))
    s_min = float(os.getenv("GNMS_S_MIN", cfg.get("s_min", 0.05)))
    scale = np.maximum(s_min, ((width * height) / (tile_w * tile_h)) ** beta)
    lambda_pe = float(os.getenv("GNMS_LAMBDA", cfg.get("lambda_pe", 1.0)))
    if lambda_pe < 0:
        return np.asarray(scores, dtype=np.float64)
    values = np.maximum(
        0.0, centrality * (1.0 - lambda_pe * scale * (extent / r_dir))
    )
    values[centered] = 1.0
    return values


__all__ = [
    "CENTRALITY_MODES",
    "CENTRALITY_ALIASES",
    "canonical_centrality_mode",
    "calculate_centrality",
    "calculate_centrality_many",
    "touches_inner_edge",
]
