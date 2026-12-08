# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for the full license text.

"""Shared spatial helpers for coverage and refinement windows.

Keeping these routines in one place makes the base and A pipelines use the
same boundary, grid-count, and residual-coverage rules.
"""

import math
from typing import Any, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from yolf.errors import ConfigurationError

Window = Tuple[int, int, int, int]
GRID_PLACEMENTS: Tuple[str, ...] = ("edge_clipped", "boundary_shifted")


def resolve_grid_placement(
    payload: Optional[Mapping[str, Any]] = None,
    cfg: Optional[Mapping[str, Any]] = None,
) -> Tuple[str, bool]:
    """Resolve ``grid_placement`` (``edge_clipped`` | ``boundary_shifted``) and bool flag."""
    raw = None
    if payload is not None and payload.get("grid_placement") is not None:
        raw = payload.get("grid_placement")
    elif cfg is not None and cfg.get("grid_placement") is not None and (
        payload is None or payload.get("boundary_shift_grid") is None
    ):
        raw = cfg.get("grid_placement")

    if raw is not None:
        mode = str(raw).strip().lower().replace("-", "_")
        if mode not in GRID_PLACEMENTS:
            raise ConfigurationError(
                f"Unknown grid_placement {raw!r}.",
                code="INVALID_GRID_PLACEMENT",
                details={"grid_placement": raw, "valid": list(GRID_PLACEMENTS)},
                remediation="Choose 'edge_clipped' or 'boundary_shifted'.",
            )
        return mode, (mode == "boundary_shifted")

    b_raw = None
    if payload is not None and payload.get("boundary_shift_grid") is not None:
        b_raw = payload.get("boundary_shift_grid")
    elif cfg is not None and cfg.get("boundary_shift_grid") is not None:
        b_raw = cfg.get("boundary_shift_grid")

    if isinstance(b_raw, bool):
        shifted = b_raw
    elif b_raw is None:
        shifted = False
    else:
        shifted = str(b_raw).strip().lower() in ("1", "true", "yes", "on")
    return ("boundary_shifted" if shifted else "edge_clipped"), shifted


def target_window(
    cx: float,
    cy: float,
    tile: int,
    width: int,
    height: int,
) -> Window:
    """Return a full-size ``tile`` window centered near ``(cx, cy)``.

    Boundary windows shift into the image instead of shrinking, so a detection
    near an edge receives the same magnification as one in the interior.
    """
    tile = max(1, int(tile))
    x1 = int(round(min(max(cx - tile / 2.0, 0), max(width - tile, 0))))
    y1 = int(round(min(max(cy - tile / 2.0, 0), max(height - tile, 0))))
    return x1, y1, min(width, x1 + tile), min(height, y1 + tile)


def grid_windows(
    width: int,
    height: int,
    grid_size: Sequence[int],
    tile_w: float,
    tile_h: float,
    overlap: float,
    boundary_shift: bool = False,
) -> List[Window]:
    """Build the Layer-1 coverage grid.

    ``grid_size`` may be an explicit column/row count.  When a cell is wider
    than the nominal tile, the effective window grows to the cell size so
    adjacent cells cannot leave uncovered bands.  When ``boundary_shift`` is
    True, border tiles shift inward instead of clipping at image edges so
    their full ``span_w x span_h`` magnification footprint is preserved.
    """
    cols = max(1, int(grid_size[0]))
    rows = max(1, int(grid_size[1]))
    # Ceiling division keeps the final row/column inside the image instead of
    # leaving a one-to-several-pixel uncovered band when the dimensions are
    # not evenly divisible by the grid counts.
    patch_w = max(1, (width + cols - 1) // cols)
    patch_h = max(1, (height + rows - 1) // rows)
    tile_w = max(float(tile_w), patch_w)
    tile_h = max(float(tile_h), patch_h)
    span_x = tile_w * (1.0 + float(overlap))
    span_y = tile_h * (1.0 + float(overlap))
    span_w = min(width, max(1, int(math.ceil(span_x))))
    span_h = min(height, max(1, int(math.ceil(span_y))))

    windows: List[Window] = []
    for j in range(rows):
        cy = (j + 0.5) * patch_h
        for i in range(cols):
            cx = (i + 0.5) * patch_w
            if boundary_shift:
                x1 = int(round(min(max(cx - span_w / 2.0, 0), max(width - span_w, 0))))
                y1 = int(round(min(max(cy - span_h / 2.0, 0), max(height - span_h, 0))))
                x2 = min(width, x1 + span_w)
                y2 = min(height, y1 + span_h)
            else:
                x1 = max(0, math.floor(cx - span_x / 2))
                y1 = max(0, math.floor(cy - span_y / 2))
                x2 = min(width, math.ceil(cx + span_x / 2))
                y2 = min(height, math.ceil(cy + span_y / 2))
            windows.append((x1, y1, x2, y2))
    return windows


def residual_windows(
    width: int,
    height: int,
    grid_size: Sequence[int],
    tile_w: float,
    tile_h: float,
    overlap: float,
    covered: Iterable[Window],
    budget: Optional[int] = None,
    boundary_shift: bool = True,
) -> List[Window]:
    """Return grid windows that still contain uncovered pixels.

    Adding a window marks its pixels covered immediately, so adjacent clamped
    windows cannot enqueue the same residual crop twice.
    """
    if budget is not None and int(budget) <= 0:
        return []
    coverage = np.zeros((height, width), dtype=bool)
    for x1, y1, x2, y2 in covered:
        coverage[y1:y2, x1:x2] = True

    cols = max(1, int(grid_size[0]))
    rows = max(1, int(grid_size[1]))
    # Ceiling division keeps the final row/column inside the image instead of
    # leaving a one-to-several-pixel uncovered band when the dimensions are
    # not evenly divisible by the grid counts.
    patch_w = max(1, (width + cols - 1) // cols)
    patch_h = max(1, (height + rows - 1) // rows)
    tile_w = max(float(tile_w), patch_w)
    tile_h = max(float(tile_h), patch_h)
    span_x = tile_w * (1.0 + float(overlap))
    span_y = tile_h * (1.0 + float(overlap))

    windows: List[Window] = []
    remaining = None if budget is None else max(0, int(budget))
    for j in range(rows):
        if remaining is not None and remaining <= 0:
            break
        gcy = (j + 0.5) * patch_h
        for i in range(cols):
            if remaining is not None and remaining <= 0:
                break
            gcx = (i + 0.5) * patch_w

            gx1 = math.floor(gcx - span_x / 2)
            gy1 = math.floor(gcy - span_y / 2)
            gx2 = math.ceil(gcx + span_x / 2)
            gy2 = math.ceil(gcy + span_y / 2)

            if boundary_shift:
                if gx1 < 0:
                    gx1, gx2 = 0, min(width, math.ceil(span_x))
                if gy1 < 0:
                    gy1, gy2 = 0, min(height, math.ceil(span_y))
                if gx2 > width:
                    gx2, gx1 = width, max(0, width - math.ceil(span_x))
                if gy2 > height:
                    gy2, gy1 = height, max(0, height - math.ceil(span_y))
            else:
                gx1 = max(0, gx1)
                gy1 = max(0, gy1)
                gx2 = min(width, gx2)
                gy2 = min(height, gy2)

            if coverage[gy1:gy2, gx1:gx2].all():
                continue

            windows.append((gx1, gy1, gx2, gy2))
            coverage[gy1:gy2, gx1:gx2] = True
            if remaining is not None:
                remaining -= 1

    return windows


__all__ = [
    "GRID_PLACEMENTS",
    "resolve_grid_placement",
    "target_window",
    "grid_windows",
    "residual_windows",
]
