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

"""Shared spatial helpers for coverage and refinement windows.

Keeping these routines in one place makes the base and A pipelines use the
same boundary, grid-count, and residual-coverage rules.
"""

import math
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

Window = Tuple[int, int, int, int]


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
) -> List[Window]:
    """Build the Layer-1 coverage grid.

    ``grid_size`` may be an explicit column/row count.  When a cell is wider
    than the nominal tile, the effective window grows to the cell size so
    adjacent cells cannot leave uncovered bands.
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

    windows: List[Window] = []
    for j in range(rows):
        cy = (j + 0.5) * patch_h
        for i in range(cols):
            cx = (i + 0.5) * patch_w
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
) -> List[Window]:
    """Return grid windows that still contain uncovered pixels.

    Adding a window marks its pixels covered immediately, so adjacent clamped
    windows cannot enqueue the same residual crop twice.
    """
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

            if gx1 < 0:
                gx1, gx2 = 0, min(width, math.ceil(span_x))
            if gy1 < 0:
                gy1, gy2 = 0, min(height, math.ceil(span_y))
            if gx2 > width:
                gx2, gx1 = width, max(0, width - math.ceil(span_x))
            if gy2 > height:
                gy2, gy1 = height, max(0, height - math.ceil(span_y))

            if coverage[gy1:gy2, gx1:gx2].all():
                continue

            windows.append((gx1, gy1, gx2, gy2))
            coverage[gy1:gy2, gx1:gx2] = True
            if remaining is not None:
                remaining -= 1

    return windows


__all__ = ["target_window", "grid_windows", "residual_windows"]
