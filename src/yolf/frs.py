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
yolf/frs.py  -  Foveated Redundancy Suppression (FRS)
===================================================
Core mathematical operations for estimating spatial priority zones, foveal radii,
and suppressing redundant object-centric compute allocations.
"""

import math

def tile_circumradius(tile_width: float, tile_height: float) -> float:
    """
    Calculate the circumradius of a patch of given width and height.
    This corresponds to the maximum possible distance from the center
    to any corner of the patch.
    """
    if tile_width <= 0 or tile_height <= 0:
        raise ValueError("Dimensions must be positive")
    return math.hypot(tile_width / 2.0, tile_height / 2.0)

def dynamic_rho(
    object_width: float,
    object_height: float,
    tile_width: float,
    tile_height: float,
    alpha_c: float = 1.0,
    floor: float = 0.0,
    ceiling: float = 1.0,
) -> float:
    """
    Compute the foveal centrality coefficient (rho).
    
    rho = 1.0 - alpha_c * (max(obj_w, obj_h) / min(tile_w, tile_h))
    clamped between [floor, ceiling].
    
    A higher density or larger object size relative to the patch reduces rho,
    resulting in a tighter central region (fewer suppressed tiles in dense areas).
    """
    if object_width <= 0 or object_height <= 0 or tile_width <= 0 or tile_height <= 0:
        raise ValueError("Dimensions must be positive")
    
    ratio = max(object_width, object_height) / min(tile_width, tile_height)
    rho = 1.0 - alpha_c * ratio
    return max(floor, min(ceiling, rho))

def foveated_radius(
    object_width: float,
    object_height: float,
    tile_width: float,
    tile_height: float,
    alpha_c: float = 1.0,
    floor: float = 0.0,
    ceiling: float = 1.0,
) -> float:
    """
    Calculate the foveated exclusion radius (in pixels) for a given object and tile size.
    """
    rho = dynamic_rho(object_width, object_height, tile_width, tile_height, alpha_c, floor, ceiling)
    r = tile_circumradius(tile_width, tile_height)
    return rho * r

def is_centroid_in_foveated_zone(
    candidate_centroid: tuple,
    tile_centroid: tuple,
    object_width: float,
    object_height: float,
    tile_width: float,
    tile_height: float,
    alpha_c: float = 1.0,
    floor: float = 0.0,
    ceiling: float = 1.0,
) -> bool:
    """
    Check if a candidate centroid lies within the foveated exclusion zone of a placed tile.
    Returns True if it falls within the radius, indicating compute allocation suppression should trigger.
    """
    dist = math.hypot(candidate_centroid[0] - tile_centroid[0], candidate_centroid[1] - tile_centroid[1])
    r_fov = foveated_radius(object_width, object_height, tile_width, tile_height, alpha_c, floor, ceiling)
    return dist <= r_fov
