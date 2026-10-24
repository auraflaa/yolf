import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import math
import unittest

from src.yolf.frs import (
    dynamic_rho,
    foveated_radius,
    is_centroid_in_foveated_zone,
    tile_circumradius,
)


class FoveatedRedundancySuppressionTest(unittest.TestCase):
    def test_tile_circumradius_is_half_diagonal(self):
        self.assertAlmostEqual(tile_circumradius(100, 100), math.hypot(50, 50))
        self.assertAlmostEqual(tile_circumradius(120, 80), math.hypot(60, 40))

    def test_dynamic_rho_uses_largest_object_side_and_smallest_tile_side(self):
        rho = dynamic_rho(
            object_width=20,
            object_height=10,
            tile_width=100,
            tile_height=80,
            alpha_c=0.5,
        )
        self.assertAlmostEqual(rho, 0.875)

    def test_dynamic_rho_clamps_to_zero_for_large_objects(self):
        self.assertEqual(
            dynamic_rho(
                object_width=200,
                object_height=40,
                tile_width=100,
                tile_height=100,
            ),
            0.0,
        )

    def test_dynamic_rho_supports_fixed_rho_special_case(self):
        self.assertAlmostEqual(
            dynamic_rho(
                object_width=20,
                object_height=20,
                tile_width=100,
                tile_height=100,
                alpha_c=0.0,
                floor=0.70,
                ceiling=0.70,
            ),
            0.70,
        )

    def test_foveated_radius_scales_tile_circumradius(self):
        expected = 0.8 * tile_circumradius(100, 100)
        self.assertAlmostEqual(
            foveated_radius(
                object_width=20,
                object_height=20,
                tile_width=100,
                tile_height=100,
            ),
            expected,
        )

    def test_centroid_inside_foveated_zone_is_suppressed(self):
        self.assertTrue(
            is_centroid_in_foveated_zone(
                candidate_centroid=(10, 0),
                tile_centroid=(0, 0),
                object_width=20,
                object_height=20,
                tile_width=100,
                tile_height=100,
            )
        )

    def test_centroid_outside_foveated_zone_is_not_suppressed(self):
        self.assertFalse(
            is_centroid_in_foveated_zone(
                candidate_centroid=(80, 0),
                tile_centroid=(0, 0),
                object_width=20,
                object_height=20,
                tile_width=100,
                tile_height=100,
            )
        )

    def test_fixed_rho_ablation_flows_through_predicate(self):
        self.assertFalse(
            is_centroid_in_foveated_zone(
                candidate_centroid=(50, 0),
                tile_centroid=(0, 0),
                object_width=20,
                object_height=20,
                tile_width=100,
                tile_height=100,
                alpha_c=0.0,
                floor=0.70,
                ceiling=0.70,
            )
        )

    def test_invalid_dimensions_raise(self):
        with self.assertRaises(ValueError):
            dynamic_rho(0, 10, 100, 100)
        with self.assertRaises(ValueError):
            tile_circumradius(100, -1)


if __name__ == "__main__":
    unittest.main()