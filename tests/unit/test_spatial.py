# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

"""Regression tests for coverage and refinement window geometry."""

import unittest

import numpy as np

from yolf.common.spatial import grid_windows, residual_windows, target_window


def coverage_of(windows, width, height):
    mask = np.zeros((height, width), dtype=bool)
    for x1, y1, x2, y2 in windows:
        mask[y1:y2, x1:x2] = True
    return mask


class TargetWindowTests(unittest.TestCase):
    def test_interior_window_is_centered(self):
        self.assertEqual(
            target_window(500, 500, 320, 1000, 1000),
            (340, 340, 660, 660),
        )

    def test_boundary_windows_shift_instead_of_shrinking(self):
        self.assertEqual(
            target_window(40, 40, 320, 1000, 1000),
            (0, 0, 320, 320),
        )
        self.assertEqual(
            target_window(980, 980, 320, 1000, 1000),
            (680, 680, 1000, 1000),
        )

    def test_tile_larger_than_image_is_clipped(self):
        self.assertEqual(
            target_window(10, 10, 320, 200, 100),
            (0, 0, 200, 100),
        )


class GridWindowTests(unittest.TestCase):
    def test_small_grid_count_covers_whole_image(self):
        windows = grid_windows(2000, 2000, (2, 2), 640, 640, 0.0)
        self.assertEqual(len(windows), 4)
        self.assertTrue(coverage_of(windows, 2000, 2000).all())

    def test_pixel_grid_size_still_covers_whole_image(self):
        windows = grid_windows(1920, 1080, (3, 2), 640, 640, 0.2)
        self.assertEqual(len(windows), 6)
        self.assertTrue(coverage_of(windows, 1920, 1080).all())

    def test_non_divisible_grid_still_covers_whole_image(self):
        windows = grid_windows(1000, 1000, (3, 3), 100, 100, 0.0)
        self.assertEqual(len(windows), 9)
        self.assertTrue(coverage_of(windows, 1000, 1000).all())

    def test_fractional_tile_bounds_do_not_leave_edge_gaps(self):
        windows = grid_windows(50, 130, (2, 2), 64, 64, 0.0)
        self.assertTrue(coverage_of(windows, 50, 130).all())


class ResidualWindowTests(unittest.TestCase):
    def test_covered_windows_are_not_enqueued_twice(self):
        # Every clamped column collapses onto the same full-width crop.  Once
        # the first crop is marked covered, the remaining cells must be skipped.
        windows = residual_windows(100, 100, (4, 1), 640, 640, 0.2, [])
        self.assertEqual(len(windows), 1)

    def test_existing_coverage_is_respected(self):
        existing = [(0, 0, 1000, 1000)]
        windows = residual_windows(
            2000, 2000, (2, 2), 640, 640, 0.0, existing
        )
        self.assertEqual(
            windows,
            [
                (1000, 0, 2000, 1000),
                (0, 1000, 1000, 2000),
                (1000, 1000, 2000, 2000),
            ],
        )
        self.assertTrue(coverage_of(existing + windows, 2000, 2000).all())

    def test_budget_limits_residual_tiles(self):
        windows = residual_windows(2000, 2000, (2, 2), 640, 640, 0.0, [], 2)
        self.assertEqual(len(windows), 2)


if __name__ == "__main__":
    unittest.main()
