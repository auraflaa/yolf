import math
import unittest

import numpy as np

from yolf.common.centrality import canonical_centrality_mode
from yolf.utils import (
    calculate_centrality as yolf_calculate_centrality,
)
from yolf.utils import (
    calculate_centrality_many,
    centrality_nms,
)
from yolf_a.utils import calculate_centrality as yolf_a_calculate_centrality


class CentralityModesTest(unittest.TestCase):
    def test_plain_centrality_calculation(self):
        # Center of tile (320, 320), object at (220, 320).
        # Dist = 100, R_dir = 320 -> 1.0 - 100 / 320 = 0.6875
        bbox = [170, 270, 270, 370]
        tile_pos = [0, 0, 640, 640]

        for mode in ("centrality", "distance"):
            c_yolf = yolf_calculate_centrality(bbox, tile_pos, 0.8, mode, {})
            c_yolf_a = yolf_a_calculate_centrality(bbox, tile_pos, 0.8, mode, {})
            self.assertAlmostEqual(c_yolf, 0.6875, places=4, msg=mode)
            self.assertAlmostEqual(c_yolf_a, 0.6875, places=4, msg=mode)

    def test_projection_centrality_calculation(self):
        # Scale-weighted projection: Q = C * (1 - lambda * S * E / R_dir)
        bbox = [170, 270, 270, 370]
        tile_pos = [0, 0, 640, 640]

        c_yolf = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'projection', {})
        c_yolf_a = yolf_a_calculate_centrality(bbox, tile_pos, 0.8, 'projection', {})

        C = 1.0 - 100.0 / 320.0
        expected = C * (1.0 - 0.15625 * 50.0 / 320.0)
        self.assertAlmostEqual(c_yolf, expected, places=4)
        self.assertAlmostEqual(c_yolf_a, expected, places=4)

    def test_projection_negative_lambda_fallback(self):
        bbox = [170, 270, 270, 370]
        tile_pos = [0, 0, 640, 640]

        c_yolf = yolf_calculate_centrality(
            bbox, tile_pos, 0.85, 'projection', {'lambda_pe': -1.0}
        )
        self.assertEqual(c_yolf, 0.85)

    def test_gaussian_centrality_calculation(self):
        bbox = [170, 270, 270, 370]
        tile_pos = [0, 0, 640, 640]
        cx, cy = 320.0, 320.0
        sigma_x = sigma_y = 0.25 * 640.0
        sx = math.sqrt(2.0) * sigma_x
        sy = math.sqrt(2.0) * sigma_y
        delta_x = math.erf((bbox[2] - cx) / sx) - math.erf((bbox[0] - cx) / sx)
        delta_y = math.erf((bbox[3] - cy) / sy) - math.erf((bbox[1] - cy) / sy)
        expected = 0.25 * delta_x * delta_y

        c_yolf = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'gaussian', {})
        c_yolf_a = yolf_a_calculate_centrality(bbox, tile_pos, 0.8, 'gaussian', {})
        self.assertAlmostEqual(c_yolf, expected, places=6)
        self.assertAlmostEqual(c_yolf_a, expected, places=6)

    def test_kernel_hyperparameter_overrides(self):
        bbox = [170, 270, 270, 370]
        tile_pos = [0, 0, 640, 640]

        c_default = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'gaussian', {})
        c_scaled = yolf_calculate_centrality(
            bbox, tile_pos, 0.8, 'gaussian', {'sigma_scale': 0.5}
        )
        self.assertNotAlmostEqual(c_default, c_scaled, places=6)

        p_default = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'projection', {})
        p_scaled = yolf_calculate_centrality(
            bbox, tile_pos, 0.8, 'projection', {'beta': 1.0}
        )
        self.assertNotAlmostEqual(p_default, p_scaled, places=6)

    def test_centrality_nms_keeps_base_trust_sentinel(self):
        # A base-pass detection carries centrality 1.1.  It must outrank a
        # slightly higher-scoring overlapping tile detection.
        rows = np.array([
            [0.0, 0.0, 100.0, 100.0, 0.99, 1.0],
            [0.0, 0.0, 100.0, 100.0, 0.95, 1.1],
        ])
        kept, _ = centrality_nms(rows, iou_threshold=0.5, centrality_weight=0.5)
        self.assertEqual(len(kept), 1)
        self.assertAlmostEqual(kept[0][4], 0.95)

    def test_corner_bounding_box(self):
        """Boxes located at the tile corners have low centrality and do not error."""
        tile_pos = [0, 0, 640, 640]
        corner_box = [0, 0, 20, 20]  # top-left corner
        for mode in ("centrality", "projection", "gaussian"):
            c = yolf_calculate_centrality(corner_box, tile_pos, 0.9, mode, {})
            self.assertTrue(math.isfinite(c), f"Centrality for {mode} must be finite")
            self.assertGreaterEqual(c, -0.05, f"Corner centrality for {mode} should be near 0")
            self.assertLess(c, 0.2, f"Corner centrality for {mode} should be low")

    def test_zero_area_box_at_center(self):
        """Zero-area / point box placed at the tile center evaluates safely."""
        tile_pos = [0, 0, 640, 640]
        point_box = [320, 320, 320, 320]
        c_cent = yolf_calculate_centrality(point_box, tile_pos, 0.8, "centrality", {})
        self.assertAlmostEqual(c_cent, 1.0, places=4)
        c_proj = yolf_calculate_centrality(point_box, tile_pos, 0.8, "projection", {})
        self.assertAlmostEqual(c_proj, 1.0, places=4)
        c_gauss = yolf_calculate_centrality(point_box, tile_pos, 0.8, "gaussian", {})
        self.assertAlmostEqual(c_gauss, 0.0, places=4)

    def test_oversized_box_boundary(self):
        """Oversized box spanning beyond the tile boundary evaluates safely without crash."""
        tile_pos = [0, 0, 640, 640]
        huge_box = [-200, -200, 840, 840]
        for mode in ("centrality", "projection", "gaussian"):
            c = yolf_calculate_centrality(huge_box, tile_pos, 0.75, mode, {})
            self.assertTrue(math.isfinite(c), f"Oversized box centrality for {mode} must be finite")

    def test_modes_invariants_across_diverse_boxes(self):
        """All centrality modes produce finite float values without crashing across diverse geometries."""
        tile_pos = [0, 0, 640, 640]
        test_boxes = [
            [0, 0, 10, 10],            # top-left corner
            [630, 0, 640, 10],          # top-right corner
            [0, 630, 10, 640],          # bottom-left corner
            [630, 630, 640, 640],       # bottom-right corner
            [270, 270, 370, 370],       # perfectly centered
            [319, 319, 321, 321],       # tiny centered box
            [10, 300, 630, 340],        # thin horizontal strip
            [300, 10, 340, 630],        # thin vertical strip
            [-50, -50, 690, 690],       # oversized box
        ]
        for box in test_boxes:
            for mode in ("centrality", "projection", "gaussian"):
                val = yolf_calculate_centrality(box, tile_pos, 0.8, mode, {})
                self.assertTrue(
                    math.isfinite(val),
                    f"Mode {mode} returned non-finite value {val} for box {box}",
                )

    def test_public_modes(self):
        self.assertEqual(canonical_centrality_mode('centrality'), 'centrality')
        self.assertEqual(canonical_centrality_mode('projection'), 'projection')
        self.assertEqual(canonical_centrality_mode('gaussian'), 'gaussian')

    def test_legacy_mode_aliases(self):
        aliases = {
            'original': 'centrality',
            'base': 'centrality',
            'distance': 'centrality',
            'co': 'projection',
            'corridor': 'projection',
            'corridor_raw': 'projection',
            'projection_raw': 'projection',
            'projection_soft': 'projection',
            'co_v1': 'projection',
            'co_v2': 'projection',
            'co_v4': 'gaussian',
            'pe': 'projection',
            'pe_v1': 'projection',
            'pe_v2': 'projection',
            'pe_v4': 'projection',
        }
        for legacy, canonical in aliases.items():
            self.assertEqual(
                canonical_centrality_mode(legacy),
                canonical,
                msg=legacy,
            )
            self.assertEqual(
                canonical_centrality_mode(legacy.upper()),
                canonical,
                msg=legacy,
            )


class BatchedCentralityTest(unittest.TestCase):
    def test_matches_scalar_helper(self):
        rng = np.random.default_rng(7)
        boxes = rng.uniform([-40, -40, -40, -40], [680, 680, 680, 680], size=(200, 4))
        boxes[:, 2] = np.maximum(boxes[:, 2], boxes[:, 0] + 1.0)
        boxes[:, 3] = np.maximum(boxes[:, 3], boxes[:, 1] + 1.0)
        scores = rng.uniform(0.01, 1.0, size=200)
        tile = [0, 0, 640, 640]
        for mode in ("centrality", "projection", "pe_v2", "gaussian"):
            expected = [
                yolf_calculate_centrality(box, tile, score, mode, {})
                for box, score in zip(boxes, scores)
            ]
            actual = calculate_centrality_many(boxes, tile, scores, mode, {})
            np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12, err_msg=mode)

    def test_centered_and_empty(self):
        empty = calculate_centrality_many([], [0, 0, 640, 640], [], "projection", {})
        self.assertEqual(empty.shape, (0,))
        centered = calculate_centrality_many(
            [[315, 315, 325, 325]], [0, 0, 640, 640], [0.9], "projection", {}
        )
        self.assertEqual(float(centered[0]), 1.0)

    def test_negative_lambda_returns_scores(self):
        actual = calculate_centrality_many(
            [[10, 10, 30, 30], [100, 100, 160, 160]],
            [0, 0, 640, 640],
            [0.2, 0.7],
            "projection",
            {"lambda_pe": -1.0},
        )
        np.testing.assert_allclose(actual, [0.2, 0.7], rtol=0.0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
