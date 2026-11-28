# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

"""Unit tests verifying paper-benchmark parity elements in the yolf package:
super_gaussian and inner_edge_cdf GNMS kernels, boundary_shifted grid_placement,
grid_edge_drop across YOLF-A/YOLF-S, and the paper_campaign / paper presets.
"""

import unittest

import numpy as np

from yolf import YOLF, YOLFA, YOLFS
from yolf.common.centrality import CENTRALITY_MODES, canonical_centrality_mode
from yolf.common.models import MockDetectionModel
from yolf.common.spatial import (
    GRID_PLACEMENTS,
    grid_windows,
    residual_windows,
    resolve_grid_placement,
)
from yolf.errors import ConfigurationError
from yolf.presets import list_presets, resolve_preset
from yolf import utils as base_utils
from yolf_a import utils as a_utils
from yolf_s import utils as s_utils


class TestPaperKernelsAndParity(unittest.TestCase):
    def test_all_six_canonical_kernels_registered(self):
        for mode in (
            "centrality",
            "projection",
            "corridor",
            "gaussian",
            "inner_edge_cdf",
            "super_gaussian",
        ):
            self.assertIn(mode, CENTRALITY_MODES)
            self.assertEqual(canonical_centrality_mode(mode), mode)
        self.assertEqual(canonical_centrality_mode("super-gaussian"), "super_gaussian")
        self.assertEqual(canonical_centrality_mode("inner-edge-cdf"), "inner_edge_cdf")
        self.assertEqual(canonical_centrality_mode("co_v1"), "corridor")

    def test_super_gaussian_and_inner_edge_cdf_scalar_vectorized_parity(self):
        win = [0, 0, 640, 640]
        boxes = np.array(
            [
                [300.0, 300.0, 340.0, 340.0],  # centered
                [10.0, 300.0, 50.0, 340.0],    # near left border
                [560.0, 560.0, 636.0, 636.0],  # near corner
                [160.0, 160.0, 240.0, 240.0],  # mid-interior
            ],
            dtype=np.float64,
        )
        scores = np.array([0.9, 0.8, 0.7, 0.85], dtype=np.float64)
        cfg = {"tau_sg": 0.85, "tau_scale": 0.3333}

        for mode in ("super_gaussian", "inner_edge_cdf"):
            vec_base = base_utils.calculate_centrality_many(boxes, win, scores, mode, cfg)
            vec_s = s_utils.calculate_centrality_many(boxes, win, scores, mode, cfg)
            self.assertEqual(vec_base.shape, (4,))
            np.testing.assert_allclose(vec_base, vec_s, atol=1e-12)

            for idx, (box, score) in enumerate(zip(boxes, scores)):
                c_base = base_utils.calculate_centrality(box, win, score, mode, cfg)
                c_a = a_utils.calculate_centrality(box, win, score, mode, cfg)
                c_s = s_utils.calculate_centrality(box, win, score, mode, cfg)
                self.assertAlmostEqual(c_base, float(vec_base[idx]), places=12)
                self.assertAlmostEqual(c_base, c_a, places=12)
                self.assertAlmostEqual(c_base, c_s, places=12)
                self.assertGreaterEqual(c_base, 0.0)
                self.assertLessEqual(c_base, 1.0)

            # Center box must strictly outrank border box.
            self.assertGreater(vec_base[0], vec_base[1])

    def test_boundary_shifted_grid_placement(self):
        self.assertEqual(GRID_PLACEMENTS, ("edge_clipped", "boundary_shifted"))
        self.assertEqual(resolve_grid_placement({"grid_placement": "boundary_shifted"}), ("boundary_shifted", True))
        self.assertEqual(resolve_grid_placement({"grid_placement": "edge_clipped"}), ("edge_clipped", False))
        with self.assertRaises(ConfigurationError):
            resolve_grid_placement({"grid_placement": "unknown_mode"})

        clipped = grid_windows(1000, 1000, (2, 2), 640, 640, 0.2, boundary_shift=False)
        shifted = grid_windows(1000, 1000, (2, 2), 640, 640, 0.2, boundary_shift=True)
        self.assertEqual(len(clipped), 4)
        self.assertEqual(len(shifted), 4)
        # Boundary-shifted border tiles keep full nominal span width/height.
        for x1, y1, x2, y2 in shifted:
            self.assertEqual(x2 - x1, 768)
            self.assertEqual(y2 - y1, 768)
        # Clipped tiles shrink at outer borders.
        self.assertLess(clipped[0][2] - clipped[0][0], shifted[0][2] - shifted[0][0])

        res_clipped = residual_windows(1000, 1000, (2, 2), 640, 640, 0.2, [], boundary_shift=False)
        self.assertLess(res_clipped[0][2] - res_clipped[0][0], 768)

        s_tiles = s_utils.static_grid(1000, 1000, 2, 2, 640, 0.2, boundary_shift=True)
        self.assertEqual(len(s_tiles), 4)
        for t in s_tiles:
            x1, y1, x2, y2 = t["window"]
            self.assertEqual(x2 - x1, 640)
            self.assertEqual(y2 - y1, 640)

    def test_paper_campaign_preset_and_api_execution(self):
        for name in ("paper_campaign", "paper"):
            self.assertIn(name, list_presets())
            preset = resolve_preset(name)
            self.assertEqual(preset["gnms_mode"], "super_gaussian")
            self.assertEqual(preset["grid_placement"], "boundary_shifted")
            self.assertEqual(preset["fragment_contain"], 0.0)
            self.assertTrue(preset["grid_edge_drop"])
            self.assertEqual(preset["max_targets"], 8)

        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        det = YOLF(model=MockDetectionModel(), preset="paper_campaign")
        self.assertEqual(det.gnms_mode, "super_gaussian")
        res = det.predict(img)
        self.assertIsNotNone(res)

        det_a = YOLFA(
            model=MockDetectionModel(),
            gnms_mode="super_gaussian",
            grid_placement="boundary_shifted",
            grid_edge_drop=True,
        )
        self.assertIsNotNone(det_a.predict(img))

        det_s = YOLFS(
            model=MockDetectionModel(),
            gnms_mode="inner_edge_cdf",
            grid_placement="boundary_shifted",
            grid_edge_drop=True,
        )
        self.assertIsNotNone(det_s.predict(img))


if __name__ == "__main__":
    unittest.main()
