import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import math
import unittest
import numpy as np
from src.yolf.utils import calculate_centrality as yolf_calculate_centrality
from src.yolf_a.utils import calculate_centrality as yolf_a_calculate_centrality


class CentralityModesTest(unittest.TestCase):
    def test_original_centrality_calculation(self):
        # Center of tile (320, 320), object at (220, 320)
        # Dist = 100, R_dir = 320
        # Expected = 1.0 - 100 / 320 = 220 / 320 = 0.6875
        bbox = [170, 270, 270, 370] # center (220, 320), w=100, h=100
        tile_pos = [0, 0, 640, 640]
        
        c_yolf = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'original', {})
        c_yolf_a = yolf_a_calculate_centrality(bbox, tile_pos, 0.8, 'original', {})
        
        expected = 0.6875
        self.assertAlmostEqual(c_yolf, expected, places=4)
        self.assertAlmostEqual(c_yolf_a, expected, places=4)


    def test_base_centrality_calculation(self):
        # Base centrality uses R_dir:
        # Dist = 100, R_dir = 320
        # Expected = 1.0 - 100 / 320 = 220 / 320 = 0.6875
        bbox = [170, 270, 270, 370]
        tile_pos = [0, 0, 640, 640]
        
        c_yolf = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'base', {})
        c_yolf_a = yolf_a_calculate_centrality(bbox, tile_pos, 0.8, 'base', {})
        
        expected = 0.6875
        self.assertAlmostEqual(c_yolf, expected, places=4)
        self.assertAlmostEqual(c_yolf_a, expected, places=4)

    def test_co_v1_centrality_calculation(self):
        # CO-v1 (uses S=1.0)
        # Q_CO = 1.0 - (d + E) / R_dir = 1.0 - (100 + 50) / 320 = 1.0 - 150 / 320 = 0.53125
        bbox = [170, 270, 270, 370]
        tile_pos = [0, 0, 640, 640]
        
        c_yolf = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'co_v1', {})
        c_yolf_a = yolf_a_calculate_centrality(bbox, tile_pos, 0.8, 'co', {}) # co maps to co_v1
        
        expected = 1.0 - (100.0 + 50.0) / 320.0
        self.assertAlmostEqual(c_yolf, expected, places=4)
        self.assertAlmostEqual(c_yolf_a, expected, places=4)

    def test_co_v2_centrality_calculation(self):
        # CO-v2 (uses S)
        # Q_CO = 1.0 - (100 + 0.15625 * 50) / 320 = 0.6630859
        bbox = [170, 270, 270, 370]
        tile_pos = [0, 0, 640, 640]
        
        c_yolf = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'co_v2', {})
        c_yolf_a = yolf_a_calculate_centrality(bbox, tile_pos, 0.8, 'co_v2', {})
        
        expected = 1.0 - (100.0 + 0.15625 * 50.0) / 320.0
        self.assertAlmostEqual(c_yolf, expected, places=4)
        self.assertAlmostEqual(c_yolf_a, expected, places=4)

    def test_pe_v1_centrality_calculation(self):
        # PE-v1 (uses S=1.0)
        # Q_PE = C * (1.0 - lambda_pe * E / R_dir) = 0.6875 * (1.0 - 1.0 * 50 / 320) = 0.6875 * 270 / 320 = 0.580078
        bbox = [170, 270, 270, 370]
        tile_pos = [0, 0, 640, 640]
        
        c_yolf = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'pe_v1', {})
        c_yolf_a = yolf_a_calculate_centrality(bbox, tile_pos, 0.8, 'pe', {}) # pe maps to pe_v1
        
        C = 1.0 - 100.0 / 320.0
        expected = C * (1.0 - 50.0 / 320.0)
        self.assertAlmostEqual(c_yolf, expected, places=4)
        self.assertAlmostEqual(c_yolf_a, expected, places=4)

    def test_pe_v2_centrality_calculation(self):
        # PE-v2 (uses S)
        # Q_PE = C * (1.0 - lambda_pe * S * E / R_dir) = 0.6875 * (1.0 - 0.15625 * 50 / 320) = 0.6707153
        bbox = [170, 270, 270, 370]
        tile_pos = [0, 0, 640, 640]
        
        c_yolf = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'pe_v2', {})
        c_yolf_a = yolf_a_calculate_centrality(bbox, tile_pos, 0.8, 'pe_v2', {})
        
        C = 1.0 - 100.0 / 320.0
        expected = C * (1.0 - 0.15625 * 50.0 / 320.0)
        self.assertAlmostEqual(c_yolf, expected, places=4)
        self.assertAlmostEqual(c_yolf_a, expected, places=4)

    def test_pe_negative_lambda_fallback(self):
        # If lambda_pe < 0, calculate_centrality should return float(score)
        bbox = [170, 270, 270, 370]
        tile_pos = [0, 0, 640, 640]
        
        c_yolf = yolf_calculate_centrality(bbox, tile_pos, 0.85, 'pe_v2', {'lambda_pe': -1.0})
        self.assertEqual(c_yolf, 0.85)

    def test_co_v4_centrality_calculation(self):
        # co_v4 = 0.25 * (erf(dx') - erf(dx)) * (erf(dy') - erf(dy)) with
        # sigma = sigma_scale * tile_dim (default sigma_scale = 0.25).
        bbox = [170, 270, 270, 370]  # center (220, 320), w=100, h=100
        tile_pos = [0, 0, 640, 640]
        cx, cy = 320.0, 320.0
        sigma_x = sigma_y = 0.25 * 640.0
        sx = math.sqrt(2.0) * sigma_x
        sy = math.sqrt(2.0) * sigma_y
        delta_x = math.erf((bbox[2] - cx) / sx) - math.erf((bbox[0] - cx) / sx)
        delta_y = math.erf((bbox[3] - cy) / sy) - math.erf((bbox[1] - cy) / sy)
        expected = 0.25 * delta_x * delta_y

        c_yolf = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'co_v4', {})
        c_yolf_a = yolf_a_calculate_centrality(bbox, tile_pos, 0.8, 'co_v4', {})
        self.assertAlmostEqual(c_yolf, expected, places=6)
        self.assertAlmostEqual(c_yolf_a, expected, places=6)

    def test_pe_v4_centrality_calculation(self):
        # pe_v4 = Phi((r_box - d) / tau) with tau = tau_scale * R_tile
        # (default tau_scale = 0.3333).
        bbox = [170, 270, 270, 370]  # center (220, 320), w=100, h=100
        tile_pos = [0, 0, 640, 640]
        a = 0.5 * (bbox[2] - bbox[0])
        b = 0.5 * (bbox[3] - bbox[1])
        r_box = math.sqrt(a * a + b * b)
        r_tile = math.sqrt((0.5 * 640.0) ** 2 + (0.5 * 640.0) ** 2)
        tau = 0.3333 * r_tile
        dist = math.sqrt((220.0 - 320.0) ** 2 + (320.0 - 320.0) ** 2)
        z = (r_box - dist) / tau
        expected = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

        c_yolf = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'pe_v4', {})
        c_yolf_a = yolf_a_calculate_centrality(bbox, tile_pos, 0.8, 'pe_v4', {})
        self.assertAlmostEqual(c_yolf, expected, places=6)
        self.assertAlmostEqual(c_yolf_a, expected, places=6)

    def test_v4_strict_monotonicity_no_plateau(self):
        # Centered nested boxes must yield strictly increasing, distinct scores
        # in (0, 1) — the key property that removes v3's clamp plateau.
        tile_pos = [0, 0, 1000, 1000]
        boxes = [
            [450, 450, 550, 550],   # 100x100
            [350, 350, 650, 650],   # 300x300
            [200, 200, 800, 800],   # 600x600
        ]
        for mode in ('co_v4', 'pe_v4'):
            scores = [yolf_calculate_centrality(b, tile_pos, 0.8, mode, {}) for b in boxes]
            self.assertTrue(all(0.0 < s < 1.0 for s in scores), f"{mode}: {scores}")
            self.assertTrue(scores[0] < scores[1] < scores[2], f"{mode}: {scores}")

    def test_v4_hyperparameter_overrides(self):
        bbox = [170, 270, 270, 370]
        tile_pos = [0, 0, 640, 640]

        # Larger sigma_scale spreads the tile kernel -> less mass inside the box.
        c_default = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'co_v4', {})
        c_scaled = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'co_v4', {'sigma_scale': 0.5})
        self.assertNotAlmostEqual(c_default, c_scaled, places=6)

        # Smaller tau_scale sharpens the sigmoid -> different score.
        p_default = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'pe_v4', {})
        p_scaled = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'pe_v4', {'tau_scale': 0.1})
        self.assertNotAlmostEqual(p_default, p_scaled, places=6)


if __name__ == "__main__":
    unittest.main()
