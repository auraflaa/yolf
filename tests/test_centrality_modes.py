import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import math
import unittest

from yolf.common.centrality import canonical_centrality_mode
from yolf.utils import calculate_centrality as yolf_calculate_centrality
from yolf_a.utils import calculate_centrality as yolf_a_calculate_centrality


class CentralityModesTest(unittest.TestCase):
    def test_distance_centrality_calculation(self):
        # Center of tile (320, 320), object at (220, 320)
        # Dist = 100, R_dir = 320
        # Expected = 1.0 - 100 / 320 = 220 / 320 = 0.6875
        bbox = [170, 270, 270, 370]
        tile_pos = [0, 0, 640, 640]

        c_yolf = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'distance', {})
        c_yolf_a = yolf_a_calculate_centrality(bbox, tile_pos, 0.8, 'distance', {})

        expected = 0.6875
        self.assertAlmostEqual(c_yolf, expected, places=4)
        self.assertAlmostEqual(c_yolf_a, expected, places=4)

    def test_corridor_raw_centrality_calculation(self):
        # Raw corridor uses S=1.0
        # Q = 1.0 - (d + E) / R_dir = 1.0 - (100 + 50) / 320 = 0.53125
        bbox = [170, 270, 270, 370]
        tile_pos = [0, 0, 640, 640]

        c_yolf = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'corridor_raw', {})
        c_yolf_a = yolf_a_calculate_centrality(bbox, tile_pos, 0.8, 'corridor_raw', {})

        expected = 1.0 - (100.0 + 50.0) / 320.0
        self.assertAlmostEqual(c_yolf, expected, places=4)
        self.assertAlmostEqual(c_yolf_a, expected, places=4)

    def test_corridor_centrality_calculation(self):
        # Scale-weighted corridor uses S
        # Q = 1.0 - (100 + 0.15625 * 50) / 320 = 0.6630859
        bbox = [170, 270, 270, 370]
        tile_pos = [0, 0, 640, 640]

        c_yolf = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'corridor', {})
        c_yolf_a = yolf_a_calculate_centrality(bbox, tile_pos, 0.8, 'corridor', {})

        expected = 1.0 - (100.0 + 0.15625 * 50.0) / 320.0
        self.assertAlmostEqual(c_yolf, expected, places=4)
        self.assertAlmostEqual(c_yolf_a, expected, places=4)

    def test_projection_raw_centrality_calculation(self):
        # Raw projection uses S=1.0
        # Q = C * (1.0 - lambda_pe * E / R_dir)
        bbox = [170, 270, 270, 370]
        tile_pos = [0, 0, 640, 640]

        c_yolf = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'projection_raw', {})
        c_yolf_a = yolf_a_calculate_centrality(bbox, tile_pos, 0.8, 'projection_raw', {})

        C = 1.0 - 100.0 / 320.0
        expected = C * (1.0 - 50.0 / 320.0)
        self.assertAlmostEqual(c_yolf, expected, places=4)
        self.assertAlmostEqual(c_yolf_a, expected, places=4)

    def test_projection_centrality_calculation(self):
        # Scale-weighted projection uses S
        # Q = C * (1.0 - lambda_pe * S * E / R_dir)
        bbox = [170, 270, 270, 370]
        tile_pos = [0, 0, 640, 640]

        c_yolf = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'projection', {})
        c_yolf_a = yolf_a_calculate_centrality(bbox, tile_pos, 0.8, 'projection', {})

        C = 1.0 - 100.0 / 320.0
        expected = C * (1.0 - 0.15625 * 50.0 / 320.0)
        self.assertAlmostEqual(c_yolf, expected, places=4)
        self.assertAlmostEqual(c_yolf_a, expected, places=4)

    def test_projection_negative_lambda_fallback(self):
        # If lambda_pe < 0, calculate_centrality returns float(score)
        bbox = [170, 270, 270, 370]
        tile_pos = [0, 0, 640, 640]

        c_yolf = yolf_calculate_centrality(
            bbox, tile_pos, 0.85, 'projection', {'lambda_pe': -1.0}
        )
        self.assertEqual(c_yolf, 0.85)

    def test_gaussian_centrality_calculation(self):
        # gaussian = 0.25 * (erf(dx') - erf(dx)) * (erf(dy') - erf(dy))
        # with sigma = sigma_scale * tile_dim (default sigma_scale = 0.25).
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

    def test_projection_soft_centrality_calculation(self):
        # projection_soft = Phi((r_box - d) / tau) with tau = tau_scale * R_tile
        bbox = [170, 270, 270, 370]
        tile_pos = [0, 0, 640, 640]
        a = 0.5 * (bbox[2] - bbox[0])
        b = 0.5 * (bbox[3] - bbox[1])
        r_box = math.sqrt(a * a + b * b)
        r_tile = math.sqrt((0.5 * 640.0) ** 2 + (0.5 * 640.0) ** 2)
        tau = 0.3333 * r_tile
        dist = math.sqrt((220.0 - 320.0) ** 2 + (320.0 - 320.0) ** 2)
        z = (r_box - dist) / tau
        expected = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

        c_yolf = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'projection_soft', {})
        c_yolf_a = yolf_a_calculate_centrality(bbox, tile_pos, 0.8, 'projection_soft', {})
        self.assertAlmostEqual(c_yolf, expected, places=6)
        self.assertAlmostEqual(c_yolf_a, expected, places=6)

    def test_smooth_kernels_are_strictly_monotonic(self):
        # Centered nested boxes must yield strictly increasing, distinct scores.
        tile_pos = [0, 0, 1000, 1000]
        boxes = [
            [450, 450, 550, 550],
            [350, 350, 650, 650],
            [200, 200, 800, 800],
        ]
        for mode in ('gaussian', 'projection_soft'):
            scores = [
                yolf_calculate_centrality(b, tile_pos, 0.8, mode, {})
                for b in boxes
            ]
            self.assertTrue(all(0.0 < s < 1.0 for s in scores), f"{mode}: {scores}")
            self.assertTrue(scores[0] < scores[1] < scores[2], f"{mode}: {scores}")

    def test_kernel_hyperparameter_overrides(self):
        bbox = [170, 270, 270, 370]
        tile_pos = [0, 0, 640, 640]

        c_default = yolf_calculate_centrality(bbox, tile_pos, 0.8, 'gaussian', {})
        c_scaled = yolf_calculate_centrality(
            bbox, tile_pos, 0.8, 'gaussian', {'sigma_scale': 0.5}
        )
        self.assertNotAlmostEqual(c_default, c_scaled, places=6)

        p_default = yolf_calculate_centrality(
            bbox, tile_pos, 0.8, 'projection_soft', {}
        )
        p_scaled = yolf_calculate_centrality(
            bbox, tile_pos, 0.8, 'projection_soft', {'tau_scale': 0.1}
        )
        self.assertNotAlmostEqual(p_default, p_scaled, places=6)

    def test_friendly_mode_aliases(self):
        self.assertEqual(canonical_centrality_mode('centrality'), 'gaussian')
        self.assertEqual(canonical_centrality_mode('co'), 'corridor')
        self.assertEqual(canonical_centrality_mode('pe'), 'projection')
        self.assertEqual(canonical_centrality_mode('original'), 'distance')
        self.assertEqual(canonical_centrality_mode('base'), 'distance')

    def test_legacy_versioned_mode_aliases(self):
        aliases = {
            'co_v1': 'corridor_raw',
            'co_v2': 'corridor',
            'co_v4': 'gaussian',
            'pe_v1': 'projection_raw',
            'pe_v2': 'projection',
            'pe_v4': 'projection_soft',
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


if __name__ == "__main__":
    unittest.main()
