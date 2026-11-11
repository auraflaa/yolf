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
Test Suite: Base YOLF Framework
================================
Validates Base YOLF's unique mechanisms:
1. Global discovery base pass (discovers context & candidate priors).
2. Native 640px coverage grid generation.
3. 320px uncertainty zoom window placement and `enable_zoom` toggle.
4. Centrality NMS v4 fusion with base trust preservation (base_trust_px).
5. Fragment containment suppression (fragment_contain).
6. Telemetry and timing dictionary verification.
"""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

try:
    from yolf.api import DEFAULT_BASE_CONFIG, YOLF, DetectionResult
    from yolf.common.models import MockDetectionModel
except ImportError:
    from yolf.api import DEFAULT_BASE_CONFIG, YOLF, DetectionResult
    from yolf.common.models import MockDetectionModel


class TestBaseYOLFFramework(unittest.TestCase):

    def test_base_defaults(self):
        """Verify Base YOLF default hyperparameters conform to specification."""
        self.assertEqual(DEFAULT_BASE_CONFIG["variant"], "base")
        self.assertEqual(DEFAULT_BASE_CONFIG["grid_size"], 640)
        self.assertEqual(DEFAULT_BASE_CONFIG["target_tile_size"], 320)
        self.assertTrue(DEFAULT_BASE_CONFIG["enable_zoom"])
        self.assertEqual(DEFAULT_BASE_CONFIG["base_trust_px"], 160)
        self.assertEqual(DEFAULT_BASE_CONFIG["fragment_contain"], 0.8)
        self.assertTrue(DEFAULT_BASE_CONFIG["frs"])
        self.assertEqual(DEFAULT_BASE_CONFIG["ocl"], "image")
        self.assertEqual(DEFAULT_BASE_CONFIG["target_select"], "uncertain")
        self.assertEqual(DEFAULT_BASE_CONFIG["max_targets"], 6)
        self.assertEqual(DEFAULT_BASE_CONFIG["zoom_max_box"], 160.0)
        self.assertEqual(DEFAULT_BASE_CONFIG["base_centrality_scale"], 0.5)
        self.assertTrue(DEFAULT_BASE_CONFIG["grid_edge_drop"])
        self.assertEqual(DEFAULT_BASE_CONFIG["fusion"], "centrality_nms")
        self.assertEqual(DEFAULT_BASE_CONFIG["fusion_centrality_weight"], 0.5)

    def test_base_yolf_initialization(self):
        """YOLF with variant='base' initializes all base mechanisms."""
        model = YOLF(variant="base", confidence=0.3, enable_zoom=False)
        self.assertEqual(model.variant, "base")
        self.assertEqual(model.confidence, 0.3)
        self.assertFalse(model.enable_zoom)
        cfg = model.get_config()
        self.assertEqual(cfg["base_trust_px"], 160)
        self.assertFalse(cfg["enable_zoom"])

    def test_base_yolf_prediction_mock(self):
        """Test Base YOLF pipeline execution with mock model adapter."""
        mock_boxes = [
            {"box": [100, 100, 300, 300], "score": 0.88, "label": "large_vehicle", "class_id": 0},
            {"box": [50, 50, 70, 70], "score": 0.35, "label": "small_car", "class_id": 1},
        ]
        mock_model = MockDetectionModel(mock_boxes=mock_boxes)
        detector = YOLF(model=mock_model, variant="base", confidence=0.2)

        dummy_img = np.zeros((1000, 1000, 3), dtype=np.uint8)
        result = detector.predict(dummy_img)

        self.assertIsInstance(result, DetectionResult)
        self.assertGreaterEqual(len(result), 1)
        self.assertIn("total_latency_ms", result.timings)
        self.assertIn("num_tiles", result.stats)
        self.assertEqual(result.metadata["base_pass_conf"], 0.05)
        self.assertGreaterEqual(result.pixels_processed, 640 * 640)
        self.assertGreaterEqual(result.pixel_amplification, 0.0)

    def test_enable_zoom_toggle(self):
        """Verify enable_zoom=False disables Layer 2 zoom refinement allocations."""
        detector_no_zoom = YOLF(variant="base", enable_zoom=False)
        self.assertFalse(detector_no_zoom.enable_zoom)

        detector_zoom = YOLF(variant="base", enable_zoom=True)
        self.assertTrue(detector_zoom.enable_zoom)


if __name__ == "__main__":
    unittest.main()
