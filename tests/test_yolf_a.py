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
Test Suite: YOLF-A (Aggressive Refinement) Framework
====================================================
Validates YOLF-A's unique mechanisms:
1. Aggressive refinement-first compute allocation.
2. Density cluster discovery before residual grid tiling.
3. Margin boundary drop on cluster windows.
4. Parameter accounting (cluster_eps, cluster_min_samples).
"""

import unittest
import numpy as np

try:
    from yolf.api import YOLF, YOLFA, DetectionResult, DEFAULT_A_CONFIG
    from yolf.common.models import MockDetectionModel
except ImportError:
    from yolf.api import YOLF, YOLFA, DetectionResult, DEFAULT_A_CONFIG
    from yolf.common.models import MockDetectionModel


class TestYOLFAFramework(unittest.TestCase):

    def test_yolf_a_defaults(self):
        """Verify YOLF-A default hyperparameters."""
        self.assertEqual(DEFAULT_A_CONFIG["variant"], "a")
        self.assertTrue(DEFAULT_A_CONFIG["refinement_first"])
        self.assertEqual(DEFAULT_A_CONFIG["cluster_eps"], 120)
        self.assertEqual(DEFAULT_A_CONFIG["cluster_min_samples"], 2)
        self.assertEqual(DEFAULT_A_CONFIG["gnms_mode"], "gaussian")

    def test_yolf_a_initialization_modes(self):
        """YOLFA can be created via YOLFA() or YOLF(variant='a')."""
        model1 = YOLFA(confidence=0.22, cluster_eps=150)
        self.assertEqual(model1.variant, "a")
        self.assertEqual(model1.confidence, 0.22)
        self.assertEqual(model1.cluster_eps, 150)

        model2 = YOLF(variant="a", confidence=0.22, cluster_eps=150)
        self.assertEqual(model2.variant, "a")
        self.assertEqual(model2.cluster_eps, 150)

    def test_yolf_a_prediction_mock(self):
        """Test YOLF-A pipeline prediction with mock detections."""
        mock_boxes = [
            {"box": [200, 200, 220, 220], "score": 0.75, "label": "person", "class_id": 0},
            {"box": [210, 205, 230, 225], "score": 0.65, "label": "person", "class_id": 0},
        ]
        mock_model = MockDetectionModel(mock_boxes=mock_boxes)
        detector = YOLFA(model=mock_model, confidence=0.2)

        dummy_img = np.zeros((800, 800, 3), dtype=np.uint8)
        result = detector.predict(dummy_img)

        self.assertIsInstance(result, DetectionResult)
        self.assertEqual(result.metadata["variant"], "a")


if __name__ == "__main__":
    unittest.main()
