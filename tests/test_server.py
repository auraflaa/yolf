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
Unit Tests for YOLF Server (Modalities 2 & 3: Container & Host Endpoint)
=======================================================================
Verifies HTTP REST API endpoints (/health, /info, /predict) for:
  - JSON payloads (Base64, local paths)
  - Multipart form-data image uploads
  - Raw binary image bytes in request body
  - Volume weights path resolution
  - Hyperparameter override hierarchy & precedence
"""

import os
import io
import json
import unittest
import numpy as np
import cv2

try:
    from yolf.server import create_app, resolve_model_path
    from common.models import MockDetectionModel
except ImportError:
    from src.yolf.server import create_app, resolve_model_path
    from src.common.models import MockDetectionModel


class TestYOLFServerEndpoints(unittest.TestCase):
    """Test suite for YOLF HTTP REST endpoints."""

    def setUp(self):
        self.mock_boxes = [
            {"box": [100, 100, 250, 250], "score": 0.90, "label": "aircraft", "class_id": 0},
            {"box": [40, 40, 60, 60], "score": 0.40, "label": "vehicle", "class_id": 1},
        ]
        self.mock_model = MockDetectionModel(mock_boxes=self.mock_boxes)
        # Create test server application with server baseline defaults
        self.app = create_app(
            variant="base",
            model=self.mock_model,
            device="cpu",
            confidence=0.35,
            grid_size=800,
            enable_zoom=True,
        )
        self.client = self.app.test_client()

    def test_root_index(self):
        """GET / returns server metadata and available endpoints."""
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("name", data)
        self.assertEqual(data["variant"], "base")
        self.assertIn("server_defaults", data)
        self.assertIn("endpoints", data)

    def test_health_probe(self):
        """GET /health probe returns 200 healthy status."""
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["variant"], "base")
        self.assertIn("version", data)

    def test_info_diagnostics(self):
        """GET /info returns configuration, hardware diagnostics, and server_analytics."""
        resp = self.client.get("/info")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["variant"], "base")
        self.assertIn("config", data)
        self.assertIn("server_defaults", data)
        self.assertIn("device_info", data)
        self.assertIn("server_analytics", data)

    def test_predict_multipart_upload(self):
        """POST /predict with multipart file upload returns detections and numeric analytics."""
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        _, img_encoded = cv2.imencode(".jpg", img)
        img_bytes = img_encoded.tobytes()

        data = {
            "file": (io.BytesIO(img_bytes), "test_aerial.jpg"),
            "confidence": "0.25",
            "enable_zoom": "false",
        }
        resp = self.client.post(
            "/predict",
            data=data,
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        res = resp.get_json()
        self.assertEqual(res["status"], "success")
        self.assertIn("bounding_boxes", res)
        self.assertIn("analytics", res)
        self.assertIn("count", res["analytics"])
        self.assertIn("timings", res)
        self.assertIn("stats", res)
        self.assertGreaterEqual(res["total_detections"], 1)

    def test_predict_json_base64(self):
        """POST /predict with JSON Base64 encoded payload."""
        import base64
        img = np.zeros((500, 500, 3), dtype=np.uint8)
        _, img_encoded = cv2.imencode(".jpg", img)
        b64_str = base64.b64encode(img_encoded.tobytes()).decode("utf-8")

        payload = {
            "image_base64": b64_str,
            "confidence": 0.2,
            "enable_zoom": False,
        }
        resp = self.client.post(
            "/predict",
            data=json.dumps(payload),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        res = resp.get_json()
        self.assertEqual(res["status"], "success")
        self.assertIn("analytics", res)
        self.assertGreaterEqual(res["total_detections"], 1)

    def test_predict_raw_binary_image(self):
        """POST /predict with raw image bytes in HTTP request body."""
        img = np.zeros((400, 400, 3), dtype=np.uint8)
        _, img_encoded = cv2.imencode(".png", img)
        raw_bytes = img_encoded.tobytes()

        resp = self.client.post(
            "/predict?confidence=0.3",
            data=raw_bytes,
            content_type="image/png",
        )
        self.assertEqual(resp.status_code, 200)
        res = resp.get_json()
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["effective_parameters"]["confidence"], 0.3)

    def test_hyperparameter_override_precedence(self):
        """
        Verify that request-level parameters strictly override server baseline defaults.
        Server was initialized with: confidence=0.35, grid_size=800.
        Request specifies: confidence=0.15.
        Effective parameters should have: confidence=0.15 (overridden) and grid_size=800 (inherited).
        """
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        _, img_encoded = cv2.imencode(".jpg", img)
        raw_bytes = img_encoded.tobytes()

        payload = {
            "confidence": 0.15,  # Request override
        }
        resp = self.client.post(
            "/predict",
            data={
                "file": (io.BytesIO(raw_bytes), "test.jpg"),
                "confidence": "0.15",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        res = resp.get_json()
        eff_params = res["effective_parameters"]
        self.assertEqual(eff_params["confidence"], 0.15)
        self.assertEqual(eff_params["grid_size"], 800)  # Preserved from server startup defaults

    def test_endpoint_variant_aliases(self):
        """Endpoint aliases (/predict_yolf_s, /predict_yolf_a) automatically set variant."""
        img = np.zeros((400, 400, 3), dtype=np.uint8)
        _, img_encoded = cv2.imencode(".jpg", img)
        raw_bytes = img_encoded.tobytes()

        resp = self.client.post(
            "/predict_yolf_s",
            data=raw_bytes,
            content_type="image/jpeg",
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["variant"], "s")

    def test_weights_dir_resolution(self):
        """Verify model weights directory resolution via YOLF_WEIGHTS_DIR."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmp_dir:
            weight_file = os.path.join(tmp_dir, "custom_weights.pt")
            with open(weight_file, "w") as f:
                f.write("mock_weight")

            os.environ["YOLF_WEIGHTS_DIR"] = tmp_dir
            resolved = resolve_model_path("custom_weights.pt")
            self.assertEqual(os.path.realpath(resolved), os.path.realpath(weight_file))


if __name__ == "__main__":
    unittest.main()
