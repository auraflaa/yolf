# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

"""Unit tests for the YOLF REST server.

Covers the public endpoints, hyperparameter precedence, canonical/alias
handling, authentication, rate limiting, request-size caps, SSRF/path guards,
Prometheus metrics, and structured domain-error statuses.
"""

import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from yolf.common.models import MockDetectionModel
from yolf.errors import ConfigurationError, InvalidImageError
from yolf.server import _decode_base64_image, create_app, resolve_model_path


def _jpeg_bytes(width: int = 320, height: int = 320) -> bytes:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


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

    def test_server_requires_model(self):
        """The server refuses to start without an explicit checkpoint."""
        with patch.dict(os.environ, {"YOLF_MODEL": ""}):
            with self.assertRaises(ConfigurationError) as ctx:
                create_app(variant="base", device="cpu")
        self.assertEqual(ctx.exception.code, "MODEL_REQUIRED")

    def test_root_index(self):
        """GET / returns server metadata, security posture, and endpoints."""
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("name", data)
        self.assertEqual(data["variant"], "base")
        self.assertIn("server_defaults", data)
        self.assertIn("security", data)
        self.assertFalse(data["security"]["authentication"])
        self.assertIn("metrics", data["endpoints"])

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
        self.assertEqual(data["backend"], "mock")
        self.assertIsNone(data["provider"])

    def test_info_analytics_tracks_requests_without_history(self):
        """Server analytics stay cumulative even when per-run history is disabled."""
        payload = {
            "image_base64": base64.b64encode(_jpeg_bytes()).decode("ascii"),
            "enable_zoom": False,
        }
        self.client.post("/predict", json=payload)
        data = self.client.get("/info").get_json()
        self.assertGreaterEqual(data["server_analytics"]["total_images"], 1)
        self.assertGreaterEqual(data["server_analytics"]["total_detections"], 1)

    def test_metrics_endpoint(self):
        """GET /metrics exposes Prometheus text-format counters."""
        resp = self.client.get("/metrics")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/plain", resp.content_type)
        body = resp.get_data(as_text=True)
        self.assertIn("yolf_server_info", body)
        self.assertIn("yolf_server_uptime_seconds", body)
        self.assertIn("yolf_inference_requests_total 0", body)

        # A successful inference increments the counters.
        payload = {
            "image_base64": base64.b64encode(_jpeg_bytes()).decode("ascii"),
            "enable_zoom": False,
        }
        self.client.post("/predict", json=payload)
        body = self.client.get("/metrics").get_data(as_text=True)
        self.assertIn("yolf_inference_requests_total 1", body)
        self.assertIn("yolf_inference_latency_seconds_count 1", body)

    def test_predict_multipart_upload(self):
        """POST /predict with multipart file upload returns detections and analytics."""
        img_bytes = _jpeg_bytes(640, 640)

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
        self.assertIn("schema_version", res)
        self.assertIn("bounding_boxes", res)
        self.assertIn("analytics", res)
        self.assertIn("count", res["analytics"])
        self.assertIn("timings", res)
        self.assertIn("stats", res)
        self.assertGreaterEqual(res["total_detections"], 1)
        self.assertIn("box", res["bounding_boxes"][0])
        self.assertIn("bbox", res["bounding_boxes"][0])
        self.assertFalse(res["effective_parameters"]["enable_zoom"])

    def test_predict_json_base64(self):
        """POST /predict with JSON Base64 encoded payload."""
        b64_str = base64.b64encode(_jpeg_bytes(500, 500)).decode("utf-8")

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

    def test_predict_data_url(self):
        """JSON data-URL base64 payloads are accepted."""
        raw = _jpeg_bytes(320, 320)
        payload = {
            "image_base64": "data:image/jpeg;base64,"
            + base64.b64encode(raw).decode("ascii"),
            "enable_zoom": False,
        }
        resp = self.client.post("/predict", json=payload)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["status"], "success")

    def test_base64_byte_cap_is_enforced_before_decode(self):
        with self.assertRaises(InvalidImageError) as ctx:
            _decode_base64_image(
                "A" * 100, max_pixels=100, max_bytes=10
            )
        self.assertEqual(ctx.exception.code, "IMAGE_TOO_LARGE")

    def test_malformed_data_url_is_rejected(self):
        resp = self.client.post(
            "/predict", json={"image_base64": "data:text/plain,hello"}
        )
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(
            resp.get_json()["error"]["code"], "BASE64_DECODE_FAILED"
        )

    def test_predict_raw_binary_image(self):
        """POST /predict with raw image bytes in HTTP request body."""
        resp = self.client.post(
            "/predict?confidence=0.3",
            data=_jpeg_bytes(400, 400),
            content_type="image/png",
        )
        self.assertEqual(resp.status_code, 200)
        res = resp.get_json()
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["effective_parameters"]["confidence"], 0.3)

    def test_hyperparameter_override_precedence(self):
        """
        Request-level parameters strictly override server baseline defaults.
        Server was initialized with confidence=0.35 and grid_size=800.
        """
        resp = self.client.post(
            "/predict",
            data={
                "file": (io.BytesIO(_jpeg_bytes(640, 640)), "test.jpg"),
                "confidence": "0.15",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        eff_params = resp.get_json()["effective_parameters"]
        self.assertEqual(eff_params["confidence"], 0.15)
        self.assertEqual(eff_params["grid_size"], 800)

    def test_threshold_alias_maps_to_iou_threshold(self):
        """A request-level historical 'threshold' overrides server iou_threshold."""
        app = create_app(
            variant="base",
            model=self.mock_model,
            device="cpu",
            iou_threshold=0.4,
            enable_zoom=False,
        )
        client = app.test_client()
        resp = client.post(
            "/predict?threshold=0.7&zoom_size=512",
            data=_jpeg_bytes(400, 400),
            content_type="image/jpeg",
        )
        self.assertEqual(resp.status_code, 200)
        eff = resp.get_json()["effective_parameters"]
        self.assertEqual(eff["iou_threshold"], 0.7)
        self.assertNotIn("threshold", eff)
        self.assertEqual(eff["target_tile_size"], 512)
        self.assertNotIn("zoom_size", eff)

    def test_endpoint_variant_aliases(self):
        """Endpoint aliases (/predict_yolf_s, /predict_yolf_a) force their variant."""
        resp = self.client.post(
            "/predict_yolf_s",
            data=_jpeg_bytes(400, 400),
            content_type="image/jpeg",
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["variant"], "s")

    def test_weights_dir_resolution(self):
        """Verify model weights directory resolution via YOLF_WEIGHTS_DIR."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            weight_file = os.path.join(tmp_dir, "custom_weights.pt")
            with open(weight_file, "w", encoding="utf-8") as f:
                f.write("mock_weight")

            os.environ["YOLF_WEIGHTS_DIR"] = tmp_dir
            try:
                resolved = resolve_model_path("custom_weights.pt")
                self.assertEqual(
                    os.path.realpath(resolved), os.path.realpath(weight_file)
                )
            finally:
                os.environ.pop("YOLF_WEIGHTS_DIR", None)

    # ------------------------------------------------------------------
    # Security and error-status coverage
    # ------------------------------------------------------------------
    def test_authentication_required_when_configured(self):
        app = create_app(
            variant="base",
            model=self.mock_model,
            device="cpu",
            api_key="s3cret-token",
        )
        client = app.test_client()

        self.assertEqual(client.get("/health").status_code, 200)

        denied = client.get("/info")
        self.assertEqual(denied.status_code, 401)
        self.assertEqual(denied.get_json()["error"]["code"], "UNAUTHORIZED")
        self.assertIn("Bearer", denied.headers.get("WWW-Authenticate", ""))

        allowed = client.get(
            "/info", headers={"Authorization": "Bearer s3cret-token"}
        )
        self.assertEqual(allowed.status_code, 200)

        allowed_key = client.get(
            "/metrics", headers={"X-API-Key": "s3cret-token"}
        )
        self.assertEqual(allowed_key.status_code, 200)

        wrong = client.get("/info", headers={"Authorization": "Bearer nope"})
        self.assertEqual(wrong.status_code, 401)

        metrics_denied = client.get("/metrics")
        self.assertEqual(metrics_denied.status_code, 401)

    def test_rate_limit_returns_429(self):
        app = create_app(
            variant="base",
            model=self.mock_model,
            device="cpu",
            rate_limit=2,
        )
        client = app.test_client()
        self.assertEqual(client.get("/info").status_code, 200)
        self.assertEqual(client.get("/info").status_code, 200)
        limited = client.get("/info")
        self.assertEqual(limited.status_code, 429)
        self.assertEqual(limited.get_json()["error"]["code"], "RATE_LIMIT_EXCEEDED")
        self.assertIn("Retry-After", limited.headers)
        # Health probes are always exempt.
        self.assertEqual(client.get("/health").status_code, 200)

    def test_payload_size_cap_returns_413(self):
        app = create_app(
            variant="base",
            model=self.mock_model,
            device="cpu",
            max_upload_bytes=1024,
        )
        client = app.test_client()
        resp = client.post(
            "/predict",
            data=b"x" * 4096,
            content_type="application/octet-stream",
        )
        self.assertEqual(resp.status_code, 413)
        self.assertEqual(resp.get_json()["error"]["code"], "PAYLOAD_TOO_LARGE")

    def test_decoded_pixel_cap_returns_413(self):
        app = create_app(
            variant="base",
            model=self.mock_model,
            device="cpu",
            max_image_pixels=100,
        )
        client = app.test_client()
        resp = client.post(
            "/predict",
            data=_jpeg_bytes(320, 320),
            content_type="image/jpeg",
        )
        self.assertEqual(resp.status_code, 413)
        self.assertEqual(resp.get_json()["error"]["code"], "IMAGE_TOO_LARGE")

    def test_remote_image_urls_disabled_by_default(self):
        resp = self.client.post(
            "/predict", json={"image_url": "https://example.com/a.jpg"}
        )
        self.assertEqual(resp.status_code, 403)
        self.assertEqual(
            resp.get_json()["error"]["code"], "REMOTE_IMAGES_DISABLED"
        )

    def test_local_paths_disabled_by_default(self):
        resp = self.client.post(
            "/predict", json={"image_path": "C:\\secret\\image.jpg"}
        )
        self.assertEqual(resp.status_code, 403)
        self.assertEqual(resp.get_json()["error"]["code"], "LOCAL_PATHS_DISABLED")

    def test_private_remote_url_blocked(self):
        app = create_app(
            variant="base",
            model=self.mock_model,
            device="cpu",
            allow_remote_images=True,
        )
        client = app.test_client()
        for url in (
            "http://127.0.0.1/a.jpg",
            "http://localhost/a.jpg",
            "http://169.254.169.254/latest/meta-data",
            "http://[::1]/a.jpg",
            "file:///etc/passwd",
        ):
            resp = client.post("/predict", json={"image_url": url})
            self.assertEqual(resp.status_code, 403, msg=url)
            self.assertEqual(
                resp.get_json()["error"]["code"],
                "URL_HOST_NOT_ALLOWED"
                if url.startswith("http")
                else "URL_SCHEME_NOT_ALLOWED",
                msg=url,
            )

    def test_local_path_input_dir_confinement(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            app = create_app(
                variant="base",
                model=self.mock_model,
                device="cpu",
                allow_local_paths=True,
                input_dir=tmp_dir,
            )
            client = app.test_client()
            outside = os.path.join(os.path.dirname(tmp_dir), "outside.jpg")
            resp = client.post("/predict", json={"image_path": outside})
            self.assertEqual(resp.status_code, 403)
            self.assertEqual(
                resp.get_json()["error"]["code"],
                "LOCAL_PATH_OUTSIDE_INPUT_DIR",
            )

    def test_invalid_parameter_returns_400(self):
        resp = self.client.post(
            "/predict?confidence=2.5",
            data=_jpeg_bytes(320, 320),
            content_type="image/jpeg",
        )
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["error"]["code"], "INVALID_CONFIDENCE")

    def test_missing_image_returns_400(self):
        resp = self.client.post("/predict", json={})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["error"]["code"], "NO_IMAGE_PROVIDED")

    def test_malformed_json_returns_400(self):
        resp = self.client.post(
            "/predict", data="{not json", content_type="application/json"
        )
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["error"]["code"], "INVALID_JSON")

    def test_method_not_allowed_returns_structured_json(self):
        resp = self.client.get("/predict")
        self.assertEqual(resp.status_code, 405)
        self.assertEqual(resp.get_json()["error"]["code"], "METHOD_NOT_ALLOWED")

    def test_concurrent_predict_requests_serialized_cleanly(self):
        app = create_app(variant="base", model=self.mock_model, device="cpu")
        payload = _jpeg_bytes(320, 320)

        def _send(_idx: int):
            client = app.test_client()
            resp = client.post("/predict", data=payload, content_type="image/jpeg")
            return resp.status_code, resp.get_json()

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_send, range(8)))

        for status_code, body in results:
            self.assertEqual(status_code, 200)
            self.assertIn("bounding_boxes", body)
            self.assertEqual(body["total_detections"], 2)

        info_resp = app.test_client().get("/info")
        self.assertEqual(info_resp.status_code, 200)
        info_body = info_resp.get_json()
        self.assertEqual(info_body["server_analytics"]["total_images"], 8)


if __name__ == "__main__":
    unittest.main()
