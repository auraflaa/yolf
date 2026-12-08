# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for the full license text.

"""Regression tests for security hardening and edge-case bugfixes."""

from __future__ import annotations

import base64
import io
import os
import socket
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from yolf import YOLF, YOLFS
from yolf.common.backends import resolve_backend_plan
from yolf.common.image_loader import fetch_remote_image
from yolf.common.models import MockDetectionModel
from yolf.common.weights import verify_checkpoint_checksum
from yolf.errors import InvalidImageError
from yolf.server import SlidingWindowRateLimiter, create_app
from yolf.updater import fetch_latest_version


class TestSecurityAndBugfixes(unittest.TestCase):
    def test_ssrf_blocks_cgnat_and_ipv4_mapped(self):
        for ip in ("100.64.0.1", "100.100.100.200", "::ffff:100.64.0.1"):
            family = socket.AF_INET6 if ":" in ip else socket.AF_INET
            fake_addr = [(family, socket.SOCK_STREAM, 6, "", (ip, 80))]
            with mock.patch("socket.getaddrinfo", return_value=fake_addr):
                with self.assertRaises(InvalidImageError) as ctx:
                    fetch_remote_image("https://example.com/test.jpg")
                self.assertEqual(ctx.exception.code, "URL_HOST_NOT_ALLOWED")

    def test_metrics_unmatched_404_uses_constant_label(self):
        app = create_app(model=MockDetectionModel())
        client = app.test_client()
        for i in range(5):
            resp = client.get(f"/nonexistent-probe-{i}")
            self.assertEqual(resp.status_code, 404)
        metrics_resp = client.get("/metrics")
        self.assertEqual(metrics_resp.status_code, 200)
        body = metrics_resp.get_data(as_text=True)
        self.assertIn('endpoint="<unmatched>"', body)
        self.assertNotIn("nonexistent-probe-", body)

    def test_max_upload_bytes_zero_allows_valid_base64(self):
        app = create_app(model=MockDetectionModel(), max_upload_bytes=0)
        self.assertIsNone(app.config["MAX_CONTENT_LENGTH"])
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), color=(120, 130, 140)).save(buf, format="JPEG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        client = app.test_client()
        resp = client.post("/predict", json={"image_base64": f"data:image/jpeg;base64,{b64}"})
        self.assertEqual(resp.status_code, 200)

    def test_rate_limiter_bounds_key_count(self):
        limiter = SlidingWindowRateLimiter(limit=10, window_seconds=60.0)
        for i in range(4150):
            allowed, _ = limiter.check(f"198.51.100.{i}")
            self.assertTrue(allowed)
        self.assertLessEqual(len(limiter._events), 4096)

    def test_verify_checkpoint_checksum_uses_manifest_name_for_tmp(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "yolo26s.tmp"
            p.write_bytes(b"corrupt-weights")
            with self.assertRaises(ValueError):
                verify_checkpoint_checksum(p, manifest_name="yolo26s.pt")

    def test_predict_retain_source_image_override(self):
        det = YOLF(model=MockDetectionModel(), retain_source_image=True)
        img = np.zeros((128, 128, 3), dtype=np.uint8)
        res = det.predict(img, retain_source_image=False)
        self.assertIsNone(res._source_image)

    def test_yolfs_enable_zoom_false_disables_dynamic_crops(self):
        det = YOLFS(model=MockDetectionModel(), enable_zoom=False)
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        res = det.predict(img)
        self.assertEqual(res.zoom_crops, 0)

    def test_updater_rejects_non_https_and_non_localhost_http(self):
        with mock.patch.dict(os.environ, {"YOLF_PYPI_JSON_URL": "file:///etc/passwd"}):
            self.assertIsNone(fetch_latest_version())
        with mock.patch.dict(os.environ, {"YOLF_PYPI_JSON_URL": "http://example.com/pypi.json"}):
            self.assertIsNone(fetch_latest_version())

    def test_backends_accept_openvino_npu(self):
        plan_intel = resolve_backend_plan("model_ov", backend="openvino", device="intel:npu")
        plan_ov = resolve_backend_plan("model_ov", backend="openvino", device="openvino:npu")
        self.assertEqual(plan_intel.backend, "openvino")
        self.assertEqual(plan_ov.backend, "openvino")


if __name__ == "__main__":
    unittest.main()
