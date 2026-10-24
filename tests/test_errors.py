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
Test Suite: Error Handling & Failure Responses
==============================================
Tests domain exceptions, input validation, structured JSON problem responses,
and CLI error code handling.
"""

import io
import sys
import unittest
import numpy as np
from unittest.mock import patch, MagicMock

try:
    from common.exceptions import (
        YOLFError,
        InvalidImageError,
        ConfigurationError,
        ModelNotFoundError,
        ModelLoadError,
        InferenceError,
        HardwareDeviceError,
        ServerRuntimeError,
    )
    from common.image_loader import load_image
    from common.models import MockDetectionModel
    from yolf.api import YOLF, detect
    from yolf.server import create_app
    from yolf.cli import main as cli_main
except ImportError:
    from src.common.exceptions import (
        YOLFError,
        InvalidImageError,
        ConfigurationError,
        ModelNotFoundError,
        ModelLoadError,
        InferenceError,
        HardwareDeviceError,
        ServerRuntimeError,
    )
    from src.common.image_loader import load_image
    from src.common.models import MockDetectionModel
    from src.yolf.api import YOLF, detect
    from src.yolf.server import create_app
    from src.yolf.cli import main as cli_main


class TestErrorHandling(unittest.TestCase):
    """Verify exception hierarchy, RFC problem responses, and parameter validation."""

    def test_yolf_error_to_dict_structure(self):
        """YOLFError formats standard problem details with code, details, and remediation."""
        err = YOLFError(
            message="Test error occurred.",
            code="TEST_ERROR_CODE",
            details={"field": "test_val"},
            remediation="Fix the field value.",
            status_code=400,
        )
        data = err.to_dict()
        self.assertEqual(data["status"], "error")
        self.assertFalse(data["success"])
        self.assertIn("error", data)
        self.assertEqual(data["error"]["code"], "TEST_ERROR_CODE")
        self.assertEqual(data["error"]["message"], "Test error occurred.")
        self.assertEqual(data["error"]["remediation"], "Fix the field value.")
        self.assertEqual(data["error"]["details"]["field"], "test_val")

    def test_load_image_none_raises_invalid_image_error(self):
        """load_image(None) raises InvalidImageError with clear remediation."""
        with self.assertRaises(InvalidImageError) as ctx:
            load_image(None)
        self.assertEqual(ctx.exception.code, "IMAGE_NONE_ERROR")
        self.assertIn("cannot be None", ctx.exception.message)

    def test_load_image_empty_array_raises_invalid_image_error(self):
        """Empty NumPy array raises InvalidImageError."""
        empty_arr = np.zeros((0, 0, 3), dtype=np.uint8)
        with self.assertRaises(InvalidImageError) as ctx:
            load_image(empty_arr)
        self.assertEqual(ctx.exception.code, "IMAGE_ARRAY_EMPTY")

    def test_load_image_missing_file_raises_invalid_image_error(self):
        """Non-existent image file raises InvalidImageError with file path in details."""
        with self.assertRaises(InvalidImageError) as ctx:
            load_image("non_existent_image_12345.jpg")
        self.assertEqual(ctx.exception.code, "IMAGE_FILE_NOT_FOUND")
        self.assertEqual(ctx.exception.details["path"], "non_existent_image_12345.jpg")

    def test_yolf_init_invalid_variant(self):
        """Instantiating YOLF with unknown variant raises ConfigurationError."""
        with self.assertRaises(ConfigurationError) as ctx:
            YOLF(model=MockDetectionModel(), variant="invalid_variant_name")
        self.assertEqual(ctx.exception.code, "INVALID_VARIANT")

    def test_yolf_init_invalid_confidence(self):
        """Confidence outside (0.0, 1.0] raises ConfigurationError."""
        with self.assertRaises(ConfigurationError) as ctx:
            YOLF(model=MockDetectionModel(), confidence=1.5)
        self.assertEqual(ctx.exception.code, "INVALID_CONFIDENCE")

        with self.assertRaises(ConfigurationError):
            YOLF(model=MockDetectionModel(), confidence=0.0)

    def test_yolf_init_invalid_iou_threshold(self):
        """IoU threshold outside [0.0, 1.0] raises ConfigurationError."""
        with self.assertRaises(ConfigurationError) as ctx:
            YOLF(model=MockDetectionModel(), iou_threshold=1.2)
        self.assertEqual(ctx.exception.code, "INVALID_IOU")

    def test_yolf_init_invalid_grid_size(self):
        """grid_size <= 0 raises ConfigurationError."""
        with self.assertRaises(ConfigurationError) as ctx:
            YOLF(model=MockDetectionModel(), grid_size=0)
        self.assertEqual(ctx.exception.code, "INVALID_GRID_SIZE")

    def test_server_predict_missing_image_returns_400_problem_json(self):
        """POST /predict with empty payload returns HTTP 400 with structured problem details."""
        app = create_app(model=MockDetectionModel())
        client = app.test_client()
        resp = client.post("/predict", json={})
        self.assertEqual(resp.status_code, 400)
        data = resp.get_json()
        self.assertEqual(data["status"], "error")
        self.assertFalse(data["success"])
        self.assertEqual(data["error"]["code"], "NO_IMAGE_PROVIDED")
        self.assertIn("remediation", data["error"])

    def test_server_404_not_found_returns_structured_json(self):
        """Requesting unknown endpoint returns HTTP 404 with structured JSON response."""
        app = create_app(model=MockDetectionModel())
        client = app.test_client()
        resp = client.get("/non_existent_endpoint")
        self.assertEqual(resp.status_code, 404)
        data = resp.get_json()
        self.assertEqual(data["status"], "error")
        self.assertEqual(data["error"]["code"], "ENDPOINT_NOT_FOUND")

    def test_cli_missing_image_returns_exit_code_1_with_clean_error(self):
        """CLI predict with missing image outputs clean remediation and exits non-zero."""
        stderr_buf = io.StringIO()
        with patch("sys.stderr", stderr_buf):
            code = cli_main(["predict", "missing_file_for_cli_test.jpg"])
            self.assertEqual(code, 1)
            err_output = stderr_buf.getvalue()
            self.assertIn("[ERROR] InvalidImageError", err_output)
            self.assertIn("Remediation:", err_output)

    def test_cli_invalid_confidence_returns_exit_code_2(self):
        """CLI predict with out-of-range confidence returns exit code 2 (ConfigurationError)."""
        stderr_buf = io.StringIO()
        with patch("sys.stderr", stderr_buf):
            code = cli_main(["predict", "sample.jpg", "--conf", "2.5"])
            self.assertEqual(code, 2)
            err_output = stderr_buf.getvalue()
            self.assertIn("[ERROR] ConfigurationError", err_output)


if __name__ == "__main__":
    unittest.main()
