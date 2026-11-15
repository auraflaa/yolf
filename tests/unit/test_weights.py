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
Test Suite: Model Weights Management & Download Facility
========================================================
Tests weight directory resolution, checkpoint pre-check logic,
name parsing, and offline-first resolution precedence.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

try:
    from yolf.common.models import MockDetectionModel
    from yolf.common.weights import (
        _checkpoint_is_valid,
        _looks_like_hf_identifier,
        compute_file_sha256,
        download_model_weights,
        get_weights_dir,
        is_yolo_model_name,
        resolve_model_weights,
        verify_checkpoint_checksum,
    )
except ImportError:
    from yolf.common.models import MockDetectionModel
    from yolf.common.weights import (
        _checkpoint_is_valid,
        _looks_like_hf_identifier,
        compute_file_sha256,
        download_model_weights,
        get_weights_dir,
        is_yolo_model_name,
        resolve_model_weights,
        verify_checkpoint_checksum,
    )


class TestWeightsManagement(unittest.TestCase):
    """Verify weight folder management, pre-checks, and download resolution."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.weights_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_get_weights_dir_custom(self):
        """Custom directory path is respected and created."""
        custom = self.weights_path / "sub_weights"
        res = get_weights_dir(custom)
        self.assertTrue(res.is_dir())
        self.assertEqual(res.resolve(), custom.resolve())

    def test_get_weights_dir_env(self):
        """YOLF_WEIGHTS_DIR environment variable is respected."""
        env_dir = self.weights_path / "env_weights"
        with patch.dict(os.environ, {"YOLF_WEIGHTS_DIR": str(env_dir)}):
            res = get_weights_dir()
            self.assertTrue(res.is_dir())
            self.assertEqual(res.resolve(), env_dir.resolve())

    def test_is_yolo_model_name(self):
        """Check detection of official YOLO and Ultralytics checkpoints."""
        self.assertTrue(is_yolo_model_name("yolov8n.pt"))
        self.assertTrue(is_yolo_model_name("yolo11x.pt"))
        self.assertTrue(is_yolo_model_name("yolov9c"))
        self.assertTrue(is_yolo_model_name("rtdetr-l.pt"))
        self.assertTrue(is_yolo_model_name("yolov10s.pt"))
        self.assertTrue(is_yolo_model_name("yolo_world/v2.pt"))
        self.assertFalse(is_yolo_model_name("resnet50.pth"))
        self.assertFalse(is_yolo_model_name("faster_rcnn"))

    def test_resolve_already_instantiated_object(self):
        """Step 1 Pre-check: Instantiated model objects are returned immediately without disk access."""
        mock_obj = MockDetectionModel()
        resolved = resolve_model_weights(mock_obj, weights_dir=self.weights_path)
        self.assertIs(resolved, mock_obj)

        raw_callable = MagicMock()
        resolved_callable = resolve_model_weights(raw_callable, weights_dir=self.weights_path)
        self.assertIs(resolved_callable, raw_callable)

    def test_resolve_huggingface_identifier(self):
        """Step 2: Hugging Face hub identifiers pass through."""
        hf_id = "facebook/detr-resnet-50"
        resolved = resolve_model_weights(hf_id, weights_dir=self.weights_path)
        self.assertEqual(resolved, hf_id)

        hf_explicit = "hf:ultralytics/yolov8"
        resolved_explicit = resolve_model_weights(hf_explicit, weights_dir=self.weights_path)
        self.assertEqual(resolved_explicit, hf_explicit)

    def test_resolve_existing_file_path(self):
        """Step 3: Existing file paths are returned immediately without searching or downloading."""
        dummy_file = self.weights_path / "custom_checkpoint.pt"
        dummy_file.write_bytes(b"dummy_weights_data")

        resolved = resolve_model_weights(str(dummy_file), weights_dir=self.weights_path)
        self.assertEqual(Path(resolved).resolve(), dummy_file.resolve())

    def test_resolve_existing_model_directory(self):
        """Step 3: OpenVINO/TensorRT export directories are not treated as missing files."""
        model_dir = self.weights_path / "yolov8n_openvino_model"
        model_dir.mkdir()
        (model_dir / "yolov8n.xml").write_text("<xml/>", encoding="utf-8")

        resolved = resolve_model_weights(
            str(model_dir), weights_dir=self.weights_path, auto_download=True
        )
        self.assertEqual(Path(resolved).resolve(), model_dir.resolve())

    def test_resolve_file_in_weights_dir(self):
        """Step 4: Checkpoint located inside weights_dir is found and resolved."""
        model_file = self.weights_path / "yolov8m.pt"
        model_file.write_bytes(b"model_weights")

        resolved = resolve_model_weights("yolov8m.pt", weights_dir=self.weights_path)
        self.assertEqual(Path(resolved).resolve(), model_file.resolve())

    def test_resolve_auto_download_called_when_missing(self):
        """Step 8: Missing YOLO checkpoint triggers download_model_weights into weights_dir."""
        target_mod = f"{resolve_model_weights.__module__}.download_model_weights"
        test_model_name = "yolov8z-missing-test-checkpoint.pt"
        target_file = self.weights_path / test_model_name
        if target_file.exists():
            target_file.unlink()

        with patch(target_mod) as mock_download:
            mock_download.return_value = target_file
            resolved = resolve_model_weights(test_model_name, weights_dir=self.weights_path, auto_download=True)
            mock_download.assert_called_once_with(test_model_name, dest_dir=self.weights_path.resolve())
            self.assertEqual(resolved, str(target_file.resolve()))

    def test_compute_file_sha256(self):
        """Verify sha256 calculation matches expected digest."""
        test_file = self.weights_path / "test_file.bin"
        test_file.write_bytes(b"hello yolf checksum test")
        import hashlib
        expected = hashlib.sha256(b"hello yolf checksum test").hexdigest().lower()
        self.assertEqual(compute_file_sha256(test_file), expected)

    def test_cached_known_checkpoint_is_checked(self):
        """A cached file with a known name but wrong bytes fails validation."""
        fake = self.weights_path / "yolov8x.pt"
        fake.write_bytes(b"not the official checkpoint")
        self.assertFalse(_checkpoint_is_valid(fake))

    def test_huggingface_identifier_detection(self):
        """Local nested paths are not mistaken for Hugging Face repo IDs."""
        self.assertTrue(_looks_like_hf_identifier("facebook/detr-resnet-50"))
        self.assertTrue(_looks_like_hf_identifier("hf:ultralytics/yolov8"))
        self.assertFalse(_looks_like_hf_identifier("weights/sub.pt"))
        self.assertFalse(_looks_like_hf_identifier("C:/models/yolo.pt"))

    def test_verify_checkpoint_checksum(self):
        """Verify checksum matching and mismatch handling."""
        test_file = self.weights_path / "dummy.pt"
        test_file.write_bytes(b"weights_content")
        import hashlib
        correct_hash = hashlib.sha256(b"weights_content").hexdigest()
        wrong_hash = "0" * 64

        # Correct hash passes
        self.assertTrue(verify_checkpoint_checksum(test_file, expected_sha256=correct_hash))

        # Unknown file with no expected hash passes
        self.assertTrue(verify_checkpoint_checksum(test_file, expected_sha256=None))

        # Wrong hash raises ValueError when raise_on_mismatch=True
        with self.assertRaises(ValueError):
            verify_checkpoint_checksum(test_file, expected_sha256=wrong_hash, raise_on_mismatch=True)

        # Wrong hash returns False when raise_on_mismatch=False
        self.assertFalse(verify_checkpoint_checksum(test_file, expected_sha256=wrong_hash, raise_on_mismatch=False))






if __name__ == "__main__":
    unittest.main()
