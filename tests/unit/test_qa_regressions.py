# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

"""Regression tests added during YOLF pre-release QA (YOLF-QA-002..007)."""

import importlib
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import yolf
from yolf.api import YOLF
from yolf.common.image_loader import load_image
from yolf.common.models import MockDetectionModel, normalize_detection_output
from yolf.common.spatial import grid_windows
from yolf.errors import ConfigurationError, InvalidImageError
from yolf.params import parse_param_value


class TestQARegressions(unittest.TestCase):
    """Permanent regression tests for verified QA defects."""

    def test_qa002_parse_param_value_inf_for_int_does_not_overflow(self):
        """YOLF-QA-002: parse_param_value('grid_size', 'inf') must not raise OverflowError."""
        val = parse_param_value("grid_size", "inf")
        self.assertEqual(val, "inf")

    def test_qa002_yolf_inf_grid_size_raises_configuration_error(self):
        """YOLF-QA-002: Passing float('inf') to integer config raises ConfigurationError."""
        with self.assertRaises(ConfigurationError):
            YOLF(model=MockDetectionModel(), grid_size=float("inf"))

    def test_qa003_bool_rejected_for_numeric_params(self):
        """YOLF-QA-003: Booleans must not be silently coerced into numeric parameters."""
        with self.assertRaises(ConfigurationError):
            YOLF(model=MockDetectionModel(), confidence=True)
        with self.assertRaises(ConfigurationError):
            YOLF(model=MockDetectionModel(), grid_size=True)
        self.assertIs(parse_param_value("confidence", True), True)
        self.assertIs(parse_param_value("grid_size", False), False)

    def test_qa004_unicode_filepath_loads_on_all_platforms(self):
        """YOLF-QA-004: Local image paths with spaces and Unicode characters must load."""
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "test image café.jpg")
            Image.new("RGB", (32, 24), color=(10, 20, 30)).save(path)
            img, w, h = load_image(path)
            self.assertEqual((w, h), (32, 24))
            self.assertEqual(img.shape, (24, 32, 3))

    def test_qa005_non_finite_numpy_image_rejected(self):
        """YOLF-QA-005: Float NumPy images containing NaN or Inf must raise InvalidImageError."""
        nan_img = np.full((16, 16, 3), np.nan, dtype=np.float32)
        with self.assertRaises(InvalidImageError):
            load_image(nan_img)

        inf_img = np.full((16, 16, 3), np.inf, dtype=np.float32)
        with self.assertRaises(InvalidImageError):
            load_image(inf_img)

    def test_qa006_lazy_load_does_not_mask_internal_import_error(self):
        """YOLF-QA-006: Internal ImportError inside yolf.* must not become MissingDependencyError."""
        internal_err = ImportError("cannot import name 'foo' from 'yolf.common'", name="yolf.common")
        with patch.object(importlib, "import_module", side_effect=internal_err):
            with self.assertRaises(ImportError) as ctx:
                yolf._load("YOLF")
            self.assertNotEqual(type(ctx.exception).__name__, "MissingDependencyError")

    def test_qa007_normalize_detection_output_dict_scalar_score(self):
        """YOLF-QA-007: Format 2 dict with 1D box and scalar score must not IndexError."""
        raw = [{"box": [10.0, 10.0, 40.0, 40.0], "score": 0.85, "label": 0}]
        out = normalize_detection_output(raw, image_shapes=[(100, 100)], conf_threshold=0.25)
        self.assertEqual(len(out), 1)
        self.assertEqual(len(out[0]), 1)
        self.assertAlmostEqual(out[0][0]["score"], 0.85, places=4)

    def test_spatial_extreme_aspect_ratios_full_coverage(self):
        """Grid windows must cover 100% of pixels even on 1x1 and extreme aspect ratios."""
        for w, h, cols, rows in [(1, 1, 1, 1), (2400, 120, 4, 1), (120, 2400, 1, 4), (641, 641, 2, 2)]:
            wins = grid_windows(w, h, (cols, rows), 320, 320, 0.0)
            cov = np.zeros((h, w), dtype=bool)
            for x1, y1, x2, y2 in wins:
                cov[y1:y2, x1:x2] = True
            self.assertTrue(cov.all(), f"Uncovered pixels for {(w, h)}")


class TestCriticalPathCoverage(unittest.TestCase):
    """Additional critical-path tests for image_loader, presets, errors, and DetectionResult."""

    def test_image_loader_formats_and_errors(self):
        """Verify PIL RGBA, corrupted file, empty file, directory, and invalid arrays."""
        pil_rgba = Image.new("RGBA", (20, 15), color=(1, 2, 3, 255))
        img, w, h = load_image(pil_rgba)
        self.assertEqual((w, h), (20, 15))
        self.assertEqual(img.shape, (15, 20, 3))

        with tempfile.TemporaryDirectory() as td:
            corrupt = os.path.join(td, "corrupt.jpg")
            with open(corrupt, "wb") as f:
                f.write(b"not a jpeg")
            with self.assertRaises(InvalidImageError):
                load_image(corrupt)

            empty = os.path.join(td, "empty.png")
            open(empty, "wb").close()
            with self.assertRaises(InvalidImageError):
                load_image(empty)

            with self.assertRaises(InvalidImageError):
                load_image(td)

        with self.assertRaises(InvalidImageError):
            load_image(np.zeros((10, 10, 2), dtype=np.uint8))
        with self.assertRaises(InvalidImageError):
            load_image(np.zeros((1, 10, 10, 3), dtype=np.uint8))
        with self.assertRaises(InvalidImageError):
            load_image("data:image/png;base64,!!!not_valid_base64!!!")

    def test_presets_and_error_formatting(self):
        """Verify preset listing/resolution and error __str__ formatting."""
        from yolf.errors import HardwareDeviceError, InferenceError, ModelLoadError, ServerRuntimeError
        from yolf.presets import list_presets, resolve_preset

        presets = list_presets()
        self.assertIsInstance(presets, list)
        self.assertGreaterEqual(len(presets), 1)
        first_name = presets[0]
        resolved = resolve_preset(first_name)
        self.assertIsInstance(resolved, dict)

        for err in (
            ModelLoadError("bad ckpt"),
            InferenceError("oom"),
            HardwareDeviceError("no gpu"),
            ServerRuntimeError("bad req", status_code=400),
        ):
            self.assertIn("Remediation:", str(err))
            self.assertFalse(err.to_dict()["success"])

    def test_detection_result_exports_and_empty_state(self):
        """Verify DetectionResult to_coco, to_evaluation, save, and empty metrics."""
        from yolf.api import DetectionResult

        empty = DetectionResult(boxes=[], scores=[], labels=[], class_ids=[], orig_shape=(480, 640))
        self.assertEqual(empty.count, 0)
        self.assertEqual(empty.small_object_ratio, 0.0)
        self.assertEqual(empty.mean_confidence, 0.0)
        self.assertEqual(empty.to_coco(), [])
        self.assertEqual(empty.to_evaluation(), {"image": {"bounding_boxes": []}})

        det = YOLF(
            model=MockDetectionModel(
                mock_boxes=[{"box": [10.0, 20.0, 30.0, 40.0], "score": 0.9, "label": "car", "class_id": 2}]
            ),
            device="cpu",
        )
        pop = det.predict(np.zeros((480, 640, 3), dtype=np.uint8))
        coco = pop.to_coco()
        self.assertGreaterEqual(len(coco), 1)
        self.assertEqual(len(coco[0]["bbox"]), 4)
        with tempfile.TemporaryDirectory() as td:
            out_path = os.path.join(td, "out.jpg")
            pop.save(out_path)
            self.assertTrue(os.path.isfile(out_path))
