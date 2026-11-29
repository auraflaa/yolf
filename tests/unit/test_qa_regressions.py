# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

"""Regression tests added during YOLF pre-release QA (YOLF-QA-002..012 and residual checks)."""

import importlib
import math
import os
from pathlib import Path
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
from yolf.errors import (
    ConfigurationError,
    HardwareDeviceError,
    InferenceError,
    InvalidImageError,
    ModelNotFoundError,
)
from yolf.params import parse_param_value, to_bool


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


class TestRound3Regressions(unittest.TestCase):
    """Regression tests for Round 3 / Final Remediation defects (YOLF-QA-008..011)."""

    def test_qa008_integer_validation_tile_size_max_patch_and_int_keys(self):
        """tile_size, max_patch, and _INT_KEYS reject bool, inf, nan, and fractional values."""
        from yolf.params import parse_param_value

        for bad in (True, False, float("inf"), float("-inf"), float("nan"), "inf", "nan", 3.7, "3.7"):
            with self.subTest(param="tile_size", bad=bad):
                with self.assertRaises(ConfigurationError):
                    YOLF(model=MockDetectionModel(), variant="s", tile_size=bad)
            with self.subTest(param="max_patch", bad=bad):
                with self.assertRaises(ConfigurationError):
                    YOLF(model=MockDetectionModel(), variant="a", max_patch=bad)
            with self.subTest(param="grid_size", bad=bad):
                with self.assertRaises(ConfigurationError):
                    YOLF(model=MockDetectionModel(), grid_size=bad)

        # parse_param_value must not silently truncate fractional strings to int
        self.assertEqual(parse_param_value("tile_size", "3.7"), "3.7")
        self.assertEqual(parse_param_value("max_patch", "3.7"), "3.7")
        self.assertEqual(parse_param_value("tile_size", "cell"), "cell")
        self.assertEqual(parse_param_value("max_patch", "grid"), "grid")
        self.assertEqual(parse_param_value("tile_size", "640"), 640)

        # Valid special keywords and integral floats continue to work
        det_s = YOLF(model=MockDetectionModel(), variant="s", tile_size="cell")
        self.assertEqual(det_s._config["tile_size"], "cell")
        det_a = YOLF(model=MockDetectionModel(), variant="a", max_patch="grid")
        self.assertEqual(det_a._config["max_patch"], "grid")
        det_int_float = YOLF(model=MockDetectionModel(), grid_size=2.0)
        self.assertEqual(det_int_float.grid_size, 2)

    def test_qa009_invalid_bool_string_rejected_consistently(self):
        """Invalid boolean strings must not silently become False in parse_param_value, API, or REST."""
        from yolf.params import extract_params_from_dict, parse_param_value

        for bad_bool in ("maybe", "invalid", "2", ""):
            with self.subTest(bad_bool=bad_bool):
                self.assertEqual(parse_param_value("class_aware", bad_bool), bad_bool)
                extracted = extract_params_from_dict({"class_aware": bad_bool})
                with self.assertRaises(ConfigurationError):
                    YOLF(model=MockDetectionModel(), **extracted)

        self.assertIs(parse_param_value("class_aware", "true"), True)
        self.assertIs(parse_param_value("class_aware", "false"), False)
        self.assertIs(parse_param_value("class_aware", "0"), False)

    def test_qa010_normalize_detection_output_malformed_and_non_finite(self):
        """Malformed shapes, length mismatches, scalar tuples, bad class IDs, and NaN/Inf fail cleanly."""
        from yolf.errors import InferenceError

        # Mismatched dict lengths
        with self.assertRaises(InferenceError):
            normalize_detection_output(
                [{"boxes": [[0, 0, 10, 10], [1, 1, 20, 20]], "scores": [0.9], "labels": [0, 1]}],
                image_shapes=[(100, 100)],
            )
        # Scalar tuple output (1 box with scalar score & label normalizes cleanly)
        scalar_out = normalize_detection_output(
            [([[0, 0, 10, 10]], 0.9, 0)],
            image_shapes=[(100, 100)],
        )
        self.assertEqual(len(scalar_out[0]), 1)
        self.assertEqual(scalar_out[0][0]["score"], 0.9)
        # Mismatched tuple lengths
        with self.assertRaises(InferenceError):
            normalize_detection_output(
                [([[0, 0, 10, 10], [1, 1, 20, 20]], [0.9], [0, 1])],
                image_shapes=[(100, 100)],
            )
        # Malformed box shape (N, 3)
        with self.assertRaises(InferenceError):
            normalize_detection_output(
                [np.array([[0.0, 0.0, 10.0]], dtype=np.float32)],
                image_shapes=[(100, 100)],
            )
        # Invalid class ID (NaN / non-numeric)
        with self.assertRaises(InferenceError):
            normalize_detection_output(
                [{"boxes": [[0, 0, 10, 10]], "scores": [0.9], "labels": [float("nan")]}],
                image_shapes=[(100, 100)],
            )
        # Non-finite box coordinates
        with self.assertRaises(InferenceError):
            normalize_detection_output(
                [{"boxes": [[0.0, float("nan"), 10.0, 10.0]], "scores": [0.9], "labels": [0]}],
                image_shapes=[(100, 100)],
            )
        # Non-finite score
        with self.assertRaises(InferenceError):
            normalize_detection_output(
                [{"boxes": [[0.0, 0.0, 10.0, 10.0]], "scores": [float("inf")], "labels": [0]}],
                image_shapes=[(100, 100)],
            )

    def test_qa011_load_image_unsupported_numpy_dtypes(self):
        """Unsupported NumPy dtypes raise InvalidImageError instead of raw cv2.error or silent pass."""
        bad_arrays = [
            np.zeros((16, 16), dtype=bool),
            np.zeros((16, 16, 3), dtype=bool),
            np.zeros((16, 16, 3), dtype=object),
            np.zeros((16, 16, 3), dtype=np.complex64),
            np.zeros((16, 16, 3), dtype=np.int64),
            np.zeros((16, 16), dtype=np.float64),
        ]
        for arr in bad_arrays:
            with self.subTest(dtype=str(arr.dtype), shape=arr.shape):
                with self.assertRaises(InvalidImageError):
                    load_image(arr)

    def test_residual_non_finite_float_and_bool_rejected(self):
        """Unbounded float/bool keys reject NaN/Inf and special tokens stay key-scoped."""
        for bad_float in (float("nan"), float("inf"), float("-inf"), "nan", "inf", "-inf"):
            with self.subTest(bad_float=bad_float):
                parsed = parse_param_value("alpha_c", bad_float)
                if isinstance(bad_float, float) and math.isnan(bad_float):
                    self.assertTrue(isinstance(parsed, float) and math.isnan(parsed))
                else:
                    self.assertEqual(parsed, bad_float)
                with self.assertRaises(ConfigurationError):
                    YOLF(model=MockDetectionModel(), alpha_c=bad_float)

        for bad_bool in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_bool=bad_bool):
                parsed = parse_param_value("class_aware", bad_bool)
                if math.isnan(bad_bool):
                    self.assertTrue(isinstance(parsed, float) and math.isnan(parsed))
                else:
                    self.assertEqual(parsed, bad_bool)
                self.assertFalse(to_bool(bad_bool))
                with self.assertRaises(ConfigurationError):
                    YOLF(model=MockDetectionModel(), class_aware=bad_bool)

        self.assertEqual(parse_param_value("tile_size", "CELL"), "cell")
        self.assertEqual(parse_param_value("max_patch", "GRID"), "grid")
        self.assertEqual(parse_param_value("tile_size", "GRID"), "GRID")
        self.assertEqual(parse_param_value("max_patch", "CELL"), "CELL")
        self.assertEqual(parse_param_value("grid_size", "cell"), "cell")
        with self.assertRaises(ConfigurationError):
            YOLF(model=MockDetectionModel(), tile_size="grid")
        with self.assertRaises(ConfigurationError):
            YOLF(model=MockDetectionModel(), max_patch="cell")
        with self.assertRaises(ConfigurationError):
            YOLF(model=MockDetectionModel(), grid_size="cell")

    def test_residual_pathlib_path_load_image_and_predict(self):
        """pathlib.Path inputs work end-to-end across load_image() and YOLF.predict()."""
        with tempfile.TemporaryDirectory() as td:
            img_path = Path(td) / "sample café.png"
            Image.new("RGB", (64, 48), color=(30, 60, 90)).save(img_path)

            bgr, w, h = load_image(img_path)
            self.assertEqual((w, h), (64, 48))
            self.assertEqual(bgr.shape, (48, 64, 3))

            detector = YOLF(model=MockDetectionModel())
            result = detector.predict(img_path)
            self.assertEqual(result.orig_shape, (48, 64))

            long_missing = Path(td) / ("a" * 600 + ".png")
            with self.assertRaises(InvalidImageError) as ctx:
                load_image(long_missing)
            self.assertEqual(ctx.exception.code, "IMAGE_FILE_NOT_FOUND")

    def test_residual_normalize_detection_output_ragged_2d_and_mixed_records(self):
        """Ragged boxes, >1D scores/labels, and mixed dict lists raise InferenceError."""
        shapes = [(100, 100)]
        malformed_cases = [
            [{"boxes": [[0, 0, 10], [0, 0, 10, 20]], "scores": [0.9, 0.8], "labels": [0, 0]}],
            [([[0, 0, 10], [0, 0, 10, 20]], [0.9, 0.8], [0, 0])],
            [{"boxes": [[0, 0, 10, 20]], "scores": [[0.9]], "labels": [0]}],
            [([[0, 0, 10, 20]], [0.9], [[0]])],
            [[{"box": [0, 0, 10, 20], "score": 0.9, "label": 0}, "not-a-dict"]],
        ]
        for raw in malformed_cases:
            with self.subTest(raw=raw):
                with self.assertRaises(InferenceError) as ctx:
                    normalize_detection_output(raw, image_shapes=shapes)
                self.assertEqual(ctx.exception.code, "INVALID_DETECTION_SCHEMA")

    def test_nonexistent_path_with_slash_raises_model_not_found(self):
        """Missing checkpoint paths containing '/' must raise ModelNotFoundError, not HF error."""
        for bad_path in (
            "/nonexistent/model_12345.pt",
            "/nonexistent/model_dir",
            "./missing/weights/yolo11n.pt",
            "weights/definitely_missing_999.pt",
        ):
            with self.subTest(bad_path=bad_path):
                with self.assertRaises(ModelNotFoundError) as ctx:
                    YOLF(model=bad_path, device="cpu")
                self.assertEqual(ctx.exception.code, "MODEL_NOT_FOUND")

    def test_unrecognized_device_raises_hardware_device_error(self):
        """Garbage device names such as 'tpu:99' must fail fast instead of falling back to CPU."""
        for bad_dev in ("tpu:99", "not_a_device", "quantum:0"):
            with self.subTest(bad_dev=bad_dev):
                with self.assertRaises(HardwareDeviceError) as ctx:
                    YOLF(model=MockDetectionModel(), device=bad_dev)
                self.assertEqual(ctx.exception.code, "INVALID_DEVICE")

    def test_unknown_kwargs_rejected_in_init_predict_and_validate(self):
        """Unknown keyword arguments must raise ConfigurationError(UNKNOWN_PARAMETER)."""
        from yolf.api import validate_config

        with self.assertRaises(ConfigurationError) as ctx1:
            YOLF(model=MockDetectionModel(), totally_fake_param=123)
        self.assertEqual(ctx1.exception.code, "UNKNOWN_PARAMETER")

        detector = YOLF(model=MockDetectionModel(), device="cpu")
        img = np.zeros((128, 128, 3), dtype=np.uint8)
        with self.assertRaises(ConfigurationError) as ctx2:
            detector.predict(img, totally_fake_param=123)
        self.assertEqual(ctx2.exception.code, "UNKNOWN_PARAMETER")

        with self.assertRaises(ConfigurationError) as ctx3:
            validate_config({"totally_fake_param": 123})
        self.assertEqual(ctx3.exception.code, "UNKNOWN_PARAMETER")

    def test_callable_signature_filtering_and_label_preservation(self):
        """Callables accepting only (images, conf=...) work without **kwargs and preserve custom labels."""
        def custom_detector(images, conf=0.25):
            out = []
            for img in images:
                h, w = img.shape[:2]
                out.append([
                    {"box": [w * 0.1, h * 0.1, w * 0.4, h * 0.4], "score": 0.91, "label": "synthetic-object", "class_id": 0},
                    {"box": [w * 0.5, h * 0.5, w * 0.8, h * 0.8], "score": 0.85, "label": "vessel", "class_id": 7},
                ])
            return out

        img = np.zeros((256, 256, 3), dtype=np.uint8)
        for variant in ("base", "a", "s"):
            with self.subTest(variant=variant):
                det = YOLF(model=custom_detector, variant=variant, device="cpu", grid=False, enable_zoom=False)
                res = det.predict(img)
                self.assertIn("synthetic-object", res.labels)
                self.assertIn("vessel", res.labels)
                eval_labels = [
                    b["label"] for b in res.to_evaluation("img")["img"]["bounding_boxes"]
                ]
                self.assertIn("synthetic-object", eval_labels)
                self.assertIn("vessel", eval_labels)

    def test_custom_class_names_injection(self):
        """Explicit class_names override on YOLF maps numeric class IDs cleanly."""
        def bare_detector(images):
            return [[{"box": [10, 10, 80, 80], "score": 0.88, "class_id": 2}] for _ in images]

        img = np.zeros((256, 256, 3), dtype=np.uint8)
        det = YOLF(
            model=bare_detector,
            device="cpu",
            grid=False,
            enable_zoom=False,
            class_names={2: "ambulance"},
        )
        res = det.predict(img)
        self.assertEqual(res.labels, ["ambulance"])

    def test_missing_ultralytics_raises_missing_dependency_error(self):
        """Missing ultralytics must raise MissingDependencyError with pip install yolf[detect]."""
        import builtins
        from yolf.errors import MissingDependencyError

        real_import = builtins.__import__

        def _blocked_import(name, *args, **kwargs):
            if name == "ultralytics" or name.startswith("ultralytics."):
                raise ModuleNotFoundError("No module named 'ultralytics'", name="ultralytics")
            return real_import(name, *args, **kwargs)

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
            pt_path = tmp.name
        try:
            with patch.object(builtins, "__import__", side_effect=_blocked_import):
                with self.assertRaises(MissingDependencyError) as ctx:
                    YOLF(model=pt_path, device="cpu")
            self.assertEqual(ctx.exception.code, "ULTRALYTICS_NOT_INSTALLED")
            self.assertIn('pip install "yolf[detect]"', ctx.exception.remediation)
        finally:
            if os.path.exists(pt_path):
                os.unlink(pt_path)
