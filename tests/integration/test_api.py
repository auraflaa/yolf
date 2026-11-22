# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

import unittest

import numpy as np

try:
    from yolf.api import (
        YOLF,
        YOLFA,
        YOLFS,
        DetectionResult,
        _load_image_source,
        _raw_detection_box_xyxy,
    )
except ImportError:
    from yolf.api import (
        YOLF,
        YOLFA,
        YOLFS,
        DetectionResult,
        _load_image_source,
        _raw_detection_box_xyxy,
    )

from yolf.common.models import MockDetectionModel
from yolf.errors import ConfigurationError, InvalidImageError


class TestPackageAPI(unittest.TestCase):

    def test_detection_result_data_structures(self):
        """Test DetectionResult creation, indexing, to_dict, and length."""
        boxes = [[10.0, 20.0, 50.0, 60.0], [70.0, 80.0, 100.0, 120.0]]
        scores = [0.85, 0.42]
        labels = ["car", "truck"]
        class_ids = [2, 7]

        res = DetectionResult(
            boxes=boxes,
            scores=scores,
            labels=labels,
            class_ids=class_ids,
            orig_shape=(1000, 1000),
        )

        self.assertEqual(len(res), 2)
        self.assertEqual(res[0]["label"], "car")
        self.assertAlmostEqual(res[0]["score"], 0.85, places=4)
        self.assertEqual(res[1]["class_id"], 7)

        d = res.to_dict()
        self.assertEqual(len(d), 2)
        self.assertEqual(d[0]["box"], [10.0, 20.0, 50.0, 60.0])

    def test_raw_detection_box_conversion(self):
        """COCO bbox records become xyxy boxes without shifting legacy box records."""
        coco = _raw_detection_box_xyxy(
            {"bbox": [725.0, 1.0, 194.0, 449.0], "score": 0.9}
        )
        self.assertEqual(coco, [725.0, 1.0, 919.0, 450.0])

        legacy = _raw_detection_box_xyxy(
            {"box": [10.0, 20.0, 50.0, 60.0], "score": 0.9}
        )
        self.assertEqual(legacy, [10.0, 20.0, 50.0, 60.0])

        self.assertIsNone(_raw_detection_box_xyxy({"score": 0.9}))
        self.assertIsNone(_raw_detection_box_xyxy({"bbox": [1.0, 2.0]}))

    def test_load_image_source_numpy(self):
        """Test loading numpy arrays (BGR and RGB/gray)."""
        dummy_bgr = np.zeros((100, 100, 3), dtype=np.uint8)
        img, path = _load_image_source(dummy_bgr)
        self.assertEqual(img.shape, (100, 100, 3))
        self.assertIsNone(path)

        dummy_gray = np.zeros((50, 50), dtype=np.uint8)
        img_gray, _ = _load_image_source(dummy_gray)
        self.assertEqual(img_gray.shape, (50, 50, 3))

    def test_detector_initialization(self):
        """Test initialization of YOLF, YOLFA, and YOLFS instances."""
        det_base = YOLF(model=MockDetectionModel(), confidence=0.3, iou_threshold=0.45)
        self.assertEqual(det_base.confidence, 0.3)
        self.assertEqual(det_base.iou_threshold, 0.45)
        self.assertEqual(det_base.base_pass_conf, 0.05)
        self.assertEqual(det_base.centrality_mode, "centrality")
        self.assertEqual(det_base.gnms_mode, "centrality")

        det_a = YOLFA(model=MockDetectionModel(), confidence=0.2)
        self.assertEqual(det_a.confidence, 0.2)

        det_s = YOLFS(model=MockDetectionModel(), confidence=0.15)
        self.assertEqual(det_s.confidence, 0.15)

        self.assertEqual(YOLF(model=MockDetectionModel(), gnms_mode="projection").gnms_mode, "projection")
        self.assertEqual(YOLF(model=MockDetectionModel(), gnms_mode="corridor").gnms_mode, "corridor")
        self.assertEqual(YOLF(model=MockDetectionModel(), gnms_mode="centrality").gnms_mode, "centrality")
        self.assertEqual(YOLF(model=MockDetectionModel(), gnms_mode="co_v1").gnms_mode, "corridor")
        with self.assertRaises(ConfigurationError):
            YOLF(model=MockDetectionModel(), gnms_mode="bogus")

    def test_experimental_parameter_coercion(self):
        """New extraction knobs survive API coercion with their special values."""
        det = YOLF(model=MockDetectionModel(), base_pass_conf=0.02, grid=False, max_patch="grid")
        cfg = det.get_config()
        self.assertEqual(cfg["base_pass_conf"], 0.02)
        self.assertFalse(cfg["grid"])
        self.assertEqual(cfg["max_patch"], "grid")

        det_s = YOLFS(model=MockDetectionModel(), tile_size="cell")
        self.assertEqual(det_s.get_config()["tile_size"], "cell")

        with self.assertRaises(ConfigurationError) as ctx:
            YOLF(model=MockDetectionModel(), base_pass_conf=0.0)
        self.assertEqual(ctx.exception.code, "INVALID_BASE_PASS_CONF")

    def test_variant_switch_uses_target_defaults(self):
        """A per-call variant switch must not inherit unrelated base defaults."""
        base = YOLF(model=MockDetectionModel(), device="cpu")
        s_cfg = base._resolve_run_config({"variant": "s"})
        self.assertEqual(s_cfg["variant"], "s")
        self.assertEqual(s_cfg["overlap"], 0.0)
        self.assertEqual(s_cfg["tile_size"], 640)

        custom = YOLF(model=MockDetectionModel(), device="cpu", overlap=0.3)
        s_cfg = custom._resolve_run_config({"variant": "s"})
        self.assertEqual(s_cfg["overlap"], 0.3)

    def test_model_is_required(self):
        """The API never chooses a checkpoint on the user's behalf."""
        with self.assertRaises(ConfigurationError) as ctx:
            YOLF()
        self.assertEqual(ctx.exception.code, "MODEL_REQUIRED")
        with self.assertRaises(ConfigurationError) as ctx:
            YOLF(model=None)
        self.assertEqual(ctx.exception.code, "MODEL_REQUIRED")

    def test_post_run_numeric_analytics_variables(self):
        """Verify that DetectionResult computes and stores post-run analysis as pure numbers without charts."""
        # Box 1: 20x20 = 400 px² (small)
        # Box 2: 50x50 = 2500 px² (medium)
        # Box 3: 150x150 = 22500 px² (large)
        boxes = [
            [10.0, 10.0, 30.0, 30.0],
            [100.0, 100.0, 150.0, 150.0],
            [200.0, 200.0, 350.0, 350.0],
        ]
        scores = [0.90, 0.60, 0.30]
        labels = ["drone", "car", "car"]
        class_ids = [0, 1, 1]

        res = DetectionResult(
            boxes=boxes,
            scores=scores,
            labels=labels,
            class_ids=class_ids,
            orig_shape=(1000, 1000),
            timings={"total_latency_ms": 50.0},
            stats={"num_tiles": 4, "num_zoom_windows": 2},
        )

        # 1. Detection count variables
        self.assertEqual(res.count, 3)
        self.assertEqual(res.num_detections, 3)
        self.assertEqual(res.class_counts, {"drone": 1, "car": 2})

        # 2. Score statistics
        self.assertAlmostEqual(res.mean_confidence, 0.60, places=2)
        self.assertAlmostEqual(res.min_confidence, 0.30, places=2)
        self.assertAlmostEqual(res.max_confidence, 0.90, places=2)

        # 3. Box area and scale distribution (COCO brackets)
        self.assertEqual(len(res.box_areas), 3)
        self.assertAlmostEqual(res.box_areas[0], 400.0, places=1)
        self.assertAlmostEqual(res.box_areas[1], 2500.0, places=1)
        self.assertAlmostEqual(res.box_areas[2], 22500.0, places=1)
        self.assertEqual(res.small_objects, 1)    # 400 < 1024
        self.assertEqual(res.medium_objects, 1)   # 1024 <= 2500 <= 9216
        self.assertEqual(res.large_objects, 1)    # 22500 > 9216
        self.assertAlmostEqual(res.small_object_ratio, 1.0 / 3.0, places=3)

        # 4. Density and spatial metrics
        # 1000x1000 = 1 MP -> 3 detections / MP
        self.assertAlmostEqual(res.density_per_mp, 3.0, places=2)
        self.assertGreater(res.coverage_ratio, 0.0)

        # 5. Throughput and timing
        self.assertEqual(res.latency_ms, 50.0)
        self.assertAlmostEqual(res.fps, 20.0, places=1)

        # 6. Tiling metrics
        self.assertEqual(res.tiles_evaluated, 4)
        self.assertEqual(res.zoom_crops, 2)
        self.assertGreaterEqual(res.total_patches, 6)

        # 7. Pure numeric analytics dictionary
        self.assertIsInstance(res.analytics, dict)
        self.assertEqual(res.analytics["count"], 3)
        self.assertEqual(res.analytics["small_objects"], 1)
        self.assertEqual(res.analytics["class_counts"]["car"], 2)

        # Confirm summary() string generates with pure numbers
        sum_str = res.summary()
        self.assertIn("Scale Breakdown", sum_str)
        self.assertIn("Small (<32px): 1", sum_str)

    def test_detector_telemetry_history(self):
        """Test detector history tracking, get_analytics(), and reset_analytics()."""
        try:
            from yolf.common.models import MockDetectionModel
        except ImportError:
            from yolf.common.models import MockDetectionModel

        mock_boxes = [{"box": [10, 10, 30, 30], "score": 0.85, "label": "small_target", "class_id": 0}]
        model = MockDetectionModel(mock_boxes=mock_boxes)
        detector = YOLF(model=model, variant="base", device="cpu", enable_zoom=False)

        # Initially history is empty
        self.assertIsNone(detector.last_result)
        self.assertIsNone(detector.last_run_stats)
        self.assertEqual(len(detector.history), 0)

        # Run mock inference
        dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
        res1 = detector.predict(dummy_img)

        # Verify detector tracked post-run numbers
        self.assertIsNotNone(detector.last_result)
        self.assertIsNotNone(detector.last_run_stats)
        self.assertEqual(detector.last_run_stats["count"], res1.count)
        self.assertEqual(len(detector.history), 1)

        # Run second image
        detector.predict(dummy_img)
        self.assertEqual(len(detector.history), 2)

        # Check aggregated analytics across runs
        agg = detector.get_analytics()
        self.assertEqual(agg["total_images"], 2)
        self.assertIn("total_detections", agg)
        self.assertIn("average_fps", agg)

        # Test reset
        detector.reset_analytics()
        self.assertEqual(len(detector.history), 0)
        self.assertIsNone(detector.last_result)

    def test_history_is_bounded_but_analytics_are_cumulative(self):
        """Capping history must not reset the all-time aggregate counters."""
        from yolf.common.models import MockDetectionModel

        model = MockDetectionModel(
            mock_boxes=[{"box": [10, 10, 30, 30], "score": 0.9, "label": "target", "class_id": 0}]
        )
        detector = YOLF(
            model=model,
            variant="base",
            device="cpu",
            enable_zoom=False,
            max_history=1,
            retain_source_image=False,
        )
        dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
        result = detector.predict(dummy_img)
        detector.predict(dummy_img)

        self.assertEqual(len(detector.history), 1)
        self.assertEqual(detector.get_analytics()["total_images"], 2)
        with self.assertRaises(InvalidImageError):
            result.plot()

        detector.reset_analytics()
        self.assertEqual(detector.get_analytics()["total_images"], 0)

    def test_detector_and_result_metadata_surface(self):
        """Detector and result objects expose run metadata without private state."""
        from yolf.common.models import MockDetectionModel

        model = MockDetectionModel(
            mock_boxes=[{"box": [10, 10, 30, 30], "score": 0.9, "label": "target", "class_id": 0}],
            device="cpu",
        )
        detector = YOLF(model=model, variant="base", device="cpu", enable_zoom=False)
        metadata = detector.metadata
        self.assertEqual(metadata["model"], str(model))
        self.assertEqual(metadata["variant"], "base")
        self.assertEqual(metadata["device"], "cpu")
        self.assertEqual(metadata["backend"], "mock")
        self.assertIsNone(metadata["provider"])
        self.assertIn("config", metadata)
        self.assertTrue(detector.class_names)

        result = detector.predict(np.zeros((640, 640, 3), dtype=np.uint8))
        self.assertEqual(result.variant, "base")
        self.assertEqual(result.model, str(model))
        self.assertEqual(result.device, "cpu")
        self.assertEqual(result.backend, "mock")
        self.assertEqual(result.schema_version, "1.0")
        self.assertEqual(result.class_names, metadata["class_names"])
        self.assertEqual(result.config["confidence"], detector.confidence)

    def test_public_api_forwards_max_det_to_discovery_and_tiles(self):
        from unittest.mock import Mock

        model = MockDetectionModel()
        model.predict_batch = Mock(wraps=model.predict_batch)
        detector = YOLF(model=model, max_det=500, enable_zoom=False)
        detector.predict(np.zeros((800, 800, 3), dtype=np.uint8))

        self.assertTrue(model.predict_batch.called)
        for call in model.predict_batch.call_args_list:
            self.assertEqual(call.kwargs.get("max_det"), 500)

    def test_validate_config_rejects_invalid_max_det(self):
        from yolf.api import validate_config

        for bad in (0, -1, 10001):
            with self.assertRaises(ConfigurationError, msg=bad):
                validate_config({"max_det": bad})
        self.assertEqual(validate_config({"max_det": 500})["max_det"], 500)

    def test_validate_config_applies_params_preset(self):
        from yolf.api import validate_config

        config = validate_config({"preset": "fast"})
        self.assertEqual(config["max_targets"], 2)

    def test_none_kwargs_do_not_override_defaults(self):
        """A None alias in **kwargs must be ignored, not validated as a value."""
        from yolf.common.models import MockDetectionModel

        detector = YOLF(
            model=MockDetectionModel(device="cpu"),
            variant="base",
            device="cpu",
            enable_zoom=False,
            **{"overlap_ratio": None},
        )
        self.assertEqual(detector.overlap, 0.2)

    def test_empty_or_none_pipeline_detections_are_valid(self):
        """A pipeline returning None/empty detections yields an empty result."""
        from unittest.mock import patch

        from yolf.common.models import MockDetectionModel

        detector = YOLF(
            model=MockDetectionModel(device="cpu"),
            variant="base",
            device="cpu",
            enable_zoom=False,
        )
        with patch.object(
            detector,
            "_run_variant_pipeline",
            return_value={"bounding_boxes": None, "stage_metrics": {}},
        ):
            result = detector.predict(np.zeros((64, 64, 3), dtype=np.uint8))
        self.assertEqual(result.count, 0)

    def test_per_call_preset_is_recorded(self):
        """A per-call preset affects config and run metadata."""
        from yolf.common.models import MockDetectionModel

        detector = YOLF(
            model=MockDetectionModel(device="cpu"),
            variant="base",
            device="cpu",
            enable_zoom=False,
        )
        result = detector.predict(
            np.zeros((64, 64, 3), dtype=np.uint8), preset="fast"
        )
        self.assertEqual(result.metadata["preset"], "fast")
        self.assertEqual(result.config["max_targets"], 2)

    def test_predict_variant_override_dispatches_pipeline(self):
        """A per-call variant override selects the pipeline, not the instance."""
        from yolf.common.models import MockDetectionModel
        from yolf.errors import ConfigurationError

        mock_boxes = [
            {"box": [10, 10, 30, 30], "score": 0.8, "label": "target", "class_id": 0}
        ]
        model = MockDetectionModel(mock_boxes=mock_boxes)
        detector = YOLF(model=model, variant="base", device="cpu", enable_zoom=False)
        image = np.zeros((320, 320, 3), dtype=np.uint8)

        for variant in ("a", "s", "base"):
            result = detector.predict(image, variant=variant)
            self.assertEqual(result.metadata["variant"], variant)
            self.assertEqual(detector.last_result.metadata["variant"], variant)

        with self.assertRaises(ConfigurationError):
            detector.predict(image, variant="does-not-exist")


if __name__ == "__main__":
    unittest.main()
