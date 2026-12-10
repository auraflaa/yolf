"""End-to-end tests for the Base, A, and S pipeline variants.

These tests exercise each variant's public detector path with the mock
detection model. They live under ``tests/system`` because they cover the whole
pipeline rather than a single helper.
"""

import math
import unittest
from unittest import mock
from unittest.mock import MagicMock, patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from yolf import pipeline as base_pipeline
from yolf.api import (
    DEFAULT_A_CONFIG,
    DEFAULT_BASE_CONFIG,
    DEFAULT_S_CONFIG,
    YOLF,
    YOLFA,
    DetectionResult,
)
from yolf.common.models import MockDetectionModel
from yolf_s import pipeline, utils
from yolf_s.config import Config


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
        model = YOLF(model=MockDetectionModel(), variant="base", confidence=0.3, enable_zoom=False)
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
        detector_no_zoom = YOLF(model=MockDetectionModel(), variant="base", enable_zoom=False)
        self.assertFalse(detector_no_zoom.enable_zoom)

        detector_zoom = YOLF(model=MockDetectionModel(), variant="base", enable_zoom=True)
        self.assertTrue(detector_zoom.enable_zoom)


if __name__ == "__main__":
    unittest.main()


class TestYOLFAFramework(unittest.TestCase):

    def test_yolf_a_defaults(self):
        """Verify YOLF-A default hyperparameters."""
        self.assertEqual(DEFAULT_A_CONFIG["variant"], "a")
        self.assertTrue(DEFAULT_A_CONFIG["refinement_first"])
        self.assertTrue(DEFAULT_A_CONFIG["residual_coverage"])
        self.assertEqual(DEFAULT_A_CONFIG["gnms_mode"], "centrality")
        self.assertEqual(DEFAULT_A_CONFIG["ocl"], "image")
        self.assertEqual(DEFAULT_A_CONFIG["overlap"], 0.0)
        self.assertEqual(DEFAULT_A_CONFIG["fusion"], "centrality_nms")
        self.assertEqual(DEFAULT_A_CONFIG["zoom_max_box"], 160.0)

    def test_yolf_a_initialization_modes(self):
        """YOLFA can be created via YOLFA() or YOLF(variant='a')."""
        model1 = YOLFA(model=MockDetectionModel(), confidence=0.22)
        self.assertEqual(model1.variant, "a")
        self.assertEqual(model1.confidence, 0.22)

        model2 = YOLF(model=MockDetectionModel(), variant="a", confidence=0.22)
        self.assertEqual(model2.variant, "a")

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


class _FakeTensor:
    def __init__(self, data):
        self._arr = np.asarray(data, dtype=np.float32).reshape(-1, 6)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


class MockDataset:
    """Mock dataset mimicking Ultralytics Dataset interface for deterministic geometry tests."""

    def __init__(self, objects):
        self.objects = objects  # list of [x1, y1, x2, y2, score, label] in global coords
        self.include = ['person', 'vehicle']
        self.names = {0: 'person', 1: 'vehicle'}

    def label(self, idx):
        return self.names.get(idx, str(idx))

    def predict(self, image, conf=0.25, iou=0.45, **kwargs):
        dets, ratios, dwdhs = self.predict_batch([image], conf, iou, **kwargs)
        return dets, ratios[0], dwdhs[0]

    def predict_batch(self, images, conf=0.25, iou=0.45, max_det=None):
        dets_list = []
        ratios = [1.0] * len(images)
        dwdhs = [(0.0, 0.0)] * len(images)

        # images carry origin coordinates in top-left pixel channels
        for img in images:
            ox = int(img[0, 0, 0])
            oy = int(img[0, 0, 1])
            h, w = img.shape[:2]

            matching = []
            for obj in self.objects:
                x1, y1, x2, y2, score, lab = obj
                if x1 >= ox and y1 >= oy and x2 <= ox + w and y2 <= oy + h and score >= conf:
                    cls_id = 0 if lab == 'person' else 1
                    matching.append([x1 - ox, y1 - oy, x2 - ox, y2 - oy, score, cls_id])

            if matching:
                if torch is not None:
                    dets_list.append(torch.tensor(matching, dtype=torch.float32))
                else:
                    dets_list.append(_FakeTensor(matching))
            else:
                if torch is not None:
                    dets_list.append(torch.empty((0, 6), dtype=torch.float32))
                else:
                    dets_list.append(_FakeTensor(np.empty((0, 6), dtype=np.float32)))

        return dets_list, ratios, dwdhs


def make_coordinate_image(width, height):
    """Generates an image where channel 0 is x and channel 1 is y."""
    ys, xs = np.mgrid[0:height, 0:width]
    return np.stack([xs, ys, np.zeros_like(xs)], axis=-1).astype(np.uint8)


class TestYolfS(unittest.TestCase):

    def test_s_defaults(self):
        self.assertEqual(DEFAULT_S_CONFIG["ocl"], "tile")
        self.assertEqual(DEFAULT_S_CONFIG["tile_size"], 640)
        self.assertEqual(DEFAULT_S_CONFIG["target_tile_size"], 320)
        self.assertTrue(DEFAULT_S_CONFIG["routing"])
        self.assertEqual(DEFAULT_S_CONFIG["route_conf"], 0.05)
        self.assertTrue(DEFAULT_S_CONFIG["dynamic"])
        self.assertEqual(DEFAULT_S_CONFIG["dynamic_select"], "uncertain")
        self.assertTrue(DEFAULT_S_CONFIG["class_aware"])
        self.assertFalse(DEFAULT_S_CONFIG["diagnostics"])
        self.assertEqual(DEFAULT_S_CONFIG["global_nms_threshold"], 0.4)
        self.assertEqual(DEFAULT_S_CONFIG["zoom_max_box"], 160.0)

    def test_effective_radius_math(self):
        # Empty population defaults to 0.85
        alpha, radius = utils.effective_radius([])
        self.assertAlmostEqual(radius, 0.85, places=4)

        # Single object
        alpha, radius = utils.effective_radius([0.1], alpha_c=1.0)
        self.assertAlmostEqual(alpha, math.log10(11), places=4)
        expected_r = max(0.1, 1.0 - alpha * 0.1)
        self.assertAlmostEqual(radius, expected_r, places=4)

        # Floor constraint
        alpha, radius = utils.effective_radius([1.0], alpha_c=10.0)
        self.assertEqual(radius, 0.1)

    def test_static_grid_coverage(self):
        # 1280x720 image with 640 tiles
        tiles = utils.static_grid(1280, 720, cols=2, rows=2, tile_size=640)
        self.assertEqual(len(tiles), 4)

        # Check full bounds coverage
        min_x = min(t['window'][0] for t in tiles)
        max_x = max(t['window'][2] for t in tiles)
        min_y = min(t['window'][1] for t in tiles)
        max_y = max(t['window'][3] for t in tiles)
        self.assertEqual(min_x, 0)
        self.assertEqual(max_x, 1280)
        self.assertEqual(min_y, 0)
        self.assertEqual(max_y, 720)

    def test_routing_direct_vs_refine(self):
        # Tile covering [0, 0, 640, 640], center (320, 320)
        tile = {'id': 's0_0', 'window': (0, 0, 640, 640), 'center': (320, 320)}
        tiles = [tile]
        radii = {'s0_0': (1.0, 0.5)}  # half_central = 0.25 -> foveal zone: [160, 160, 480, 480]

        # Centered candidate -> direct
        cand_center = {
            'bbox': [300, 300, 340, 340],
            'score': 0.8,
            'source_id': 's0_0'
        }
        # Boundary candidate -> refine
        cand_edge = {
            'bbox': [20, 20, 60, 60],
            'score': 0.8,
            'source_id': 's0_0'
        }
        # Low confidence -> unrouted
        cand_weak = {
            'bbox': [300, 300, 340, 340],
            'score': 0.02,
            'source_id': 's0_0'
        }

        direct, refine, unrouted = utils.route([cand_center, cand_edge, cand_weak], tiles, radii, route_conf=0.05)
        self.assertEqual(len(direct), 1)
        self.assertEqual(direct[0]['source_id'], 's0_0')
        self.assertEqual(len(refine), 1)
        self.assertEqual(refine[0]['bbox'], [20, 20, 60, 60])
        self.assertEqual(len(unrouted), 1)

    def test_zoom_filter(self):
        win = (100, 100, 420, 420)  # 320x320 crop at (100, 100)
        width, height = 1280, 720

        # Good small detection in center
        self.assertTrue(utils.keep_zoom_detection([50, 50, 90, 90], win, width, height, max_box=160))

        # Oversized detection (exceeds max_box)
        self.assertFalse(utils.keep_zoom_detection([10, 10, 200, 200], win, width, height, max_box=160))

        # Truncated detection touching window border inside image
        self.assertFalse(utils.keep_zoom_detection([0, 50, 40, 90], win, width, height, max_box=160, edge_px=2))

    def test_centrality_nms(self):
        # Two overlapping boxes: box 0 has higher score but lower centrality; box 1 has higher centrality
        # [x1, y1, x2, y2, score, centrality]
        rows = np.array([
            [100, 100, 150, 150, 0.90, 0.10],
            [102, 102, 152, 152, 0.85, 0.95],
        ], dtype=float)

        # With centrality_weight=0.5:
        # rank0 = 0.90 * (0.5 + 0.5 * 0.10) = 0.90 * 0.55 = 0.495
        # rank1 = 0.85 * (0.5 + 0.5 * 0.95) = 0.85 * 0.975 = 0.82875
        # Box 1 outranks Box 0 and suppresses it!
        kept, suppressed = utils.centrality_nms(rows, iou_threshold=0.5, centrality_weight=0.5)
        self.assertEqual(len(kept), 1)
        self.assertAlmostEqual(kept[0][4], 0.85)
        self.assertEqual(len(suppressed), 1)

    def test_centrality_nms_suppression_details(self):
        rows = np.array([
            [100, 100, 150, 150, 0.90, 0.10],
            [102, 102, 152, 152, 0.85, 0.95],
        ], dtype=float)
        kept, _, details = utils.centrality_nms(
            rows, iou_threshold=0.5, centrality_weight=0.5, return_details=True
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(details), 2)
        self.assertFalse(details[0]["kept"])
        self.assertEqual(details[0]["suppressed_by"], 1)
        self.assertGreater(details[0]["iou_with_winner"], 0.5)
        self.assertTrue(details[1]["kept"])
        self.assertIsNone(details[1]["suppressed_by"])

    def test_global_nms_details_trace(self):
        cands = [
            {
                "bbox": [100, 100, 150, 150],
                "score": 0.90,
                "centrality": 0.10,
                "label": "person",
                "stage": "static",
                "source_id": "s0_0",
            },
            {
                "bbox": [102, 102, 152, 152],
                "score": 0.85,
                "centrality": 0.95,
                "label": "person",
                "stage": "static",
                "source_id": "s0_0",
            },
        ]
        kept, suppressed, details = utils.global_nms(
            cands,
            iou_threshold=0.5,
            centrality_weight=0.5,
            class_aware=True,
            return_details=True,
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(suppressed), 1)
        by_index = {item["index"]: item for item in details}
        self.assertFalse(by_index[0]["kept"])
        self.assertEqual(by_index[0]["suppressed_by"], 1)
        self.assertTrue(by_index[1]["kept"])

    def test_full_pipeline_mock(self):
        test_objects = [
            # Direct object in center of tile 0
            [200, 200, 240, 240, 0.85, 'person'],
            # Refinement object near border of tile 0 (centroid at 10, 10 < 21.6)
            [2, 2, 18, 18, 0.75, 'person'],
        ]
        mock_ds = MockDataset(test_objects)
        synth_img = make_coordinate_image(1280, 640)

        with mock.patch('yolf_s.pipeline.load_image', return_value=(synth_img, 'synthetic.png')):
            req = {
                'image_path': 'synthetic.png',
                'confidence': 0.25,
                'threshold': 0.45,
                'max_targets': 4,
                'target_tile_size': 320,
                'zoom_filter': True,
                'diagnostics': True,
            }
            res = pipeline.run_pipeline(req, 'person.yaml', dataset_instance=mock_ds)

            self.assertEqual(res['status'], 'success')
            self.assertEqual(res['prediction_type'], 'yolf_s')
            self.assertIn('stage_metrics', res)
            metrics = res['stage_metrics']
            self.assertEqual(metrics['variant'], 'yolf_s')
            self.assertEqual(metrics['base_pass_inference'], 0)
            self.assertGreater(metrics['static_tiles'], 0)
            self.assertGreaterEqual(metrics['direct_candidates'], 1)
            self.assertGreaterEqual(metrics['refinement_candidates'], 1)
            self.assertGreaterEqual(len(res['bounding_boxes']), 2)

            diag = res['diagnostics']
            self.assertIn('candidates', diag)
            self.assertIn('fusion', diag)
            self.assertEqual(diag['fusion']['inputs'], len(diag['candidates']))
            self.assertEqual(
                diag['fusion']['suppressed'] + diag['fusion']['nms_kept'],
                diag['fusion']['inputs'],
            )



class TestRawCandidateExport(unittest.TestCase):
    def test_base_pipeline_returns_discovery_and_grid_candidates(self):
        objects = [
            [200, 200, 240, 240, 0.85, "person"],
            [2, 2, 18, 18, 0.75, "person"],
        ]
        mock_ds = MockDataset(objects)
        synth_img = make_coordinate_image(1280, 640)
        req = {
            "image_path": "synthetic.png",
            "confidence": 0.25,
            "threshold": 0.45,
            "grid_size": 640,
            "enable_zoom": False,
            "collect_raw_candidates": True,
        }
        with mock.patch(
            "yolf.pipeline.load_image", return_value=(synth_img, "synthetic.png")
        ):
            res = base_pipeline.run_pipeline(
                req, "person.yaml", dataset_instance=mock_ds
            )

        self.assertEqual(res["status"], "success")
        candidates = res["raw_candidates"]
        self.assertTrue(candidates)
        self.assertEqual({c["source_type"] for c in candidates}, {"discovery", "grid"})
        self.assertTrue(all(c["image_id"] == "synthetic.png" for c in candidates))
        self.assertTrue(all(c["class_id"] == 0 for c in candidates))
        grid = [c for c in candidates if c["source_type"] == "grid"][0]
        self.assertGreaterEqual(grid["wx1"], 0)
        self.assertGreater(grid["wx2"], grid["wx1"])
        self.assertEqual((grid["img_w"], grid["img_h"]), (1280, 640))


if __name__ == '__main__':
    unittest.main()
