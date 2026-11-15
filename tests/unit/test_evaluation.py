import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from yolf.evaluation.ap import compute_map, evaluate_ap
from yolf.evaluation.iou import box_iou as calculate_iou
from yolf.evaluation.size_metrics import compute_ap_by_size


class EvaluationTest(unittest.TestCase):
    def test_calculate_iou(self):
        # 1. Identical boxes
        box1 = [10, 10, 50, 50]
        box2 = [10, 10, 50, 50]
        self.assertAlmostEqual(calculate_iou(box1, box2), 1.0)

        # 2. No overlap
        box3 = [60, 60, 100, 100]
        self.assertAlmostEqual(calculate_iou(box1, box3), 0.0)

        # 3. Partial overlap
        # box1 area = 40 * 40 = 1600
        # box4: [30, 30, 70, 70], area = 40 * 40 = 1600
        # Intersection: [30, 30, 50, 50], area = 20 * 20 = 400
        # Union: 1600 + 1600 - 400 = 2800
        # Expected IoU: 400 / 2800 = 1/7 = 0.142857
        box4 = [30, 30, 70, 70]
        self.assertAlmostEqual(calculate_iou(box1, box4), 1.0 / 7.0, places=6)

    def test_evaluate_ap_perfect_prediction(self):
        # Ground truths in xywh format
        groundtruths = {
            "img1.jpg": [
                {"label": "person", "bbox": [10, 10, 50, 50]},
                {"label": "person", "bbox": [100, 100, 50, 50]}
            ]
        }
        # Perfect predictions in xywh format
        predictions = {
            "img1.jpg": {
                "bounding_boxes": [
                    {"label": "person", "bbox": [10, 10, 40, 40], "score": 0.95},
                    {"label": "person", "bbox": [100, 100, 50, 50], "score": 0.90}
                ]
            }
        }

        ap, prec, rec, f1 = evaluate_ap(predictions, groundtruths, iou_threshold=0.5)
        self.assertAlmostEqual(ap, 1.0)
        self.assertAlmostEqual(prec, 1.0)
        self.assertAlmostEqual(rec, 1.0)
        self.assertAlmostEqual(f1, 1.0)

    def test_evaluate_ap_partially_incorrect(self):
        # Ground truths: 2 persons (xywh)
        groundtruths = {
            "img1.jpg": [
                {"label": "person", "bbox": [10, 10, 50, 50]},
                {"label": "person", "bbox": [100, 100, 50, 50]}
            ]
        }
        # Predictions: 1 TP + 1 FP + 1 missed GT (xywh)
        predictions = {
            "img1.jpg": {
                "bounding_boxes": [
                    {"label": "person", "bbox": [10, 10, 40, 40], "score": 0.9},
                    {"label": "person", "bbox": [200, 200, 50, 50], "score": 0.7}
                ]
            }
        }

        ap, prec, rec, f1 = evaluate_ap(predictions, groundtruths, iou_threshold=0.5)
        self.assertAlmostEqual(ap, 51.0 / 101.0, places=5)
        self.assertAlmostEqual(prec, 0.5)
        self.assertAlmostEqual(rec, 0.5)
        self.assertAlmostEqual(f1, 0.5)

    def test_prediction_only_image_counts_as_false_positive(self):
        predictions = {
            "pred_only.jpg": {
                "bounding_boxes": [
                    {"label": "car", "bbox": [0, 0, 10, 10], "score": 0.9}
                ]
            }
        }
        groundtruths = {
            "gt_only.jpg": [{"label": "person", "bbox": [0, 0, 10, 10]}]
        }
        metrics = compute_map(predictions, groundtruths)
        self.assertEqual(metrics["per_class"]["car"]["AP"], 0.0)

    def test_size_ap_filters_tps_by_matched_gt_size(self):
        predictions = {
            "img.jpg": {
                "bounding_boxes": [
                    {"label": "car", "bbox": [100, 100, 100, 100], "score": 0.9}
                ]
            }
        }
        groundtruths = {
            "img.jpg": [
                {"label": "car", "bbox": [0, 0, 10, 10]},
                {"label": "car", "bbox": [100, 100, 100, 100]},
            ]
        }
        result = compute_ap_by_size(predictions, groundtruths)
        self.assertEqual(result["AP_small"], 0.0)
        self.assertEqual(result["AP_large"], 1.0)

    def test_zero_area_boxes(self):
        box1 = [0, 0, 0, 0]
        box2 = [0, 0, 0, 0]
        self.assertAlmostEqual(calculate_iou(box1, box2), 0.0)

    def test_multiple_classes(self):
        groundtruths = {
            "img1.jpg": [
                {"label": "car", "bbox": [0, 0, 100, 100]},
                {"label": "person", "bbox": [50, 50, 100, 100]},
            ]
        }
        predictions = {
            "img1.jpg": {
                "bounding_boxes": [
                    {"label": "car", "bbox": [0, 0, 100, 100], "score": 0.9},
                    {"label": "person", "bbox": [50, 50, 100, 100], "score": 0.8},
                ]
            }
        }
        ap, prec, rec, f1 = evaluate_ap(predictions, groundtruths, iou_threshold=0.5)
        self.assertAlmostEqual(ap, 1.0)
        self.assertAlmostEqual(prec, 1.0)
        self.assertAlmostEqual(rec, 1.0)


if __name__ == "__main__":
    unittest.main()
