import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from yolf.evaluation.matching import match_detections


class TestMatching(unittest.TestCase):
    def test_all_true_positives(self):
        gts = {
            "img1.jpg": [
                {"label": "car", "bbox": [0, 0, 100, 100]},
                {"label": "car", "bbox": [100, 100, 200, 200]},
            ]
        }
        preds = {
            "img1.jpg": {
                "bounding_boxes": [
                    {"label": "car", "bbox": [0, 0, 100, 100], "score": 0.9},
                    {"label": "car", "bbox": [100, 100, 200, 200], "score": 0.8},
                ]
            }
        }
        result = match_detections(preds, gts)
        self.assertEqual(result["tp"], [1, 1])
        self.assertEqual(result["fp"], [0, 0])
        self.assertEqual(result["num_gt"], 2)

    def test_all_false_positives(self):
        gts = {"img1.jpg": []}
        preds = {
            "img1.jpg": {
                "bounding_boxes": [
                    {"label": "car", "bbox": [0, 0, 100, 100], "score": 0.9},
                ]
            }
        }
        result = match_detections(preds, gts)
        self.assertEqual(result["tp"], [0])
        self.assertEqual(result["fp"], [1])
        self.assertEqual(result["num_gt"], 0)

    def test_all_false_negatives(self):
        gts = {
            "img1.jpg": [
                {"label": "car", "bbox": [0, 0, 100, 100]},
            ]
        }
        preds = {"img1.jpg": {"bounding_boxes": []}}
        result = match_detections(preds, gts)
        self.assertEqual(result["tp"], [])
        self.assertEqual(result["fp"], [])
        self.assertEqual(result["num_gt"], 1)

    def test_per_class_isolation(self):
        gts = {
            "img1.jpg": [
                {"label": "car", "bbox": [0, 0, 100, 100]},
                {"label": "person", "bbox": [0, 0, 100, 100]},
            ]
        }
        preds = {
            "img1.jpg": {
                "bounding_boxes": [
                    {"label": "person", "bbox": [0, 0, 100, 100], "score": 0.9},
                    {"label": "car", "bbox": [0, 0, 100, 100], "score": 0.8},
                ]
            }
        }
        result = match_detections(preds, gts)
        self.assertEqual(result["tp"], [1, 1])
        self.assertEqual(result["fp"], [0, 0])
        self.assertEqual(result["num_gt"], 2)

    def test_multi_image(self):
        gts = {
            "a.jpg": [{"label": "car", "bbox": [0, 0, 100, 100]}],
            "b.jpg": [{"label": "car", "bbox": [0, 0, 100, 100]}],
        }
        preds = {
            "a.jpg": {"bounding_boxes": [
                {"label": "car", "bbox": [0, 0, 100, 100], "score": 0.9}
            ]},
            "b.jpg": {"bounding_boxes": [
                {"label": "car", "bbox": [0, 0, 100, 100], "score": 0.9}
            ]},
        }
        result = match_detections(preds, gts)
        self.assertEqual(result["tp"], [1, 1])
        self.assertEqual(result["num_gt"], 2)


if __name__ == "__main__":
    unittest.main()
