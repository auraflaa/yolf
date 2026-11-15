import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from yolf.evaluation.iou import box_iou, box_iou_matrix


class TestBoxIou(unittest.TestCase):
    def test_identical_boxes(self):
        self.assertAlmostEqual(box_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)

    def test_no_overlap(self):
        self.assertAlmostEqual(box_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)

    def test_partial_overlap(self):
        self.assertAlmostEqual(
            box_iou([0, 0, 10, 10], [5, 5, 15, 15]),
            0.142857,
            places=5,
        )

    def test_one_contains_other(self):
        # big box area=400, small box area=25, intersection=25, union=400, iou=25/400=0.0625
        self.assertAlmostEqual(
            box_iou([0, 0, 20, 20], [5, 5, 10, 10]),
            0.0625,
            places=5,
        )

    def test_zero_area(self):
        self.assertAlmostEqual(box_iou([0, 0, 0, 0], [0, 0, 10, 10]), 0.0)
        self.assertAlmostEqual(box_iou([0, 0, 5, 5], [0, 0, 0, 0]), 0.0)

    def test_negative_coords(self):
        iou = box_iou([-10, -10, 10, 10], [-5, -5, 15, 15])
        self.assertGreater(iou, 0.0)
        self.assertLess(iou, 1.0)

    def test_edge_touching(self):
        self.assertAlmostEqual(box_iou([0, 0, 10, 10], [10, 0, 20, 10]), 0.0)


class TestBoxIouMatrix(unittest.TestCase):
    def test_single_vs_single(self):
        boxes_a = np.array([[0, 0, 10, 10]])
        boxes_b = np.array([[0, 0, 10, 10]])
        result = box_iou_matrix(boxes_a, boxes_b)
        self.assertEqual(result.shape, (1, 1))
        self.assertAlmostEqual(result[0, 0], 1.0)

    def test_matrix_broadcast(self):
        boxes_a = np.array([[0, 0, 10, 10], [20, 20, 30, 30]])
        boxes_b = np.array([[0, 0, 10, 10], [20, 20, 30, 30]])
        result = box_iou_matrix(boxes_a, boxes_b)
        np.testing.assert_almost_equal(np.diag(result), [1.0, 1.0])

    def test_empty_input(self):
        result = box_iou_matrix(np.array([]).reshape(0, 4), np.array([[0, 0, 10, 10]]))
        self.assertEqual(result.shape, (0, 1))

        result = box_iou_matrix(np.array([[0, 0, 10, 10]]), np.array([]).reshape(0, 4))
        self.assertEqual(result.shape, (1, 0))


if __name__ == "__main__":
    unittest.main()
