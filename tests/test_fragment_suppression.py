"""Hand-computed cases for the EXP-015 helpers (yolf/utils.py:
touches_inner_edge, drop_fragments, fragment_origins)."""

import unittest

from yolf import utils


def box(x, y, w, h, s, label="person"):
    return {"label": label, "bbox": [x, y, w, h], "score": str(s)}


class TouchesInnerEdgeTests(unittest.TestCase):
    def test_interior_window(self):
        win = (640, 0, 1280, 640)  # left border is internal, top is the image border
        self.assertTrue(utils.touches_inner_edge((0, 100, 50, 300), win, 1920, 1080))     # left, internal
        self.assertFalse(utils.touches_inner_edge((100, 0, 150, 200), win, 1920, 1080))   # top = image border
        self.assertTrue(utils.touches_inner_edge((100, 500, 150, 640), win, 1920, 1080))  # bottom, internal
        self.assertFalse(utils.touches_inner_edge((100, 100, 150, 300), win, 1920, 1080))

    def test_window_on_image_corner(self):
        win = (1280, 440, 1920, 1080)  # right and bottom are image borders
        self.assertFalse(utils.touches_inner_edge((500, 500, 640, 640), win, 1920, 1080))
        self.assertTrue(utils.touches_inner_edge((0, 500, 50, 640), win, 1920, 1080))

    def test_keep_zoom_detection_unchanged(self):
        win = (400, 300, 720, 620)
        self.assertFalse(utils.keep_zoom_detection((0, 60, 30, 90), win, 1600, 900, max_box=160))
        self.assertTrue(utils.keep_zoom_detection((50, 60, 80, 90), win, 1600, 900, max_box=160))


class DropFragmentsTests(unittest.TestCase):
    BASE = box(100, 100, 80, 200, 0.8)             # trusted pedestrian, longer side 200

    def test_fragment_inside_trusted_base_is_dropped(self):
        frag = box(105, 100, 70, 90, 0.85)         # upper body, fully inside, score <= base + 0.1
        other = box(400, 100, 30, 60, 0.9)
        kept, n = utils.drop_fragments([self.BASE, frag, other], [self.BASE], 0.7, 160)
        self.assertEqual(n, 1)
        self.assertEqual(kept, [self.BASE, other])

    def test_off_conditions(self):
        frag = box(105, 100, 70, 90, 0.85)
        # base box too small to be trusted
        small = box(100, 100, 80, 150, 0.8)
        self.assertEqual(utils.drop_fragments([small, frag], [small], 0.7, 160)[1], 0)
        # base box did not survive fusion -> no anchor
        self.assertEqual(utils.drop_fragments([frag], [self.BASE], 0.7, 160)[1], 0)
        # fragment much more confident than the base box
        strong = box(105, 100, 70, 90, 0.95)
        self.assertEqual(utils.drop_fragments([self.BASE, strong], [self.BASE], 0.7, 160)[1], 0)
        # other label
        car = box(105, 100, 70, 90, 0.5, label="car")
        self.assertEqual(utils.drop_fragments([self.BASE, car], [self.BASE], 0.7, 160)[1], 0)
        # only 50% inside
        half = box(140, 100, 80, 90, 0.5)
        self.assertEqual(utils.drop_fragments([self.BASE, half], [self.BASE], 0.7, 160)[1], 0)
        self.assertEqual(utils.drop_fragments([self.BASE, half], [self.BASE], 0.5, 160)[1], 1)

    def test_anchor_matched_with_rounding(self):
        fused_base = box(101, 100, 79, 200, 0.8)   # fusion rounded the base coords by 1 px
        frag = box(105, 100, 70, 90, 0.7)
        kept, n = utils.drop_fragments([fused_base, frag], [self.BASE], 0.7, 160)
        self.assertEqual((kept, n), ([fused_base], 1))

    def test_anchor_matched_after_multi_pixel_shift(self):
        # Fusion can clip or average the base box by several pixels.  The
        # anchor match must use overlap, not coordinate equality.
        fused_base = box(106, 102, 78, 198, 0.8)
        frag = box(110, 104, 68, 88, 0.7)
        kept, n = utils.drop_fragments([fused_base, frag], [self.BASE], 0.7, 160)
        self.assertEqual((kept, n), ([fused_base], 1))


class FragmentOriginsTests(unittest.TestCase):
    def test_counts_by_origin(self):
        base = box(100, 100, 80, 200, 0.8)
        g_edge = box(105, 100, 70, 90, 0.9)
        g_in = box(110, 210, 60, 80, 0.6)
        zoom = box(120, 150, 40, 40, 0.55)
        low = box(115, 120, 50, 50, 0.3)           # below min_score: not counted
        raw = [("person", (105, 100, 70, 90), "grid", True),
               ("person", (110, 210, 60, 80), "grid", False),
               ("person", (120, 150, 40, 40), "zoom", False)]
        c = utils.fragment_origins([base, g_edge, g_in, zoom, low], [base], raw, 160)
        self.assertEqual(c, {"grid_edge": 1, "grid_inner": 1, "zoom": 1, "base": 0, "unmatched": 0})


class IsSmallerBoxContainedTests(unittest.TestCase):
    """Verify geometric box containment and equivalence between simplified and legacy conditions."""

    def test_strictly_contained(self):
        larger = [100, 100, 200, 200]
        smaller = [120, 120, 180, 180]
        self.assertTrue(utils.is_smaller_box_contained(smaller, larger))

    def test_within_pixel_tolerance(self):
        larger = [100, 100, 200, 200]
        # Extending by 2 pixels (<= threshold 2) should be accepted
        within_tolerance = [98, 98, 202, 202]
        self.assertTrue(utils.is_smaller_box_contained(within_tolerance, larger))

        # Extending by 3 pixels (> threshold 2) should be rejected
        exceeding_tolerance = [97, 100, 200, 200]
        self.assertFalse(utils.is_smaller_box_contained(exceeding_tolerance, larger))

    def test_disjoint_and_partial_boxes(self):
        larger = [100, 100, 200, 200]
        disjoint = [300, 300, 400, 400]
        partial = [150, 150, 250, 250]
        self.assertFalse(utils.is_smaller_box_contained(disjoint, larger))
        self.assertFalse(utils.is_smaller_box_contained(partial, larger))

    def test_equivalence_with_legacy_eight_conditions(self):
        """Verify that the 4-boundary logic strictly matches the 8-condition array across synthetic pairs."""
        import random

        def legacy_condition(target_box, other_box):
            larger_x1, larger_y1, larger_x2, larger_y2 = other_box[:4]
            smaller_x1, smaller_y1, smaller_x2, smaller_y2 = target_box[:4]
            pixel_diff_threshold = 2
            conditions = [
                (larger_x1 - smaller_x1) <= pixel_diff_threshold,
                (smaller_x1 - larger_x2) <= pixel_diff_threshold,
                (larger_x1 - smaller_x2) <= pixel_diff_threshold,
                (smaller_x2 - larger_x2) <= pixel_diff_threshold,
                (larger_y1 - smaller_y1) <= pixel_diff_threshold,
                (smaller_y1 - larger_y2) <= pixel_diff_threshold,
                (larger_y1 - smaller_y2) <= pixel_diff_threshold,
                (smaller_y2 - larger_y2) <= pixel_diff_threshold,
            ]
            return all(conditions)

        rng = random.Random(42)
        for _ in range(5000):
            # Generate random larger box (x1 < x2, y1 < y2)
            lx1 = rng.uniform(50, 500)
            ly1 = rng.uniform(50, 500)
            lx2 = lx1 + rng.uniform(50, 300)
            ly2 = ly1 + rng.uniform(50, 300)
            larger = [lx1, ly1, lx2, ly2]

            # Mode 1: synthetic sub-box
            if rng.random() < 0.5:
                sx1 = lx1 + rng.uniform(-5, 30)
                sy1 = ly1 + rng.uniform(-5, 30)
                sx2 = lx2 - rng.uniform(-5, 30)
                sy2 = ly2 - rng.uniform(-5, 30)
                if sx1 < sx2 and sy1 < sy2:
                    smaller = [sx1, sy1, sx2, sy2]
                else:
                    smaller = [lx1 + 5, ly1 + 5, lx2 - 5, ly2 - 5]
            else:
                # Mode 2: arbitrary box
                sx1 = rng.uniform(0, 800)
                sy1 = rng.uniform(0, 800)
                sx2 = sx1 + rng.uniform(10, 200)
                sy2 = sy1 + rng.uniform(10, 200)
                smaller = [sx1, sy1, sx2, sy2]

            actual = utils.is_smaller_box_contained(smaller, larger)
            expected = legacy_condition(smaller, larger)
            self.assertEqual(
                actual,
                expected,
                f"Mismatch for smaller={smaller}, larger={larger}: got {actual}, expected {expected}",
            )


if __name__ == "__main__":
    unittest.main()
