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


if __name__ == "__main__":
    unittest.main()
