# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

"""Unit and pipeline tests for uncertainty-guided and effective-radius tiling."""

import unittest
from unittest import mock

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from yolf import YOLF, YOLFA, YOLFS
from yolf import pipeline as base_pipeline
from yolf.api import validate_config
from yolf.cli import build_parser
from yolf.common.models import MockDetectionModel
from yolf.errors import ConfigurationError
from yolf.params import canonical_target_select, extract_hyperparameters, parse_optional_float
from yolf.presets import resolve_preset
from yolf.utils import plan_zoom_windows
from yolf_a import pipeline as a_pipeline
from yolf_s import pipeline as s_pipeline
from yolf_s import utils as s_utils


class _FakeTensor:
    def __init__(self, data):
        self._arr = np.asarray(data, dtype=np.float32).reshape(-1, 6)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


class _MockCoordDataset:
    """Deterministic coordinate-aware dataset mock for pipeline geometry checks."""

    def __init__(self, objects):
        self.objects = objects
        self.include = ["person"]
        self.names = {0: "person"}

    def label(self, idx):
        return self.names.get(idx, str(idx))

    def predict(self, image, conf=0.25, iou=0.45, **kwargs):
        dets, ratios, dwdhs = self.predict_batch([image], conf, iou, **kwargs)
        return dets, ratios[0], dwdhs[0]

    def predict_batch(self, images, conf=0.25, iou=0.45, max_det=None):
        dets_list = []
        ratios = [1.0] * len(images)
        dwdhs = [(0.0, 0.0)] * len(images)
        for img in images:
            ox = int(img[0, 0, 0])
            oy = int(img[0, 0, 1])
            h, w = img.shape[:2]
            matching = []
            for x1, y1, x2, y2, score, _lab in self.objects:
                if x1 >= ox and y1 >= oy and x2 <= ox + w and y2 <= oy + h and score >= conf:
                    matching.append([x1 - ox, y1 - oy, x2 - ox, y2 - oy, score, 0])
            if torch is not None:
                tensor = (
                    torch.tensor(matching, dtype=torch.float32)
                    if matching
                    else torch.empty((0, 6), dtype=torch.float32)
                )
            else:
                tensor = _FakeTensor(matching)
            dets_list.append(tensor)
        return dets_list, ratios, dwdhs


def _coord_image(width, height):
    """Image where channels 0 and 1 encode pixel (x, y) origin for <= 255px grids."""
    ys, xs = np.mgrid[0:height, 0:width]
    return np.stack([xs, ys, np.zeros_like(xs)], axis=-1).astype(np.uint8)


class TestTilingParameterContracts(unittest.TestCase):
    def test_canonical_target_select_aliases_and_errors(self):
        for raw in ("uncertain", "uncertainty", "uncertainty_guided", "uncertainty-guided", "cover"):
            self.assertEqual(canonical_target_select(raw), "uncertain")
        for raw in ("effective_radius", "effective-radius", "effective", "radius", "frs"):
            self.assertEqual(canonical_target_select(raw), "effective_radius")
        self.assertEqual(canonical_target_select("score"), "score")
        with self.assertRaises(ValueError):
            canonical_target_select("unknown_policy")

    def test_parse_optional_float(self):
        for empty in (None, "auto", "NONE", "null", ""):
            self.assertIsNone(parse_optional_float(empty))
        self.assertAlmostEqual(parse_optional_float("0.55"), 0.55)
        self.assertAlmostEqual(parse_optional_float(0.0), 0.0)

    def test_preset_and_config_validation_for_tiling_modes(self):
        preset = resolve_preset("effective_radius")
        self.assertEqual(preset["target_select"], "effective_radius")
        self.assertEqual(preset["dynamic_select"], "effective_radius")

        cfg_er = validate_config({"target_select": "effective-radius", "radius": 0.6})
        self.assertEqual(cfg_er["target_select"], "effective_radius")
        self.assertAlmostEqual(cfg_er["radius"], 0.6)

        cfg_ug = validate_config({"target_select": "uncertainty_guided"})
        self.assertEqual(cfg_ug["target_select"], "uncertain")

        cfg_s = validate_config({"target_select": "effective_radius"}, variant="s")
        self.assertEqual(cfg_s["dynamic_select"], "effective_radius")

        with self.assertRaises(ConfigurationError) as ctx_mode:
            validate_config({"target_select": "bogus"})
        self.assertEqual(ctx_mode.exception.code, "INVALID_TARGET_SELECT")

        for bad_radius in (-0.1, 1.2):
            with self.assertRaises(ConfigurationError) as ctx_rad:
                validate_config({"radius": bad_radius})
            self.assertEqual(ctx_rad.exception.code, "INVALID_RADIUS")

    def test_cli_accepts_both_tiling_policies(self):
        parser = build_parser()
        args_er = parser.parse_args(["predict", "img.jpg", "--target-select", "effective-radius", "--radius", "0.5"])
        params_er = extract_hyperparameters(args_er)
        self.assertEqual(params_er["target_select"], "effective_radius")
        self.assertAlmostEqual(params_er["radius"], 0.5)

        args_ug = parser.parse_args(["predict", "img.jpg", "--target-select", "uncertainty-guided"])
        params_ug = extract_hyperparameters(args_ug)
        self.assertEqual(params_ug["target_select"], "uncertain")

        args_s = parser.parse_args(["predict", "img.jpg", "-V", "s", "--dynamic-select", "effective-radius"])
        params_s = extract_hyperparameters(args_s)
        self.assertEqual(params_s["dynamic_select"], "effective_radius")


class TestPlacedTileEffectiveRadiusFix(unittest.TestCase):
    @staticmethod
    def _make_det(x1, y1, x2, y2, score):
        return {
            "label": "person",
            "score": score,
            "orig_bbox": [x1, y1, x2, y2],
            "obj_scale": max(x2 - x1, y2 - y1) / 640.0,
        }

    def test_excludes_queued_detections_within_placed_zoom_tile_radius_not_bbox(self):
        # Object A is tiny (10x10 at center 505, 505) -> zoom tile is (345, 345, 665, 665).
        # At radius=0.85, placed-tile foveal zone is [369, 369, 641, 641].
        # Object B at (585, 585) lies OUTSIDE A's 10x10 bbox [500..510], so the old
        # bbox-based bug failed to suppress it; inside the placed zoom tile it MUST be excluded.
        # Object C at (655, 655) lies OUTSIDE [369, 369, 641, 641] and keeps its own tile.
        dets = [
            self._make_det(500, 500, 510, 510, 0.90),
            self._make_det(580, 580, 590, 590, 0.80),
            self._make_det(650, 650, 660, 660, 0.70),
        ]
        wins, info = plan_zoom_windows(
            dets,
            dets,
            width=1000,
            height=1000,
            target_tile=320,
            budget=8,
            target_select="effective_radius",
            manual_radius=0.85,
            frs_dynamic=True,
        )
        self.assertEqual(info["target_select"], "effective_radius")
        self.assertEqual(wins, [(345, 345, 665, 665), (495, 495, 815, 815)])

    def test_boundary_shifted_zoom_tile_suppresses_in_shifted_foveal_zone(self):
        # Near corner (15, 15): placed zoom window shifts to (0, 0, 320, 320), center (160, 160).
        # With radius=0.85, suppression zone is [24, 24, 296, 296].
        # Detection at (255, 255) is far from [10, 10, 20, 20] yet inside the placed tile zone.
        dets = [
            self._make_det(10, 10, 20, 20, 0.95),
            self._make_det(250, 250, 260, 260, 0.85),
        ]
        wins, _ = plan_zoom_windows(
            dets,
            dets,
            width=1000,
            height=1000,
            target_tile=320,
            budget=8,
            target_select="effective_radius",
            manual_radius=0.85,
        )
        self.assertEqual(wins, [(0, 0, 320, 320)])

    def test_constant_radius_override_is_not_overwritten_by_frs_dynamic(self):
        # Constant radius=0.2 around placed 320x320 tile at (345..665) has zone [473..537].
        # Object B at (585, 585) MUST NOT be suppressed when radius=0.2 even with frs_dynamic=True.
        dets = [
            self._make_det(500, 500, 510, 510, 0.90),
            self._make_det(580, 580, 590, 590, 0.80),
        ]
        for mode in ("effective_radius", "score"):
            wins, _ = plan_zoom_windows(
                dets,
                dets,
                width=1000,
                height=1000,
                target_tile=320,
                budget=8,
                target_select=mode,
                manual_radius=0.2,
                frs_dynamic=True,
            )
            self.assertEqual(len(wins), 2, msg=mode)

    def test_adaptive_effective_radius_not_clobbered_by_frs_dynamic_when_selected(self):
        # Large-ish population average scale drives adaptive effective radius small via alpha * avg_scale.
        # Under target_select='effective_radius' and frs_dynamic=True, the density-adaptive radius
        # (and not per-object 1 - obj_w / tile) must govern suppression.
        # Box A (4x4 centered at 502, 502) gets a 320x320 zoom tile at (342..662);
        # Box B centered at (570, 570) is 68 px away -> needs radius >= 68/160 = 0.425
        # to be suppressed. Large objects pull mean scale up so adaptive effective
        # radius drops to the 0.1 floor (<= 0.425) and MUST NOT suppress B, whereas
        # per-object 1 - obj_w/tile (0.9875) under frs_dynamic would wrongly suppress B.
        dets = [
            self._make_det(500, 500, 504, 504, 0.95),
            self._make_det(566, 566, 574, 574, 0.90),
            self._make_det(800, 800, 1400, 1400, 0.70),
            self._make_det(800, 800, 1400, 1400, 0.65),
            self._make_det(800, 800, 1400, 1400, 0.60),
        ]
        wins_er, _ = plan_zoom_windows(
            dets,
            dets,
            width=1600,
            height=1600,
            target_tile=320,
            budget=8,
            target_select="effective_radius",
            ocl="image",
            alpha_c=1.0,
            manual_radius=None,
            frs_dynamic=True,
        )
        # Adaptive radius ~ 0.334 -> zone half-span ~ 53.4 px (< 68 px), so B at (570, 570) IS NOT suppressed.
        self.assertGreaterEqual(len(wins_er), 2)
        self.assertEqual(wins_er[0], (342, 342, 662, 662))
        self.assertEqual(wins_er[1], (410, 410, 730, 730))

    def test_uncertainty_guided_and_effective_radius_diverge_on_confident_vs_uncertain_priors(self):
        # Two tight confident small objects (score 0.9, 0.8) + no uncertain priors.
        dets = [
            self._make_det(500, 500, 520, 520, 0.90),
            self._make_det(580, 580, 600, 600, 0.80),
        ]
        wins_unc, info_unc = plan_zoom_windows(
            dets, dets, 1000, 1000, 320, 8, target_select="uncertain"
        )
        self.assertEqual(info_unc["target_select"], "uncertain")
        self.assertEqual(wins_unc, [])

        wins_er, info_er = plan_zoom_windows(
            dets, dets, 1000, 1000, 320, 8, target_select="effective_radius", manual_radius=0.85
        )
        self.assertEqual(info_er["target_select"], "effective_radius")
        self.assertEqual(len(wins_er), 1)


class TestEndToEndDualTilingPipelines(unittest.TestCase):
    def test_base_and_a_pipelines_support_both_tiling_modes(self):
        # Two high-confidence small boxes whose centers (106, 106) and (146, 146)
        # lie inside one 120x120 placed zoom tile (46..166) at radius=0.85
        # (zone 55..157) yet outside at radius=0.2 (zone 94..118).
        objects = [
            [100, 100, 112, 112, 0.90, "person"],
            [140, 140, 152, 152, 0.85, "person"],
        ]
        synth = _coord_image(250, 250)
        mock_ds = _MockCoordDataset(objects)

        for mod, load_target in (
            (base_pipeline, "yolf.pipeline.load_image"),
            (a_pipeline, "yolf_a.pipeline.load_image"),
        ):
            with mock.patch(load_target, return_value=(synth, "synthetic.png")):
                res_unc = mod.run_pipeline(
                    {
                        "image_path": "synthetic.png",
                        "confidence": 0.25,
                        "threshold": 0.45,
                        "target_select": "uncertain",
                        "grid_size": 250,
                        "target_tile_size": 120,
                    },
                    "person.yaml",
                    dataset_instance=mock_ds,
                )
            self.assertEqual(res_unc["status"], "success")
            self.assertEqual(res_unc["stage_metrics"]["target_select"], "uncertain")
            self.assertEqual(res_unc["stage_metrics"]["targeted_tiles"], 0)

            with mock.patch(load_target, return_value=(synth, "synthetic.png")):
                res_er_wide = mod.run_pipeline(
                    {
                        "image_path": "synthetic.png",
                        "confidence": 0.25,
                        "threshold": 0.45,
                        "target_select": "effective_radius",
                        "radius": 0.85,
                        "grid_size": 250,
                        "target_tile_size": 120,
                    },
                    "person.yaml",
                    dataset_instance=mock_ds,
                )
            self.assertEqual(res_er_wide["status"], "success")
            self.assertEqual(res_er_wide["stage_metrics"]["target_select"], "effective_radius")
            self.assertEqual(res_er_wide["stage_metrics"]["targeted_tiles"], 1)

            with mock.patch(load_target, return_value=(synth, "synthetic.png")):
                res_er_narrow = mod.run_pipeline(
                    {
                        "image_path": "synthetic.png",
                        "confidence": 0.25,
                        "threshold": 0.45,
                        "target_select": "effective_radius",
                        "radius": 0.2,
                        "grid_size": 250,
                        "target_tile_size": 120,
                    },
                    "person.yaml",
                    dataset_instance=mock_ds,
                )
            self.assertEqual(res_er_narrow["status"], "success")
            self.assertEqual(res_er_narrow["stage_metrics"]["target_select"], "effective_radius")
            self.assertEqual(res_er_narrow["stage_metrics"]["targeted_tiles"], 2)

    def test_yolf_s_dynamic_windows_and_pipeline_support_effective_radius(self):
        refine = [
            {"bbox": [40, 40, 50, 50], "score": 0.90},
            {"bbox": [90, 90, 100, 100], "score": 0.80},
        ]
        wins = s_utils.dynamic_windows(
            refine, width=640, height=640, crop=320, budget=4, method="effective_radius", frs_radius=0.85
        )
        self.assertEqual(len(wins), 1)

        synth = np.zeros((240, 240, 3), dtype=np.uint8)
        mock_ds = _MockCoordDataset([[2, 2, 18, 18, 0.80, "person"]])
        with mock.patch("yolf_s.pipeline.load_image", return_value=(synth, "synthetic.png")):
            res = s_pipeline.run_pipeline(
                {
                    "image_path": "synthetic.png",
                    "confidence": 0.25,
                    "threshold": 0.45,
                    "dynamic_select": "effective_radius",
                    "radius": 0.7,
                    "tile_size": 240,
                    "target_tile_size": 120,
                },
                "person.yaml",
                dataset_instance=mock_ds,
            )
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["stage_metrics"]["dynamic_select"], "effective_radius")
        self.assertAlmostEqual(res["stage_metrics"]["frs_radius"], 0.7, places=4)

    def test_public_api_base_a_s_expose_both_tiling_modes(self):
        img = np.zeros((256, 256, 3), dtype=np.uint8)
        mock_boxes = [
            {"box": [40, 40, 55, 55], "score": 0.35, "label": "person", "class_id": 0},
            {"box": [48, 48, 63, 63], "score": 0.30, "label": "person", "class_id": 0},
        ]
        for cls, key in ((YOLF, "target_select"), (YOLFA, "target_select"), (YOLFS, "dynamic_select")):
            for mode in ("uncertain", "effective_radius"):
                det = cls(
                    model=MockDetectionModel(mock_boxes=mock_boxes),
                    device="cpu",
                    confidence=0.2,
                    **{key: mode, "radius": 0.65},
                )
                self.assertEqual(det.target_select, mode)
                self.assertAlmostEqual(det.radius, 0.65)
                res = det.predict(img)
                self.assertEqual(res.config[key], mode)
                self.assertAlmostEqual(res.config["radius"], 0.65)


if __name__ == "__main__":
    unittest.main()
