# Copyright 2026 Anonymous Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Dependency-free tests for the installable package surface.

These tests must pass in a core-only installation (no torch, OpenCV, Flask, or
PyYAML).  They cover the lazy package root, canonical errors/parameters,
presets, and the CLI commands that are documented as lightweight.
"""

import os
import subprocess
import sys
import unittest

import yolf
from yolf.errors import (
    ConfigurationError,
    InvalidImageError,
    ModelNotFoundError,
    ServerRuntimeError,
    YOLFError,
)
from yolf.params import (
    ALIASES,
    canonical_name,
    coalesce,
    extract_params_from_dict,
    normalize_params,
    parse_param_value,
    to_bool,
)
from yolf.presets import PRESETS, list_presets, resolve_preset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")


class TestLazyPackageRoot(unittest.TestCase):
    def test_version_is_exposed_without_detection_stack(self):
        self.assertIsInstance(yolf.__version__, str)
        self.assertEqual(yolf.get_version(), yolf.__version__)

    def test_installed_metadata_matches_imported_version(self):
        """A built distribution must report the same version it was built with.

        Source checkouts that were never installed have no distribution
        metadata and are allowed to use the tracked fallback in
        ``yolf._version`` (``0.0.1``).
        """
        from importlib.metadata import PackageNotFoundError, version

        try:
            installed = version("yolf")
        except PackageNotFoundError:
            self.skipTest("yolf is not installed; source fallback version is in use")
        self.assertEqual(yolf.__version__, installed)

    def test_core_import_does_not_load_heavy_dependencies(self):
        """A fresh interpreter must import yolf without torch/cv2/flask."""
        code = (
            "import sys, yolf; "
            "assert 'torch' not in sys.modules, 'torch imported eagerly'; "
            "assert 'cv2' not in sys.modules, 'cv2 imported eagerly'; "
            "assert 'flask' not in sys.modules, 'flask imported eagerly'; "
            "print(yolf.__version__)"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = SRC_ROOT + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}",
        )

    def test_lightweight_cli_commands_work(self):
        env = dict(os.environ)
        env["PYTHONPATH"] = SRC_ROOT + os.pathsep + env.get("PYTHONPATH", "")
        for args in (["--version"], ["--help"], ["docs", "api", "--url"]):
            proc = subprocess.run(
                [sys.executable, "-m", "yolf", *args],
                capture_output=True,
                text=True,
                env=env,
                timeout=60,
            )
            self.assertEqual(
                proc.returncode,
                0,
                msg=f"args={args}\nstdout={proc.stdout!r}\nstderr={proc.stderr!r}",
            )
        proc = subprocess.run(
            [sys.executable, "-m", "yolf", "--version"],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        )
        self.assertIn(yolf.__version__, proc.stdout)


class TestCanonicalParameters(unittest.TestCase):
    def test_canonical_name_maps_historical_aliases(self):
        self.assertEqual(canonical_name("zoom_size"), "target_tile_size")
        self.assertEqual(canonical_name("overlap_ratio"), "overlap")
        self.assertEqual(canonical_name("centrality_mode"), "gnms_mode")
        self.assertEqual(canonical_name("fusion_iou_threshold"), "global_nms_threshold")
        self.assertEqual(canonical_name("conf"), "confidence")
        self.assertEqual(canonical_name("iou"), "threshold")
        self.assertEqual(canonical_name("--zoom-size"), "target_tile_size")
        self.assertEqual(canonical_name("base_pass_confidence"), "base_pass_conf")
        self.assertEqual(canonical_name("static_tile_size"), "tile_size")
        self.assertEqual(canonical_name("static_overlap"), "overlap")
        self.assertEqual(canonical_name("route_ocl"), "ocl")

    def test_canonical_spelling_wins_over_alias(self):
        normalized = normalize_params(
            {"zoom_size": 320, "target_tile_size": 640, "overlap_ratio": 0.1}
        )
        self.assertEqual(normalized["target_tile_size"], 640)
        self.assertEqual(normalized["overlap"], 0.1)
        self.assertNotIn("zoom_size", normalized)

    def test_keep_aliases_preserves_original_keys(self):
        normalized = normalize_params({"zoom_size": 320}, keep_aliases=True)
        self.assertEqual(normalized["zoom_size"], 320)
        self.assertEqual(normalized["target_tile_size"], 320)

    def test_typed_extraction(self):
        parsed = extract_params_from_dict(
            {
                "conf": "0.3",
                "zoom_size": "512",
                "enable_zoom": "false",
                "frs": "YES",
                "unknown": "ignored",
            }
        )
        self.assertEqual(parsed["confidence"], 0.3)
        self.assertEqual(parsed["target_tile_size"], 512)
        self.assertIs(parsed["enable_zoom"], False)
        self.assertIs(parsed["frs"], True)
        self.assertNotIn("unknown", parsed)

    def test_parse_param_value_preserves_bad_numbers_for_later_validation(self):
        self.assertEqual(parse_param_value("confidence", "not-a-number"), "not-a-number")
        self.assertIs(parse_param_value("routing", "0"), False)

    def test_to_bool_and_coalesce(self):
        self.assertTrue(to_bool("on"))
        self.assertFalse(to_bool(None, default=False))
        params = {"threshold": 0.3}
        merged = {"threshold": 0.9, "iou_threshold": 0.7}
        self.assertEqual(
            coalesce(params, merged, "iou_threshold", "threshold", default=0.4),
            0.3,
        )
        self.assertEqual(
            coalesce({}, merged, "iou_threshold", "threshold", default=0.4),
            0.7,
        )
        self.assertEqual(
            coalesce(
                {"threshold": 0.2, "iou_threshold": 0.8},
                merged,
                "iou_threshold",
                "threshold",
                explicit={"threshold"},
            ),
            0.2,
        )


class TestPresets(unittest.TestCase):
    def test_campaign_preset_values(self):
        preset = resolve_preset("campaign_v3")
        self.assertEqual(preset["confidence"], 0.01)
        self.assertEqual(preset["threshold"], 0.65)
        self.assertEqual(preset["base_pass_iou"], 0.25)
        self.assertEqual(preset["gnms_mode"], "projection")

    def test_campaign_aliases_resolve_to_same_operating_point(self):
        for name in ("campaign_v3", "campaign", "paper", "reproduce_v3"):
            self.assertIn(name, list_presets())
            self.assertEqual(resolve_preset(name), resolve_preset("campaign_v3"))

    def test_unknown_preset_raises_configuration_error(self):
        with self.assertRaises(ConfigurationError) as ctx:
            resolve_preset("does-not-exist")
        self.assertEqual(ctx.exception.code, "UNKNOWN_PRESET")
        self.assertIn("available", ctx.exception.details)

    def test_preset_results_are_copies(self):
        first = resolve_preset("fast")
        first["max_targets"] = 999
        self.assertEqual(PRESETS["fast"]["max_targets"], 2)


class TestErrorHierarchy(unittest.TestCase):
    def test_status_codes_and_problem_shape(self):
        cases = [
            (InvalidImageError("bad image"), 400),
            (ConfigurationError("bad config"), 400),
            (ModelNotFoundError("missing"), 404),
            (ServerRuntimeError("forbidden", status_code=403), 403),
        ]
        for err, expected_status in cases:
            self.assertIsInstance(err, YOLFError)
            self.assertEqual(err.status_code, expected_status)
            payload = err.to_dict()
            self.assertFalse(payload["success"])
            self.assertEqual(payload["status"], "error")
            self.assertIn("remediation", payload["error"])

    def test_compatibility_reexport(self):
        from yolf.common import exceptions as legacy

        self.assertIs(legacy.YOLFError, YOLFError)
        self.assertIs(legacy.ConfigurationError, ConfigurationError)


if __name__ == "__main__":
    unittest.main()
