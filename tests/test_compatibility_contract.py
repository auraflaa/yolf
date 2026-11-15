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

"""Tests for the compatibility promises documented in README.md.

These tests are deliberately about public contracts, not implementation
details.  They run in the full CI environment and skip the optional checks
when the detection/server extras are not installed.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main_help_code() -> int:
    from yolf.cli import main

    with contextlib.redirect_stdout(io.StringIO()):
        return main(["help", "runtime"])


class PackagingContractTests(unittest.TestCase):
    def test_requires_python_and_classifiers(self):
        try:
            import tomllib
        except ImportError:  # pragma: no cover - Python < 3.11
            self.skipTest("tomllib is only available on Python 3.11+")
        project = tomllib.loads(
            (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        )["project"]
        self.assertIn(">=3.9", project["requires-python"])
        for minor in ("3.9", "3.10", "3.11", "3.12", "3.13"):
            self.assertIn(
                f"Programming Language :: Python :: {minor}",
                project["classifiers"],
            )

    def test_documented_extras_exist(self):
        try:
            import tomllib
        except ImportError:  # pragma: no cover - Python < 3.11
            self.skipTest("tomllib is only available on Python 3.11+")
        extras = tomllib.loads(
            (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        )["project"]["optional-dependencies"]
        for extra in (
            "detect",
            "server",
            "bench",
            "hf",
            "onnx",
            "openvino",
            "directml",
            "all",
        ):
            self.assertIn(extra, extras)

    def test_cli_entry_point_exists(self):
        try:
            import tomllib
        except ImportError:  # pragma: no cover - Python < 3.11
            self.skipTest("tomllib is only available on Python 3.11+")
        scripts = tomllib.loads(
            (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        )["project"]["scripts"]
        self.assertEqual(scripts["yolf"], "yolf.cli:main")

    def test_all_variants_ship_config_and_typed_marker(self):
        for package in ("yolf", "yolf_a", "yolf_s"):
            base = ROOT / "src" / package
            self.assertTrue((base / "config.yaml").is_file(), package)
            self.assertTrue((base / "py.typed").is_file(), package)
            self.assertTrue(any((base / "data").glob("*.yaml")), package)


class PublicApiContractTests(unittest.TestCase):
    def test_lazy_exports_cover_documented_api(self):
        import yolf

        exported = set(dir(yolf))
        for name in (
            "YOLF",
            "YOLFA",
            "YOLFS",
            "DetectionResult",
            "detect",
            "predict",
            "validate_config",
        ):
            self.assertIn(name, exported)

    def test_core_import_does_not_pull_optional_stacks(self):
        code = (
            "import sys, yolf; "
            "assert 'torch' not in sys.modules, 'torch imported eagerly'; "
            "assert 'cv2' not in sys.modules, 'cv2 imported eagerly'; "
            "assert 'flask' not in sys.modules, 'flask imported eagerly'; "
            "print(yolf.__version__)"
        )
        env = os.environ.copy()
        source = str(ROOT / "src")
        env["PYTHONPATH"] = source + os.pathsep + env.get("PYTHONPATH", "")
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(result.stdout.strip())

    def test_variant_packages_import(self):
        from yolf_a import utils as utils_a
        from yolf_a.config import Config as ConfigA
        from yolf_s import utils as utils_s
        from yolf_s.config import Config as ConfigS

        self.assertTrue(callable(utils_a.calculate_centrality))
        self.assertTrue(callable(utils_s.calculate_centrality))
        self.assertIsInstance(ConfigA(), ConfigA)
        self.assertIsInstance(ConfigS(), ConfigS)


class CliContractTests(unittest.TestCase):
    def test_documented_commands_exist(self):
        from yolf.cli import build_parser

        parser = build_parser()
        actions = [
            action
            for action in parser._actions
            if isinstance(action, argparse._SubParsersAction)
        ]
        self.assertTrue(actions)
        choices = set(actions[0].choices)
        for command in ("predict", "serve", "env", "docs", "update"):
            self.assertIn(command, choices)
        # ``yolf help`` is handled before argparse, not as a subparser.
        self.assertEqual(main_help_code(), 0)

    def test_version_and_docs_are_core_commands(self):
        from yolf.cli import main

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["--version"]), 0)
        self.assertIn("yolf", out.getvalue().lower())

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["docs", "--url"]), 0)
        self.assertIn("https://auraflaa.github.io/yolf/", out.getvalue())


class BackendContractTests(unittest.TestCase):
    def test_documented_backend_aliases_are_accepted(self):
        from yolf.common.backends import BACKEND_ALIASES

        for backend in (
            "auto",
            "ultralytics",
            "onnxruntime",
            "tensorrt",
            "openvino",
            "rknn",
            "coreml",
            "directml",
            "qnn",
        ):
            self.assertIn(backend, BACKEND_ALIASES)

    def test_documented_providers_are_accepted(self):
        from yolf.common.backends import ORT_PROVIDER_ALIASES

        for provider in (
            "cpu",
            "cuda",
            "tensorrt",
            "openvino",
            "dml",
            "coreml",
            "qnn",
            "rocm",
        ):
            self.assertIn(provider, ORT_PROVIDER_ALIASES)

    def test_documented_device_strings_are_recognized(self):
        from yolf.common.device import (
            DIRECTML_DEVICE_ALIASES,
            OPENVINO_DEVICE_ALIASES,
            ROCM_DEVICE_ALIASES,
        )

        known = (
            set(OPENVINO_DEVICE_ALIASES)
            | set(ROCM_DEVICE_ALIASES)
            | set(DIRECTML_DEVICE_ALIASES)
            | {"cuda", "cuda:0", "mps", "xpu", "xpu:0", "cpu"}
        )
        for device in (
            "cuda",
            "cuda:0",
            "rocm",
            "hip",
            "amd",
            "mps",
            "xpu",
            "xpu:0",
            "openvino",
            "intel:gpu",
            "intel:cpu",
            "dml",
            "directml",
            "qualcomm",
            "adreno",
            "privateuseone:0",
            "cpu",
        ):
            self.assertTrue(
                device in known
                or device.startswith(("cuda:", "xpu:", "privateuseone:")),
                device,
            )

    def test_device_diagnostics_expose_documented_keys(self):
        try:
            from yolf.common.device import get_device_info
        except ImportError:  # pragma: no cover - core-only install
            self.skipTest("detection stack is not installed")

        info = get_device_info()
        for key in (
            "accelerator",
            "active_device",
            "device_name",
            "cuda_available",
            "rocm_available",
            "mps_available",
            "xpu_available",
            "openvino_available",
            "directml_available",
            "qualcomm_gpu_available",
            "inference_backends",
        ):
            self.assertIn(key, info)


class ServerContractTests(unittest.TestCase):
    def test_documented_routes_exist(self):
        try:
            from yolf.common.models import MockDetectionModel
            from yolf.server import create_app
        except ImportError:  # pragma: no cover - core-only install
            self.skipTest("server/detection extras are not installed")

        app = create_app(
            variant="base",
            model=MockDetectionModel(device="cpu"),
            device="cpu",
            enable_zoom=False,
        )
        routes = {rule.rule for rule in app.url_map.iter_rules()}
        for route in ("/predict", "/health", "/info", "/metrics"):
            self.assertIn(route, routes)


if __name__ == "__main__":
    unittest.main()
