# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from io import StringIO
from unittest.mock import patch

from yolf.cli import main


class TestCLI(unittest.TestCase):

    def test_cli_version(self):
        """yolf --version prints version string and exits cleanly."""
        saved_stdout = sys.stdout
        try:
            sys.stdout = out = StringIO()
            code = main(["--version"])
            self.assertEqual(code, 0)
            self.assertIn("yolf", out.getvalue().lower())
        finally:
            sys.stdout = saved_stdout

    def test_cli_env(self):
        """yolf --env runs hardware diagnostics without error."""
        saved_stdout = sys.stdout
        try:
            sys.stdout = out = StringIO()
            code = main(["--env"])
            self.assertEqual(code, 0)
            self.assertIn("Execution Environment Diagnostics", out.getvalue())
        finally:
            sys.stdout = saved_stdout

    def test_cli_help(self):
        """yolf without arguments prints the navigation overview."""
        saved_stdout = sys.stdout
        try:
            sys.stdout = out = StringIO()
            with patch("yolf.cli_ui._interactive", return_value=False):
                code = main([])
            self.assertEqual(code, 0)
            text = out.getvalue()
            self.assertIn("YOLF", text)
            self.assertIn("yolf predict", text)
            self.assertIn("yolf update", text)
            self.assertNotIn("usage: yolf", text.lower())
        finally:
            sys.stdout = saved_stdout

    def test_cli_help_flag_is_concise(self):
        """--help returns zero and renders the navigation without argparse noise."""
        saved_stdout = sys.stdout
        try:
            sys.stdout = out = StringIO()
            code = main(["--help"])
            self.assertEqual(code, 0)
            text = out.getvalue()
            self.assertIn("Quick start", text)
            self.assertIn("yolf help <topic>", text)
            self.assertNotIn("usage: yolf", text.lower())
        finally:
            sys.stdout = saved_stdout

    def test_cli_interactive_navigation(self):
        """The primary menu navigates to a topic and exits cleanly."""
        saved_stdout = sys.stdout
        try:
            sys.stdout = out = StringIO()
            with patch("yolf.cli_ui._interactive", return_value=True), patch(
                "yolf.cli_ui._show_update_notice"
            ), patch(
                "yolf.cli_ui.Prompt.ask", side_effect=["2", "q"]
            ), patch("builtins.input", return_value=""):
                code = main([])
            self.assertEqual(code, 0)
            self.assertIn("Detect", out.getvalue())
        finally:
            sys.stdout = saved_stdout

    def test_cli_help_topic_runtime(self):
        """yolf help runtime documents edge backends without the full flag dump."""
        saved_stdout = sys.stdout
        try:
            sys.stdout = out = StringIO()
            code = main(["help", "runtime"])
            self.assertEqual(code, 0)
            text = out.getvalue()
            self.assertIn("ONNX Runtime", text)
            self.assertIn("TensorRT", text)
            self.assertIn("Rockchip RKNN", text)
        finally:
            sys.stdout = saved_stdout

    def test_cli_update_check_json(self):
        """yolf update --check --json emits a clean status object."""
        from yolf.updater import UpdateInfo

        info = UpdateInfo("0.0.1", "0.1.0", True)
        saved_stdout = sys.stdout
        try:
            sys.stdout = out = StringIO()
            with patch("yolf.updater.check_for_updates", return_value=info), patch(
                "yolf.updater.get_current_version", return_value="0.0.1"
            ):
                code = main(["update", "--check", "--json"])
            self.assertEqual(code, 0)
            payload = json.loads(out.getvalue())
            self.assertTrue(payload["update_available"])
            self.assertEqual(payload["latest_version"], "0.1.0")
        finally:
            sys.stdout = saved_stdout

    def test_cli_serve_hyperparameter_flags(self):
        """yolf serve --help displays all algorithmic hyperparameter flags."""
        saved_stdout = sys.stdout
        try:
            sys.stdout = out = StringIO()
            with self.assertRaises(SystemExit):
                main(["serve", "--help"])
            help_text = out.getvalue()
            self.assertIn("--confidence", help_text)
            self.assertIn("--grid-size", help_text)
            self.assertIn("--zoom-size", help_text)
            self.assertIn("--enable-zoom", help_text)
            self.assertIn("--no-zoom", help_text)
            self.assertIn("--alpha-c", help_text)
            self.assertIn("--fusion", help_text)
            self.assertIn("--centrality-mode", help_text)
        finally:
            sys.stdout = saved_stdout

    def test_cli_extract_hyperparameters(self):
        """Verify extract_hyperparameters extracts only specified CLI flags."""
        try:
            from yolf.server import add_hyperparameter_args, extract_hyperparameters
        except ImportError:
            from yolf.server import add_hyperparameter_args, extract_hyperparameters
        import argparse

        parser = argparse.ArgumentParser()
        add_hyperparameter_args(parser)
        args = parser.parse_args([
            "--confidence", "0.33",
            "--grid-size", "768",
            "--no-zoom",
            "--alpha-c", "1.5",
            "--fusion", "centrality_nms",
            "--max-det", "500",
        ])
        params = extract_hyperparameters(args)
        self.assertEqual(params["confidence"], 0.33)
        self.assertEqual(params["grid_size"], 768)
        self.assertEqual(params["enable_zoom"], False)
        self.assertEqual(params["fusion"], "centrality_nms")
        self.assertEqual(params["max_det"], 500)
        self.assertNotIn("radius", params)  # Unspecified params should be omitted

    def test_cli_accepts_legacy_corridor_alias(self):
        """co_v1 reaches canonical corridor validation."""
        from yolf.api import validate_config
        from yolf.cli import build_parser
        from yolf.params import extract_hyperparameters

        parser = build_parser()
        args = parser.parse_args(
            ["predict", "image.jpg", "--centrality-mode", "co_v1"]
        )
        params = extract_hyperparameters(args)
        self.assertEqual(params["gnms_mode"], "co_v1")
        config = validate_config(params, variant="base")
        self.assertEqual(config["gnms_mode"], "corridor")

    def test_cli_docs_url(self):
        """yolf docs --url prints root documentation URL."""
        saved_stdout = sys.stdout
        try:
            sys.stdout = out = StringIO()
            code = main(["docs", "--url"])
            self.assertEqual(code, 0)
            self.assertIn("https://auraflaa.github.io/yolf/", out.getvalue())
        finally:
            sys.stdout = saved_stdout

    def test_cli_docs_topic_url(self):
        """yolf docs <topic> --url prints specific documentation section URL."""
        saved_stdout = sys.stdout
        try:
            sys.stdout = out = StringIO()
            code = main(["docs", "api", "--url"])
            self.assertEqual(code, 0)
            self.assertIn("https://auraflaa.github.io/yolf/api/", out.getvalue())
        finally:
            sys.stdout = saved_stdout

    @patch("webbrowser.open")
    def test_cli_docs_flag(self, mock_open):
        """yolf --docs prints or redirects to documentation URL."""
        saved_stdout = sys.stdout
        try:
            sys.stdout = out = StringIO()
            code = main(["--docs", "cli"])
            self.assertEqual(code, 0)
            self.assertIn("https://auraflaa.github.io/yolf/cli/", out.getvalue())
            mock_open.assert_called_once_with("https://auraflaa.github.io/yolf/cli/")
        finally:
            sys.stdout = saved_stdout

    def test_cli_predict_json_is_single_envelope(self):
        """--json emits exactly one JSON envelope, even with --output."""
        detections = [
            {
                "box": [1.0, 2.0, 30.0, 40.0],
                "bbox": [1.0, 2.0, 29.0, 38.0],
                "score": 0.9,
                "label": "person",
                "class_id": 0,
                "area": 1102.0,
            }
        ]
        saved = []
        result = types.SimpleNamespace(
            metadata={
                "variant": "base",
                "device": "cpu",
                "model": "yolov8n.pt",
                "diagnostics": {"routing": []},
            },
            orig_shape=(100, 200),
            image_pixels=20000,
            count=1,
            class_counts={"person": 1},
            to_dict=lambda: detections,
            save=lambda path: saved.append(path),
            latency_ms=12.5,
            fps=80.0,
            small_objects=1,
            medium_objects=0,
            large_objects=0,
            small_object_ratio=1.0,
            mean_confidence=0.9,
            density_per_mp=50.0,
            coverage_ratio=0.05,
            tiles_evaluated=1,
            zoom_crops=0,
            total_patches=1,
        )

        def noisy_detect(**kwargs):
            print("Downloading weights [noise]")
            return result

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as handle:
            source = handle.name
        try:
            saved_stdout = sys.stdout
            try:
                sys.stdout = out = StringIO()
                with patch("yolf.cli._load_detect", return_value=(noisy_detect, lambda *a, **k: None)):
                    code = main(
                        [
                            "predict",
                            source,
                            "--model",
                            "mock.pt",
                            "--json",
                            "--output",
                            "annotated.jpg",
                        ]
                    )
            finally:
                sys.stdout = saved_stdout
        finally:
            os.unlink(source)

        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertTrue(text.lstrip().startswith("{"), msg=text)
        payload = json.loads(text)
        self.assertEqual(payload["total_detections"], 1)
        self.assertEqual(payload["labels"], ["person"])
        self.assertEqual(payload["detections"], detections)
        self.assertEqual(payload["diagnostics"], {"routing": []})
        self.assertEqual(payload["artifacts"]["annotated_image"], "annotated.jpg")
        self.assertEqual(saved, ["annotated.jpg"])

    def test_json_mode_redirects_native_stdout(self):
        """Native fd-1 writes go to stderr while --json is active."""
        repo_src = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "src")
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = repo_src + os.pathsep + env.get("PYTHONPATH", "")
        code = (
            "import os\n"
            "from yolf.cli import _redirect_native_stdout_to_stderr\n"
            "with _redirect_native_stdout_to_stderr():\n"
            "    os.write(1, b'native backend log\\n')\n"
            "print('{\"ok\": true}')\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)
        self.assertEqual(completed.stdout.strip(), '{"ok": true}')
        self.assertIn("native backend log", completed.stderr)

    def test_cli_predict_requires_model(self):
        """The CLI refuses to guess a checkpoint."""
        with patch.dict(os.environ, {"YOLF_MODEL": ""}):
            self.assertEqual(main(["predict", "image.jpg"]), 2)

    def test_cli_predict_has_device_choices(self):
        """predict --help documents every supported OpenVINO device spelling."""
        saved_stdout = sys.stdout
        try:
            sys.stdout = out = StringIO()
            with self.assertRaises(SystemExit):
                main(["predict", "--help"])
            help_text = out.getvalue()
            self.assertIn("openvino", help_text)
            self.assertIn("intel:gpu", help_text)
            self.assertIn("intel:cpu", help_text)
        finally:
            sys.stdout = saved_stdout

    def test_cli_help_contains_doc_links_and_supported_models(self):
        """The detailed help page contains docs links, models, and edge runtimes."""
        saved_stdout = sys.stdout
        try:
            sys.stdout = out = StringIO()
            code = main(["help", "all"])
            self.assertEqual(code, 0)
            help_text = out.getvalue()
            self.assertIn("https://auraflaa.github.io/yolf", help_text)
            self.assertIn("Torchvision", help_text)
            self.assertIn("Ultralytics", help_text)
            self.assertIn("Hugging Face", help_text)
            self.assertIn("TensorRT", help_text)
            self.assertIn("OpenVINO", help_text)
            self.assertIn("RKNN", help_text)
        finally:
            sys.stdout = saved_stdout

    def test_cli_predict_help_minimal_by_default_and_extended_with_flag(self):
        """predict --help is concise by default and exposes advanced flags only with -e."""
        saved_stdout = sys.stdout
        try:
            sys.stdout = out_short = StringIO()
            with self.assertRaises(SystemExit):
                main(["predict", "--help"])
            short_help = out_short.getvalue()
            self.assertIn("--extended", short_help)
            self.assertIn("--confidence", short_help)
            self.assertNotIn("--tau-sg", short_help)

            sys.stdout = out_ext = StringIO()
            with self.assertRaises(SystemExit):
                main(["predict", "--help", "-e"])
            ext_help = out_ext.getvalue()
            self.assertIn("--tau-sg", ext_help)
            self.assertIn("--base-pass-iou", ext_help)
        finally:
            sys.stdout = saved_stdout


if __name__ == "__main__":
    runner = unittest.main(exit=False)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if runner.result.wasSuccessful() else 1)
