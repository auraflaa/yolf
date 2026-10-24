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

import unittest
from unittest.mock import patch
from io import StringIO
import sys
import os

# Ensure repo root and src/ are in sys.path for direct or discovered execution
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.join(_repo_root, "src")
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

try:
    from yolf.cli import main
except ImportError:
    from src.yolf.cli import main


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
        """yolf without arguments prints help."""
        saved_stdout = sys.stdout
        try:
            sys.stdout = out = StringIO()
            code = main([])
            self.assertEqual(code, 0)
            self.assertIn("usage:", out.getvalue().lower())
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
            from yolf.server import extract_hyperparameters, add_hyperparameter_args
        except ImportError:
            from src.yolf.server import extract_hyperparameters, add_hyperparameter_args
        import argparse

        parser = argparse.ArgumentParser()
        add_hyperparameter_args(parser)
        args = parser.parse_args([
            "--confidence", "0.33",
            "--grid-size", "768",
            "--no-zoom",
            "--alpha-c", "1.5",
            "--fusion", "centrality_nms",
        ])
        params = extract_hyperparameters(args)
        self.assertEqual(params["confidence"], 0.33)
        self.assertEqual(params["grid_size"], 768)
        self.assertEqual(params["enable_zoom"], False)
        self.assertEqual(params["fusion"], "centrality_nms")
        self.assertNotIn("radius", params)  # Unspecified params should be omitted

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

    def test_cli_help_contains_doc_links_and_supported_models(self):
        """yolf --help contains documentation links, supported models, and accelerators."""
        saved_stdout = sys.stdout
        try:
            sys.stdout = out = StringIO()
            with self.assertRaises(SystemExit):
                main(["--help"])
            help_text = out.getvalue()
            self.assertIn("https://auraflaa.github.io/yolf/", help_text)
            self.assertIn("Torchvision", help_text)
            self.assertIn("Ultralytics", help_text)
            self.assertIn("Hugging Face", help_text)
            self.assertIn("NVIDIA GPU", help_text)
            self.assertIn("Apple Silicon Metal", help_text)
            self.assertIn("Intel Arc", help_text)
        finally:
            sys.stdout = saved_stdout


if __name__ == "__main__":
    runner = unittest.main(exit=False)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if runner.result.wasSuccessful() else 1)
