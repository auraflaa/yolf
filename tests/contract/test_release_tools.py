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

"""Small checks for the maintainer release helper."""

import importlib.util
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RELEASE_SCRIPT = ROOT / "scripts" / "release.py"

if RELEASE_SCRIPT.is_file():
    SPEC = importlib.util.spec_from_file_location(
        "yolf_release_helper", RELEASE_SCRIPT
    )
    assert SPEC and SPEC.loader
    release = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(release)
else:  # installed-wheel test jobs copy only tests/
    release = None


@unittest.skipUnless(release is not None, "repository release helper is absent")
class TestReleaseHelper(unittest.TestCase):
    def test_version_strips_v_prefix(self):
        self.assertEqual(release._version("v1.2.3"), "1.2.3")

    def test_invalid_version_exits(self):
        with self.assertRaises(SystemExit):
            release._version("not-a-version")

    def test_release_parser_has_expected_commands(self):
        parser = release.build_parser()
        help_text = parser.format_help()
        for command in ("status", "check", "tag", "docker"):
            self.assertIn(command, help_text)

    def test_release_version_is_consistent_across_metadata(self):
        import yolf._version as version_module

        version = version_module.__version__
        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        fallback = re.search(r'fallback_version = "([^"]+)"', pyproject)
        self.assertIsNotNone(fallback)
        self.assertEqual(fallback.group(1), version)

        mkdocs = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
        site_version = re.search(r"^\s+version:\s*([^\s#]+)", mkdocs, re.MULTILINE)
        self.assertIsNotNone(site_version)
        self.assertEqual(site_version.group(1), version)

        citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        citation_version = re.search(r"^version:\s*\"?([^\"\s]+)", citation, re.MULTILINE)
        self.assertIsNotNone(citation_version)
        self.assertEqual(citation_version.group(1), version)

        docker_versions = set()
        for dockerfile in sorted((ROOT / "docker").glob("Dockerfile.*")):
            text = dockerfile.read_text(encoding="utf-8")
            match = re.search(r"ARG YOLF_BUILD_VERSION=([^\s]+)", text)
            self.assertIsNotNone(match, dockerfile)
            docker_versions.add(match.group(1))
        self.assertEqual(docker_versions, {version})

        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("github/v/tag/auraflaa/yolf", readme)
        self.assertIn("<image>:<version>", readme)
        self.assertIn("pypi/v/yolf", readme)
        self.assertIn("docker/v/auraflaa/yolf", readme)

    def test_docs_home_uses_native_repository_widget(self):
        index = (ROOT / "docs-src" / "index.md").read_text(encoding="utf-8")
        self.assertNotIn("img.shields.io", index)
        self.assertNotIn("github/v/tag", index)
        mkdocs = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
        self.assertIn("repo_url: https://github.com/auraflaa/yolf", mkdocs)
        self.assertIn("repo_name: auraflaa/yolf", mkdocs)


if __name__ == "__main__":
    unittest.main()
