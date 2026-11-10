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
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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


if __name__ == "__main__":
    unittest.main()
