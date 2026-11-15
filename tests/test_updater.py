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

"""Tests for update checks, cache behavior, and pip upgrade commands."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from yolf import updater


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _limit: int = -1):
        return json.dumps(self._payload).encode("utf-8")


class TestUpdateChecker(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.cache = Path(self._tmp.name) / "update.json"
        self.env = patch.dict(os.environ, {"YOLF_UPDATE_CACHE": str(self.cache)})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_fetch_latest_version(self):
        with patch(
            "yolf.updater.urllib.request.urlopen",
            return_value=_FakeResponse({"info": {"version": "1.2.3"}}),
        ):
            self.assertEqual(updater.fetch_latest_version(), "1.2.3")

    def test_invalid_version_is_rejected(self):
        with patch(
            "yolf.updater.urllib.request.urlopen",
            return_value=_FakeResponse({"info": {"version": "1.0; --index-url evil"}}),
        ):
            self.assertIsNone(updater.fetch_latest_version())
        self.assertFalse(updater._is_newer("garbage", "1.0.0"))

    def test_check_for_updates_is_cached(self):
        with patch(
            "yolf.updater.get_current_version", return_value="1.0.0"
        ), patch(
            "yolf.updater.fetch_latest_version", return_value="2.0.0"
        ) as fetch:
            first = updater.check_for_updates()
            second = updater.check_for_updates()
        self.assertTrue(first.update_available)
        self.assertEqual(first.latest_version, "2.0.0")
        self.assertEqual(second.latest_version, "2.0.0")
        self.assertEqual(fetch.call_count, 1)
        self.assertTrue(self.cache.is_file())

    def test_force_bypasses_cache(self):
        with patch(
            "yolf.updater.get_current_version", return_value="1.0.0"
        ), patch(
            "yolf.updater.fetch_latest_version", return_value="2.0.0"
        ) as fetch:
            updater.check_for_updates()
            updater.check_for_updates(force=True)
        self.assertEqual(fetch.call_count, 2)

    def test_no_update_when_current(self):
        with patch(
            "yolf.updater.get_current_version", return_value="2.0.0"
        ), patch(
            "yolf.updater.fetch_latest_version", return_value="2.0.0"
        ):
            info = updater.check_for_updates()
        self.assertFalse(info.update_available)

    def test_upgrade_command_pins_target(self):
        command = updater.upgrade_command("1.2.3")
        self.assertIn("yolf==1.2.3", command)
        self.assertIn("-m", command)
        self.assertIn("pip", command)
        forced = updater.upgrade_command("1.2.3", force=True)
        self.assertIn("--force-reinstall", forced)
        self.assertIn("--no-deps", forced)

    def test_installer_detection(self):
        with patch(
            "yolf.updater.sys.executable",
            "/home/user/.local/pipx/venvs/yolf/bin/python",
        ), patch.dict(os.environ, {}, clear=True):
            self.assertEqual(updater.detect_installer(), "pipx")
        with patch(
            "yolf.updater.sys.executable",
            "/home/user/.local/share/uv/tools/yolf/bin/python",
        ), patch.dict(os.environ, {}, clear=True):
            self.assertEqual(updater.detect_installer(), "uv")

    def test_editable_install_is_detected(self):
        distribution = MagicMock()
        distribution.read_text.return_value = json.dumps(
            {"url": "file:///repo", "dir_info": {"editable": True}}
        )
        with patch("yolf.updater.importlib.metadata.distribution", return_value=distribution):
            self.assertTrue(updater.is_editable_install())

    def test_perform_update_runs_current_interpreter(self):
        completed = MagicMock(returncode=0)
        with patch("yolf.updater.is_editable_install", return_value=False), patch(
            "yolf.updater.detect_installer", return_value=None
        ), patch(
            "yolf.updater.subprocess.run", return_value=completed
        ) as run, patch(
            "yolf.updater.importlib.metadata.version", return_value="2.0.0"
        ):
            code = updater.perform_update("2.0.0", assume_yes=True)
        self.assertEqual(code, 0)
        command = run.call_args.args[0]
        self.assertIn("yolf==2.0.0", command)


if __name__ == "__main__":
    unittest.main()
