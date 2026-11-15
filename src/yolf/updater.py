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

"""Self-update checks and pip upgrades for YOLF.

The updater is intentionally small and standard-library first.  It checks the
PyPI JSON API, caches the answer for a day, and upgrades the *current Python
environment* through ``python -m pip``.  It never touches a system Python or a
different virtual environment.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional

from packaging.version import InvalidVersion, Version

PYPI_JSON_URL = "https://pypi.org/pypi/yolf/json"
DEFAULT_TIMEOUT_SECONDS = 2.5
DEFAULT_CACHE_TTL_SECONDS = 24 * 60 * 60


class UpdateInfo(NamedTuple):
    """Result of an update check."""

    current_version: str
    latest_version: str
    update_available: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "current_version": self.current_version,
            "latest_version": self.latest_version,
            "update_available": self.update_available,
        }


def get_current_version() -> str:
    """Return the installed or source-checkout YOLF version."""
    from yolf import __version__

    return str(__version__)


def update_cache_path() -> Path:
    """Return the per-user update-check cache path."""
    override = os.environ.get("YOLF_UPDATE_CACHE")
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / "yolf" / "update.json"
        return Path.home() / "AppData" / "Local" / "yolf" / "update.json"
    base = os.environ.get("XDG_CACHE_HOME")
    if base:
        return Path(base) / "yolf" / "update.json"
    return Path.home() / ".cache" / "yolf" / "update.json"


def _cache_ttl() -> int:
    try:
        return int(os.environ.get("YOLF_UPDATE_CACHE_TTL", DEFAULT_CACHE_TTL_SECONDS))
    except (TypeError, ValueError):
        return DEFAULT_CACHE_TTL_SECONDS


def _is_newer(latest: str, current: str) -> bool:
    try:
        return Version(latest) > Version(current)
    except InvalidVersion:
        return False


def _read_cache() -> Optional[Dict[str, Any]]:
    path = update_cache_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def _write_cache(data: Dict[str, Any]) -> None:
    path = update_cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    except OSError:
        pass


def clear_update_cache() -> None:
    """Remove the cached update result."""
    try:
        update_cache_path().unlink(missing_ok=True)
    except OSError:
        pass


def fetch_latest_version(timeout: float = DEFAULT_TIMEOUT_SECONDS) -> Optional[str]:
    """Read the latest release version from the PyPI JSON API.

    Returns ``None`` when the network is unavailable, the response is malformed,
    or the project is not published yet.  Update checks must never break normal
    inference.
    """
    current = get_current_version()
    request = urllib.request.Request(
        os.environ.get("YOLF_PYPI_JSON_URL", PYPI_JSON_URL),
        headers={"User-Agent": f"yolf/{current} (update-check)"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read(1_000_000).decode("utf-8"))
        version = payload.get("info", {}).get("version")
        if not version:
            return None
        candidate = str(version).strip()
        Version(candidate)
        return candidate
    except InvalidVersion:
        return None
    except (
        urllib.error.URLError,
        TimeoutError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ):
        return None


def check_for_updates(
    force: bool = False, timeout: float = DEFAULT_TIMEOUT_SECONDS
) -> Optional[UpdateInfo]:
    """Check PyPI for a newer YOLF release.

    A successful check is cached for ``YOLF_UPDATE_CACHE_TTL`` seconds (24 hours
    by default).  ``force=True`` bypasses the cache.  Returning ``None`` means
    the check could not be performed, not that the package is current.
    """
    current = get_current_version()

    if not force:
        cached = _read_cache()
        if cached and cached.get("cached_current") == current:
            timestamp = cached.get("timestamp", 0)
            try:
                fresh = (time.time() - float(timestamp)) < _cache_ttl()
            except (TypeError, ValueError):
                fresh = False
            if fresh:
                latest = str(cached.get("latest_version") or "")
                try:
                    Version(latest)
                except InvalidVersion:
                    latest = ""
                if latest:
                    return UpdateInfo(current, latest, _is_newer(latest, current))

    latest = fetch_latest_version(timeout=timeout)
    if latest is None:
        return None

    info = UpdateInfo(current, latest, _is_newer(latest, current))
    _write_cache(
        {
            "cached_current": current,
            "latest_version": latest,
            "update_available": info.update_available,
            "timestamp": time.time(),
        }
    )
    return info


def is_editable_install() -> bool:
    """Return whether YOLF is installed from an editable local checkout."""
    try:
        distribution = importlib.metadata.distribution("yolf")
        raw = distribution.read_text("direct_url.json")
        if not raw:
            return False
        data = json.loads(raw)
        return bool(data.get("dir_info", {}).get("editable"))
    except (importlib.metadata.PackageNotFoundError, OSError, ValueError):
        return False


def detect_installer() -> Optional[str]:
    """Detect environment managers that should own the upgrade."""
    executable = sys.executable.replace("\\", "/").lower()
    if "/pipx/venvs/" in executable:
        return "pipx"
    pipx_home = os.environ.get("PIPX_HOME", "").replace("\\", "/").lower()
    if pipx_home and executable.startswith(pipx_home.rstrip("/") + "/"):
        return "pipx"
    if "/uv/tools/" in executable:
        return "uv"
    uv_tools = os.environ.get("UV_TOOL_DIR", "").replace("\\", "/").lower()
    if uv_tools and executable.startswith(uv_tools.rstrip("/") + "/"):
        return "uv"
    return None


def upgrade_command(
    target_version: Optional[str] = None, *, force: bool = False
) -> list[str]:
    """Build the pip command used by :func:`perform_update`."""
    if target_version:
        Version(str(target_version))
        spec = f"yolf=={target_version}"
    else:
        spec = "yolf"
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--upgrade",
        "--disable-pip-version-check",
        "--no-input",
    ]
    if force:
        command.extend(["--force-reinstall", "--no-deps"])
    command.append(spec)
    return command


def perform_update(
    target_version: Optional[str] = None,
    *,
    assume_yes: bool = False,
    force: bool = False,
) -> int:
    """Upgrade YOLF in the current environment using pip.

    Returns ``0`` on success, ``1`` on a pip failure, and ``2`` when the
    installation is an editable checkout that must be updated through git.
    """
    if is_editable_install():
        print(
            "YOLF is installed from an editable checkout. Update it with:\n"
            "  git pull\n"
            "  python -m pip install -e ."
        )
        return 2

    installer = detect_installer()
    if installer == "pipx":
        print("YOLF appears to be managed by pipx. Update it with:\n  pipx upgrade yolf")
        return 2
    if installer == "uv":
        print("YOLF appears to be managed by uv. Update it with:\n  uv tool upgrade yolf")
        return 2

    if not assume_yes:
        if not sys.stdin.isatty():
            print("Refusing to update a non-interactive environment. Re-run with --yes.")
            return 2
        target = target_version or "the latest release"
        answer = input(f"Upgrade yolf to {target} in this environment? [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            print("Update cancelled.")
            return 0

    command = upgrade_command(target_version, force=force)
    print("Updating YOLF with:")
    print("  " + " ".join(command))
    try:
        completed = subprocess.run(command, check=False)
    except OSError as exc:
        print(f"Could not start pip: {exc}")
        return 1
    if completed.returncode != 0:
        return 1

    clear_update_cache()
    try:
        installed = importlib.metadata.version("yolf")
    except importlib.metadata.PackageNotFoundError:
        installed = "unknown"
    print(f"YOLF update completed (installed: {installed}).")
    return 0
