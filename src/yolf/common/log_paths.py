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

"""Resolve a writable, user-owned directory for YOLF log files.

Installed packages must never write inside the wheel: site-packages is often
read-only, is shared between virtual environments, and is not a valid place for
runtime state.  Resolution order:

1. ``YOLF_LOG_DIR`` (explicit opt-in).
2. ``%LOCALAPPDATA%\\yolf\\logs`` on Windows.
3. ``$XDG_STATE_HOME/yolf/logs`` (or ``~/.local/state/yolf/logs``) on POSIX.
4. ``~/.cache/yolf/logs`` as a cross-platform fallback.

Set ``YOLF_LOG_TO_FILE=0`` to disable file logging entirely.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

_ENV_DIR = "YOLF_LOG_DIR"
_ENV_ENABLE = "YOLF_LOG_TO_FILE"


def file_logging_enabled() -> bool:
    """Return whether file logging should be attempted."""
    return os.environ.get(_ENV_ENABLE, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def get_log_dir() -> Optional[Path]:
    """Return the preferred log directory, or ``None`` when file logging is off.

    The directory is created if possible.  If no candidate directory can be
    created, ``None`` is returned so callers can fall back to console logging
    instead of crashing on import.
    """
    if not file_logging_enabled():
        return None

    candidates = []
    explicit = os.environ.get(_ENV_DIR, "").strip()
    if explicit:
        candidates.append(Path(explicit).expanduser())

    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        candidates.append(Path(local_appdata) / "yolf" / "logs")

    xdg_state = os.environ.get("XDG_STATE_HOME")
    if xdg_state:
        candidates.append(Path(xdg_state).expanduser() / "yolf" / "logs")

    home = Path.home()
    candidates.append(home / ".local" / "state" / "yolf" / "logs")
    candidates.append(home / ".cache" / "yolf" / "logs")

    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".write-test"
            probe.touch(exist_ok=True)
            probe.unlink(missing_ok=True)
            return candidate
        except OSError:
            continue
    return None


def get_log_file(filename: str) -> Optional[str]:
    """Return a full log-file path, or ``None`` when file logging is unavailable."""
    directory = get_log_dir()
    safe_name = Path(str(filename)).name
    if directory is None or not safe_name:
        return None
    return str(directory / safe_name)


__all__ = ["file_logging_enabled", "get_log_dir", "get_log_file"]
