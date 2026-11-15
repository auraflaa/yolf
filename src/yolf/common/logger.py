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

"""
Robust Multi-Level Structured Logging Facility
===============================================
Provides uniform, high-fidelity logging across YOLF framework packages,
model adapters, pipelines, and REST servers.
Features:
  - Configurable log levels via environment variable `YOLF_LOG_LEVEL` (DEBUG, INFO, WARNING, ERROR).
  - Safe multi-process logging on Windows with `delay=True` TimedRotatingFileHandler.
  - Standardized timestamps and format: `[YYYY-MM-DD HH:MM:SS] [LEVEL] [LOGGER_NAME] Message`.
  - Structured helpers for request logging, model lifecycle, and telemetry.
"""

import logging
import logging.handlers
import os
import sys
import threading
import traceback
from typing import Any, Dict, Optional, Tuple

from yolf.common.log_paths import get_log_file

LOG_FILENAME = get_log_file('yolf_framework.log')

# Resolve active log level from environment
_ENV_LEVEL = os.environ.get("YOLF_LOG_LEVEL", "INFO").upper().strip()
LOG_LEVEL = getattr(logging, _ENV_LEVEL, logging.INFO)

# Standardized formatters
LOG_FORMAT = '[%(asctime)s] [%(levelname)-7s] [%(name)s] %(message)s'
DATE_FORMAT = '%Y-%m-%d %H:%M:%S'
_FORMATTER = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)
_LOGGER_LOCK = threading.Lock()


def get_logger(name: str = "yolf") -> logging.Logger:
    """
    Get or create a configured structured logger.

    Args:
        name: Hierarchical logger name (e.g. 'yolf', 'yolf.server', 'yolf.models').

    Returns:
        logging.Logger configured with console and delay-safe file handlers.
    """
    log = logging.getLogger(name)
    log.setLevel(LOG_LEVEL)

    # Avoid duplicate handlers if already configured.  The lock keeps two
    # first-use threads from installing a console/file handler each.
    with _LOGGER_LOCK:
        if not log.handlers:
            # Console handler writes to stderr so stdout stays machine-readable
            # (for example ``yolf predict --json``).
            console_handler = logging.StreamHandler(sys.stderr)
            console_handler.setFormatter(_FORMATTER)
            console_handler.setLevel(LOG_LEVEL)
            log.addHandler(console_handler)

            # File rotating handler with Windows multi-process delay protection
            if LOG_FILENAME:
                try:
                    file_handler = logging.handlers.TimedRotatingFileHandler(
                        LOG_FILENAME,
                        when="midnight",
                        backupCount=7,
                        delay=True,
                        encoding="utf-8"
                    )
                    file_handler.setFormatter(_FORMATTER)
                    file_handler.setLevel(LOG_LEVEL)
                    log.addHandler(file_handler)
                except Exception:
                    pass

    return log


def set_log_level(level: int) -> None:
    """Dynamically update global log level across handlers."""
    global LOG_LEVEL
    LOG_LEVEL = level
    for log_name in ("yolf", "yolf.server", "yolf.models", "yolf.api", "common"):
        lg = logging.getLogger(log_name)
        lg.setLevel(level)
        for h in lg.handlers:
            h.setLevel(level)


# Backward-compatible global logger
Logger = get_logger("common")


def log_exception(e: Exception, title: str = "Unhandled Exception") -> None:
    """Log an exception with reversed stack trace for deep debugging."""
    exc_type, exc_value, exc_traceback = type(e), e, e.__traceback__
    exception_data = traceback.format_exception(exc_type, exc_value, exc_traceback)
    exception_data.reverse()

    stack = traceback.format_stack()[:-2]
    stack.extend(exception_data)
    stack.reverse()

    reason = f"{title}: {e}"
    Logger.critical(reason.rstrip())
    for line in stack:
        for line_text in filter(None, line.split("\n")):
            Logger.critical(line_text)


def log_server_request(
    log: logging.Logger,
    method: str,
    path: str,
    client_ip: str,
    source_info: str,
    variant: str,
    overrides: Optional[Dict[str, Any]] = None,
) -> None:
    """Structured logging for incoming HTTP server inference requests."""
    override_str = f" overrides={overrides}" if overrides else ""
    log.info(
        f"Incoming {method} {path} | Client: {client_ip} | Source: {source_info} | "
        f"Variant: {variant}{override_str}"
    )


def log_inference_summary(
    log: logging.Logger,
    variant: str,
    shape: Optional[Tuple[int, int]],
    count: int,
    small_count: int,
    latency_ms: float,
    fps: float,
    device: str,
) -> None:
    """Structured logging for completed inference runs."""
    dim_str = f"{shape[0]}x{shape[1]}" if shape else "unknown"
    log.info(
        f"Inference Completed [{variant}] | Image: {dim_str} | Detections: {count} "
        f"(small: {small_count}) | Latency: {latency_ms:.1f}ms ({fps:.1f} FPS) | Device: {device}"
    )
