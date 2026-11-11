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

"""Canonical centrality-kernel names.

The public kernels describe *what the score measures*, not a version number:

- ``centrality``  -- plain normalized distance from the tile center (default)
- ``projection``  -- scale-weighted projection-effective score
- ``gaussian``    -- 2D Gaussian coverage integral

Legacy research spellings, including the former corridor family, are accepted
as aliases so frozen benchmark protocols and external configurations remain
runnable. Corridor aliases resolve to ``projection`` because the two kernels
had equivalent measured behaviour.
"""

from typing import Tuple

from yolf.errors import ConfigurationError

CENTRALITY_MODES: Tuple[str, ...] = (
    "gaussian",
    "projection",
    "centrality",
)

CENTRALITY_ALIASES = {
    "pe": "projection",
    "original": "centrality",
    "base": "centrality",
    "distance": "centrality",
    # Legacy research spellings used by frozen protocols and configs.
    # Corridor aliases resolve to projection.
    "co": "projection",
    "corridor": "projection",
    "corridor_raw": "projection",
    "co_v1": "projection",
    "co_v2": "projection",
    "co_v4": "gaussian",
    "pe_v1": "projection",
    "pe_v2": "projection",
    "pe_v4": "projection",
    "projection_raw": "projection",
    "projection_soft": "projection",
}


def canonical_centrality_mode(value: str) -> str:
    """Return the canonical kernel name, or raise an actionable error."""
    mode = str(value).strip().lower().replace("-", "_")
    mode = CENTRALITY_ALIASES.get(mode, mode)
    if mode not in CENTRALITY_MODES:
        raise ConfigurationError(
            f"Unknown centrality kernel {value!r}.",
            code="INVALID_GNMS_MODE",
            details={"gnms_mode": value, "valid": list(CENTRALITY_MODES)},
            remediation=(
                "Choose one of: centrality (default), projection, or gaussian."
            ),
        )
    return mode


__all__ = ["CENTRALITY_MODES", "CENTRALITY_ALIASES", "canonical_centrality_mode"]
