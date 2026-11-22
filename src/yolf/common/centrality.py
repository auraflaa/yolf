# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

"""Canonical GNMS kernel names.

The public kernels describe *what the score measures*, not a version number:

- ``centrality``  -- plain normalized distance from the tile centre (default)
- ``projection``  -- scale-weighted projection-effective score
- ``corridor``    -- ray-corridor occupancy (far box edge)
- ``gaussian``    -- 2D Gaussian coverage integral
"""

from typing import Tuple

from yolf.errors import ConfigurationError

CENTRALITY_MODES: Tuple[str, ...] = (
    "centrality",
    "projection",
    "corridor",
    "gaussian",
)

# The only retained legacy spelling: co_v1 is the original corridor kernel.
CENTRALITY_ALIASES = {
    "co_v1": "corridor",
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
                "Choose one of: centrality (default), projection, corridor, "
                "or gaussian."
            ),
        )
    return mode


__all__ = ["CENTRALITY_MODES", "CENTRALITY_ALIASES", "canonical_centrality_mode"]
