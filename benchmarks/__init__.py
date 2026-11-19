# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

"""Reproducible benchmark harness for YOLF.

The harness lives outside the installable ``yolf`` package on purpose: it
carries campaign policy, dataset paths, and result ledgers that should not be
shipped to library users.  The evaluation maths themselves remain importable
from :mod:`yolf.evaluation`.

Entry points::

    python -m benchmarks run --help
    python -m benchmarks verify
    python -m benchmarks list
    python -m benchmarks show <run_id>
    python -m benchmarks compare <run_a> <run_b>
"""

__all__ = ["provenance", "ledger", "protocols", "stats", "run", "compare"]
