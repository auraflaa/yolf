# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

"""Allow ``python -m yolf`` to behave exactly like the ``yolf`` console script."""

import sys

from yolf.cli import main

if __name__ == "__main__":
    sys.exit(main())
