# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for the full license text.

"""Allow ``python -m yolf`` to behave exactly like the ``yolf`` console script."""

import sys

from yolf.cli import main

if __name__ == "__main__":
    sys.exit(main())
