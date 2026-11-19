# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

"""WSGI entrypoint used by the container images.

``create_app`` reads ``YOLF_VARIANT``, ``YOLF_MODEL``, ``YOLF_DEVICE``, and the
server security environment variables, so the same image serves all three
variants by changing container environment variables.
"""

from yolf.server import create_app

app = create_app()
