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

"""WSGI entrypoint used by the container images.

``create_app`` reads ``YOLF_VARIANT``, ``YOLF_MODEL``, ``YOLF_DEVICE``, and the
server security environment variables, so the same image serves all three
variants by changing container environment variables.
"""

from yolf.server import create_app

app = create_app()
