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

"""Compatibility re-export of the detection model adapters.

The canonical implementation lives in :mod:`yolf.common.models`.  This module
historically duplicated a subset of those adapters and drifted out of sync
(silently downgrading ``intel:*`` devices to CPU).  It is now a thin
re-export so that ``from yolf.models import ...`` keeps working without a
second, divergent copy of the code.
"""

from yolf.common.models import (  # noqa: F401
    BaseDetectionModel,
    CallableDetectionAdapter,
    GenericPyTorchDetectionAdapter,
    HuggingFaceModelAdapter,
    MockDetectionModel,
    TorchvisionDetectionAdapter,
    UltralyticsModelAdapter,
    create_model_adapter,
    normalize_detection_output,
)

__all__ = [
    "BaseDetectionModel",
    "CallableDetectionAdapter",
    "GenericPyTorchDetectionAdapter",
    "HuggingFaceModelAdapter",
    "MockDetectionModel",
    "TorchvisionDetectionAdapter",
    "UltralyticsModelAdapter",
    "create_model_adapter",
    "normalize_detection_output",
]
