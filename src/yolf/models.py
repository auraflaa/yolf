# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for the full license text.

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
    Detectron2Adapter,
    GenericPyTorchDetectionAdapter,
    HuggingFaceModelAdapter,
    MMDetectionAdapter,
    MockDetectionModel,
    RFDETRDetectionAdapter,
    RoboflowInferenceAdapter,
    TorchvisionDetectionAdapter,
    UltralyticsModelAdapter,
    create_model_adapter,
    normalize_detection_output,
)

__all__ = [
    "BaseDetectionModel",
    "CallableDetectionAdapter",
    "Detectron2Adapter",
    "GenericPyTorchDetectionAdapter",
    "HuggingFaceModelAdapter",
    "MMDetectionAdapter",
    "MockDetectionModel",
    "RFDETRDetectionAdapter",
    "RoboflowInferenceAdapter",
    "TorchvisionDetectionAdapter",
    "UltralyticsModelAdapter",
    "create_model_adapter",
    "normalize_detection_output",
]
