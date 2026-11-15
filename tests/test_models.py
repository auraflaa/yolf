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
Test Suite: Universal Model Adapters & Output Normalization
==========================================================
Tests model adapter wrappers, output format normalizer, task validation guards,
and multi-framework detection support (YOLO, RT-DETR, Torchvision, HF, Callables).
"""

import sys
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch
import torch.nn as nn

try:
    from yolf.common.exceptions import ConfigurationError, ModelLoadError
    from yolf.common.models import (
        BaseDetectionModel,
        CallableDetectionAdapter,
        HuggingFaceModelAdapter,
        MockDetectionModel,
        TorchvisionDetectionAdapter,
        UltralyticsModelAdapter,
        _cpu_nms_on_xpu,
        create_model_adapter,
        normalize_detection_output,
    )
except ImportError:
    from yolf.common.exceptions import ConfigurationError, ModelLoadError
    from yolf.common.models import (
        BaseDetectionModel,
        CallableDetectionAdapter,
        HuggingFaceModelAdapter,
        MockDetectionModel,
        TorchvisionDetectionAdapter,
        UltralyticsModelAdapter,
        _cpu_nms_on_xpu,
        create_model_adapter,
        normalize_detection_output,
    )


class TestModelAdapters(unittest.TestCase):

    def test_mock_detection_model(self):
        """Test MockDetectionModel batch prediction."""
        mock = MockDetectionModel(mock_boxes=[{"box": [10, 10, 50, 50], "score": 0.9, "label": "car"}])
        images = [np.zeros((100, 100, 3), dtype=np.uint8)]
        results = mock.predict_batch(images, conf=0.5)

        self.assertEqual(len(results), 1)
        self.assertEqual(len(results[0]), 1)
        self.assertEqual(results[0][0]["label"], "car")
        self.assertEqual(results[0][0]["score"], 0.9)

    def test_create_model_adapter_existing_instance(self):
        """Passing an existing BaseDetectionModel returns it directly."""
        mock = MockDetectionModel()
        adapter = create_model_adapter(mock)
        self.assertIs(adapter, mock)

    def test_create_model_adapter_callable(self):
        """Passing a python function wraps it into CallableDetectionAdapter."""
        def my_detector(images, conf=0.25):
            return [[{"box": [0, 0, 10, 10], "score": 0.8, "label": "test", "class_id": 1}]]

        adapter = create_model_adapter(my_detector)
        self.assertIsInstance(adapter, CallableDetectionAdapter)
        res = adapter.predict_batch([np.zeros((50, 50, 3), dtype=np.uint8)])
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0][0]["label"], "test")

    def test_ultralytics_task_validation_detect(self):
        """Task='detect' on Ultralytics model passes validation without error."""
        mock_ultralytics = MagicMock()
        mock_ultralytics.task = "detect"
        adapter = UltralyticsModelAdapter(mock_ultralytics)
        self.assertEqual(adapter.task, "detect")

    def test_ultralytics_task_validation_classify_raises_error(self):
        """Task='classify' on Ultralytics model triggers warning and raises ConfigurationError."""
        mock_ultralytics = MagicMock()
        mock_ultralytics.task = "classify"
        with self.assertRaises(ConfigurationError) as ctx:
            UltralyticsModelAdapter(mock_ultralytics)
        self.assertEqual(ctx.exception.code, "INVALID_MODEL_TASK")
        self.assertIn("not 'detect'", str(ctx.exception))

    def test_ultralytics_task_validation_segment_raises_error(self):
        """Task='segment' on Ultralytics model raises ConfigurationError."""
        mock_ultralytics = MagicMock()
        mock_ultralytics.task = "segment"
        with self.assertRaises(ConfigurationError) as ctx:
            UltralyticsModelAdapter(mock_ultralytics)
        self.assertEqual(ctx.exception.code, "INVALID_MODEL_TASK")

    def test_ultralytics_predict_passes_torch_device(self):
        """XPU/DirectML devices are passed as torch.device objects, not CUDA strings."""
        mock_ultralytics = MagicMock()
        mock_ultralytics.task = "detect"
        mock_ultralytics.names = {}
        mock_ultralytics.predict.return_value = []
        adapter = UltralyticsModelAdapter(mock_ultralytics, device="cpu")
        adapter.predict_batch([np.zeros((100, 100, 3), dtype=np.uint8)], conf=0.5)
        _, kwargs = mock_ultralytics.predict.call_args
        self.assertIsInstance(kwargs["device"], torch.device)
        self.assertEqual(kwargs["device"].type, "cpu")

    def test_exported_models_are_split_into_single_image_calls(self):
        """Static batch-1 ONNX/TensorRT exports must not receive a multi-image list."""
        mock_ultralytics = MagicMock()
        mock_ultralytics.task = "detect"
        mock_ultralytics.names = {}
        mock_ultralytics.predict.return_value = []
        adapter = UltralyticsModelAdapter(mock_ultralytics, device="cpu")
        adapter.model_path = "model.onnx"
        adapter.predict_batch(
            [
                np.zeros((32, 32, 3), dtype=np.uint8),
                np.zeros((32, 32, 3), dtype=np.uint8),
            ],
            conf=0.5,
        )
        self.assertEqual(mock_ultralytics.predict.call_count, 2)

    def test_cpu_nms_patch_is_scoped_and_preserves_cpu_tensors(self):
        """The XPU NMS workaround patches only during the context and leaves CPU input alone."""
        received = []

        def original(prediction, *args, **kwargs):
            received.append(prediction)
            return prediction

        fake_nms = types.ModuleType("ultralytics.utils.nms")
        fake_nms.non_max_suppression = original
        fake_utils = types.ModuleType("ultralytics.utils")
        fake_utils.nms = fake_nms
        fake_root = types.ModuleType("ultralytics")
        fake_root.utils = fake_utils

        tensor = torch.zeros(1, 84, 16)
        with patch.dict(
            sys.modules,
            {
                "ultralytics": fake_root,
                "ultralytics.utils": fake_utils,
                "ultralytics.utils.nms": fake_nms,
            },
        ):
            with _cpu_nms_on_xpu():
                self.assertIsNot(fake_nms.non_max_suppression, original)
                self.assertTrue(
                    getattr(
                        fake_nms.non_max_suppression, "_yolf_cpu_xpu_nms", False
                    )
                )
                self.assertIs(fake_nms.non_max_suppression(tensor), tensor)
                self.assertIs(received[0], tensor)
            self.assertIs(fake_nms.non_max_suppression, original)

    def test_torchvision_adapter_with_custom_detection_module(self):
        """TorchvisionDetectionAdapter runs inference with custom torch.nn.Module detector."""
        class MockDetectorModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.roi_heads = nn.Linear(1, 1)

            def forward(self, images):
                return [{
                    "boxes": torch.tensor([[10.0, 15.0, 60.0, 80.0]]),
                    "scores": torch.tensor([0.88]),
                    "labels": torch.tensor([1]),
                }]

        mod = MockDetectorModule()
        adapter = TorchvisionDetectionAdapter(mod, device="cpu")
        images = [np.zeros((100, 100, 3), dtype=np.uint8)]
        res = adapter.predict_batch(images, conf=0.5)

        self.assertEqual(len(res), 1)
        self.assertEqual(len(res[0]), 1)
        self.assertEqual(res[0][0]["score"], 0.88)
        self.assertEqual(res[0][0]["label"], "person")  # COCO class 1 is person

    def test_torchvision_adapter_rejects_classifier(self):
        """TorchvisionDetectionAdapter rejects pure classifier (has .fc without detection head)."""
        class MockClassifierModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(512, 1000)

            def forward(self, x):
                return torch.zeros((1, 1000))

        clf = MockClassifierModule()
        with self.assertRaises(ConfigurationError) as ctx:
            TorchvisionDetectionAdapter(clf, device="cpu")
        self.assertEqual(ctx.exception.code, "INVALID_MODEL_TASK")

    def test_normalize_detection_output_formats(self):
        """Test universal output normalizer across multiple formats."""
        shapes = [(100, 100)]

        # 1. Dict format (Torchvision / HF)
        dict_out = [{
            "boxes": torch.tensor([[5.0, 5.0, 25.0, 30.0]]),
            "scores": torch.tensor([0.95]),
            "labels": torch.tensor([2]),
        }]
        norm1 = normalize_detection_output(dict_out, shapes, conf_threshold=0.5, class_names={2: "bicycle"})
        self.assertEqual(len(norm1[0]), 1)
        self.assertEqual(norm1[0][0]["label"], "bicycle")
        self.assertEqual(norm1[0][0]["box"], [5.0, 5.0, 25.0, 30.0])

        # 2. Tuple format (boxes, scores, labels)
        tuple_out = [(
            np.array([[0, 0, 10, 10]]),
            np.array([0.75]),
            np.array([1]),
        )]
        norm2 = normalize_detection_output(tuple_out, shapes, conf_threshold=0.5, class_names={1: "car"})
        self.assertEqual(norm2[0][0]["label"], "car")

        # 3. Raw 2D array of shape (N, 6)
        raw_arr = [np.array([[12.0, 14.0, 40.0, 50.0, 0.85, 3.0]])]
        norm3 = normalize_detection_output(raw_arr, shapes, conf_threshold=0.5, class_names={3: "motorcycle"})
        self.assertEqual(norm3[0][0]["label"], "motorcycle")
        self.assertEqual(norm3[0][0]["score"], 0.85)

        # 4. Low confidence filtering
        raw_low_conf = [np.array([[0.0, 0.0, 10.0, 10.0, 0.15, 0.0]])]
        norm4 = normalize_detection_output(raw_low_conf, shapes, conf_threshold=0.5)
        self.assertEqual(len(norm4[0]), 0)

        # 5. A list of two detection dictionaries must not be mistaken for a
        # (boxes, scores, labels) tuple.
        records = [
            {"box": [0, 0, 10, 10], "score": 0.9, "label": "a", "class_id": 0},
            {"box": [5, 5, 15, 15], "score": 0.8, "label": "b", "class_id": 1},
        ]
        norm5 = normalize_detection_output([records], shapes, conf_threshold=0.5)
        self.assertEqual([d["label"] for d in norm5[0]], ["a", "b"])

        # 6. Hugging Face configs may serialize id2label keys as strings.
        string_names = normalize_detection_output(
            [{"boxes": np.array([[0, 0, 10, 10]]), "scores": np.array([0.9]), "labels": np.array([2])}],
            shapes,
            conf_threshold=0.5,
            class_names={"2": "bicycle"},
        )
        self.assertEqual(string_names[0][0]["label"], "bicycle")


if __name__ == "__main__":
    unittest.main()
