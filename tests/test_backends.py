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

"""Tests for edge backend selection and runtime adapters."""

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from yolf.common.backends import (
    backend_diagnostics,
    infer_backend_from_model,
    normalize_backend,
    normalize_provider,
    resolve_backend_plan,
)
from yolf.common.models import TensorRTModelAdapter, create_model_adapter
from yolf.common.onnx_backend import (
    ONNXRuntimeAdapter,
    RKNNLiteAdapter,
    _class_aware_nms,
    _decode_yolo_output,
    _input_shape,
    _letterbox,
    _metadata_flag,
    _parse_names,
    _xywh_to_xyxy,
)
from yolf.errors import ConfigurationError


class TestBackendSelection(unittest.TestCase):
    def test_backend_aliases(self):
        self.assertEqual(normalize_backend("ort"), "onnxruntime")
        self.assertEqual(normalize_backend("trt"), "tensorrt")
        self.assertEqual(normalize_backend("rockchip"), "rknn")
        self.assertEqual(normalize_backend("pytorch"), "ultralytics")

    def test_backend_inference_from_extension(self):
        with patch("yolf.common.backends._module_available", return_value=True):
            self.assertEqual(infer_backend_from_model("model.onnx"), "onnxruntime")
        self.assertEqual(infer_backend_from_model("model.engine"), "tensorrt")
        self.assertEqual(infer_backend_from_model("model.plan"), "tensorrt")
        self.assertEqual(infer_backend_from_model("model.rknn"), "rknn")
        self.assertEqual(infer_backend_from_model("model.pt"), "ultralytics")

    def test_unknown_backend_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            normalize_backend("quantum")

    def test_accelerator_backend_aliases_use_onnxruntime(self):
        self.assertEqual(normalize_backend("coreml"), "onnxruntime")
        self.assertEqual(normalize_backend("dml"), "onnxruntime")
        self.assertEqual(normalize_backend("qnn"), "onnxruntime")
        self.assertEqual(
            resolve_backend_plan("model.onnx", backend="coreml"),
            ("onnxruntime", "coreml", "mps"),
        )
        self.assertEqual(
            resolve_backend_plan(
                "model.onnx",
                backend="onnxruntime",
                provider="openvino",
                device="intel:cpu",
            ),
            ("onnxruntime", "openvino", "intel:cpu"),
        )

    def test_provider_aliases(self):
        self.assertEqual(normalize_provider("trt"), "tensorrt")
        self.assertEqual(normalize_provider("dml"), "directml")
        self.assertEqual(normalize_provider("CUDAExecutionProvider"), "cuda")
        self.assertEqual(normalize_provider(None, "cuda:0"), "cuda")
        self.assertEqual(normalize_provider(None, "intel:gpu"), "openvino")

    def test_backend_plan_for_edge_exports(self):
        with patch("yolf.common.backends._module_available", return_value=True):
            self.assertEqual(
                resolve_backend_plan("model.onnx"),
                ("onnxruntime", None, "auto"),
            )
        self.assertEqual(
            resolve_backend_plan("model.engine"),
            ("tensorrt", None, "cuda"),
        )
        self.assertEqual(
            resolve_backend_plan("model.rknn"),
            ("rknn", None, "rknn"),
        )
        self.assertEqual(
            resolve_backend_plan("openvino_model", backend="openvino"),
            ("openvino", None, "openvino"),
        )

    def test_tensorrt_rejects_non_cuda_device(self):
        with self.assertRaises(ConfigurationError):
            resolve_backend_plan("model.engine", backend="tensorrt", device="cpu")

    def test_diagnostics_exposes_optional_runtimes(self):
        info = backend_diagnostics()
        for name in ("ultralytics", "onnxruntime", "tensorrt", "openvino", "rknn"):
            self.assertIn(name, info)
            self.assertIn("available", info[name])
        self.assertIsInstance(info["onnxruntime"]["providers"], list)


class TestEdgeDecoding(unittest.TestCase):
    def test_letterbox_preserves_aspect_ratio(self):
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        padded, ratio, pad = _letterbox(image, (640, 640))
        self.assertEqual(padded.shape, (640, 640, 3))
        self.assertAlmostEqual(ratio, 3.2)
        self.assertEqual(pad[0], 0.0)
        self.assertGreater(pad[1], 0.0)

    def test_xywh_to_xyxy(self):
        boxes = np.array([[10.0, 20.0, 4.0, 6.0]], dtype=np.float32)
        converted = _xywh_to_xyxy(boxes)
        np.testing.assert_allclose(converted, [[8.0, 17.0, 12.0, 23.0]])

    def test_nms_class_offsets_handle_negative_boxes(self):
        """Boxes from different classes never collide after class shifting."""
        boxes = np.array(
            [[-100.0, -100.0, 100.0, 100.0], [-100.0, -100.0, 100.0, 100.0]]
        )
        scores = np.array([0.9, 0.8], dtype=np.float32)
        classes = np.array([0, 1], dtype=np.int32)
        keep = _class_aware_nms(boxes, scores, classes, 0.5, 300)
        self.assertEqual(keep.tolist(), [0, 1])

    def test_input_shape_accepts_scalar_imgsz(self):
        layout, size, batch = _input_shape((1, 3, 0, 0), 64)
        self.assertEqual(layout, "nchw")
        self.assertEqual(size, (64, 64))
        self.assertEqual(batch, 1)

    def test_decode_small_bcn_standard_output(self):
        """A standard BCN head with fewer anchors than channels is transposed."""
        output = np.zeros((1, 7, 1), dtype=np.float32)
        output[0, :4, 0] = [10.0, 10.0, 2.0, 2.0]
        output[0, 5, 0] = 0.9
        detections = _decode_yolo_output(
            output,
            conf_threshold=0.25,
            iou_threshold=0.45,
            original_shapes=[(640, 640)],
            ratios=[1.0],
            pads=[(0.0, 0.0)],
            class_names={1: "car"},
        )
        self.assertEqual(len(detections[0]), 1)
        self.assertEqual(detections[0][0]["class_id"], 1)

    def test_nms_is_class_aware(self):
        boxes = np.array(
            [
                [0.0, 0.0, 10.0, 10.0],
                [1.0, 1.0, 11.0, 11.0],
                [0.0, 0.0, 10.0, 10.0],
            ],
            dtype=np.float32,
        )
        scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        classes = np.array([0, 0, 1], dtype=np.int32)
        keep = _class_aware_nms(boxes, scores, classes, 0.5, 300)
        self.assertEqual(keep.tolist(), [0, 2])

    def test_decode_standard_output(self):
        output = np.zeros((1, 84, 8400), dtype=np.float32)
        # One box in the center of a 640x640 letterbox.
        output[0, :4, 0] = [320.0, 320.0, 32.0, 32.0]
        output[0, 4, 0] = 0.9
        detections = _decode_yolo_output(
            output,
            conf_threshold=0.25,
            iou_threshold=0.45,
            original_shapes=[(480, 640)],
            ratios=[1.0],
            pads=[(0.0, 0.0)],
            class_names={0: "car"},
            max_det=300,
        )
        self.assertEqual(len(detections[0]), 1)
        self.assertEqual(detections[0][0]["label"], "car")
        np.testing.assert_allclose(
            detections[0][0]["box"], [304.0, 304.0, 336.0, 336.0]
        )

    def test_decode_standard_two_class_bnc_output(self):
        # A standard two-class head has 4 + 2 = 6 channels.  It must not be
        # mistaken for an end-to-end [N, 6] head just because of that width.
        output = np.zeros((1, 8400, 6), dtype=np.float32)
        output[0, 0] = [320.0, 320.0, 32.0, 32.0, 0.10, 0.90]
        detections = _decode_yolo_output(
            output,
            conf_threshold=0.25,
            iou_threshold=0.45,
            original_shapes=[(480, 640)],
            ratios=[1.0],
            pads=[(0.0, 0.0)],
            class_names={0: "vehicle", 1: "pedestrian"},
            max_det=300,
        )
        self.assertEqual(len(detections[0]), 1)
        self.assertEqual(detections[0][0]["class_id"], 1)
        self.assertEqual(detections[0][0]["label"], "pedestrian")
        np.testing.assert_allclose(
            detections[0][0]["box"], [304.0, 304.0, 336.0, 336.0]
        )

    def test_decode_standard_two_class_bcn_output(self):
        output = np.zeros((1, 6, 8400), dtype=np.float32)
        output[0, :4, 0] = [320.0, 320.0, 32.0, 32.0]
        output[0, 4, 0] = 0.10
        output[0, 5, 0] = 0.90
        detections = _decode_yolo_output(
            output,
            conf_threshold=0.25,
            iou_threshold=0.45,
            original_shapes=[(480, 640)],
            ratios=[1.0],
            pads=[(0.0, 0.0)],
            class_names={0: "vehicle", 1: "pedestrian"},
            max_det=300,
        )
        self.assertEqual(len(detections[0]), 1)
        self.assertEqual(detections[0][0]["class_id"], 1)

    def test_decode_two_class_output_with_metadata_hint(self):
        output = np.zeros((1, 1, 6), dtype=np.float32)
        output[0, 0] = [320.0, 320.0, 32.0, 32.0, 0.10, 0.90]
        detections = _decode_yolo_output(
            output,
            conf_threshold=0.25,
            iou_threshold=0.45,
            original_shapes=[(480, 640)],
            ratios=[1.0],
            pads=[(0.0, 0.0)],
            class_names={0: "vehicle", 1: "pedestrian"},
            max_det=300,
            end2end_hint=False,
        )
        self.assertEqual(len(detections[0]), 1)
        self.assertEqual(detections[0][0]["class_id"], 1)
        np.testing.assert_allclose(
            detections[0][0]["box"], [304.0, 304.0, 336.0, 336.0]
        )

    def test_decode_end2end_output(self):
        output = np.zeros((1, 1, 6), dtype=np.float32)
        output[0, 0] = [10.0, 20.0, 30.0, 40.0, 0.8, 2.0]
        detections = _decode_yolo_output(
            output,
            conf_threshold=0.25,
            iou_threshold=0.45,
            original_shapes=[(100, 100)],
            ratios=[1.0],
            pads=[(0.0, 0.0)],
            class_names={2: "car"},
        )
        self.assertEqual(detections[0][0]["class_id"], 2)
        self.assertEqual(detections[0][0]["label"], "car")

    def test_parse_names(self):
        self.assertEqual(_parse_names("{0: 'person', 1: 'car'}"), {0: "person", 1: "car"})
        self.assertEqual(_parse_names(["person", "car"]), {0: "person", 1: "car"})

    def test_metadata_flag(self):
        self.assertIs(_metadata_flag({"end2end": "true"}, "end2end"), True)
        self.assertIs(_metadata_flag({"end2end": "False"}, "end2end"), False)
        self.assertIs(_metadata_flag({"end2end": "0"}, "end2end"), False)
        self.assertIsNone(_metadata_flag({}, "end2end"))


class _FakeGraphOptimizationLevel:
    ORT_DISABLE_ALL = 0
    ORT_ENABLE_BASIC = 1
    ORT_ENABLE_EXTENDED = 2
    ORT_ENABLE_ALL = 3


class _FakeSessionOptions:
    graph_optimization_level = _FakeGraphOptimizationLevel.ORT_ENABLE_ALL
    intra_op_num_threads = 0
    inter_op_num_threads = 0
    log_severity_level = 2


class _FakeInput:
    name = "images"
    shape = [1, 3, 64, 64]
    type = "tensor(float)"


class _FakeOutput:
    name = "output0"
    shape = [1, 84, 8400]


class _FakeMeta:
    custom_metadata_map = {
        "task": "detect",
        "imgsz": "[64, 64]",
        "names": "{0: 'car'}",
    }


class _FakeSession:
    def __init__(self, *_args, **_kwargs):
        self.providers = ["CPUExecutionProvider"]
        self.output = np.zeros((1, 84, 8400), dtype=np.float32)

    def get_inputs(self):
        return [_FakeInput()]

    def get_outputs(self):
        return [_FakeOutput()]

    def get_providers(self):
        return list(self.providers)

    def get_modelmeta(self):
        return _FakeMeta()

    def run(self, _names, _feed):
        return [self.output]


def _fake_onnxruntime():
    module = types.ModuleType("onnxruntime")
    module.GraphOptimizationLevel = _FakeGraphOptimizationLevel
    module.SessionOptions = _FakeSessionOptions
    module.InferenceSession = _FakeSession
    module.get_available_providers = lambda: ["CPUExecutionProvider"]
    return module


class TestONNXRuntimeAdapter(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.model = Path(self._tmp.name) / "model.onnx"
        self.model.write_bytes(b"fake-onnx")

    def test_adapter_runs_with_fake_provider(self):
        with patch.dict(sys.modules, {"onnxruntime": _fake_onnxruntime()}):
            adapter = ONNXRuntimeAdapter(str(self.model), provider="cpu")
            self.assertEqual(adapter.backend_name, "onnxruntime")
            self.assertEqual(adapter.provider, "cpu")
            self.assertEqual(adapter.names, {0: "car"})
            detections = adapter.predict_batch(
                [np.zeros((32, 32, 3), dtype=np.uint8)]
            )
        self.assertEqual(detections, [[]])

    def test_factory_routes_onnx_to_onnxruntime(self):
        with patch(
            "yolf.common.onnx_backend.ONNXRuntimeAdapter"
        ) as adapter_cls:
            adapter_cls.return_value = object()
            result = create_model_adapter(
                str(self.model), backend="onnxruntime", provider="cpu"
            )
        self.assertIs(result, adapter_cls.return_value)
        adapter_cls.assert_called_once()

    def test_factory_rejects_backend_for_callable(self):
        with self.assertRaises(ConfigurationError):
            create_model_adapter(lambda images: [], backend="onnxruntime")

    def test_ultralytics_onnx_rejects_intel_device(self):
        with self.assertRaises(ConfigurationError):
            create_model_adapter(
                str(self.model), backend="ultralytics", device="intel:gpu"
            )

    def test_openvino_backend_rejects_onnx_input(self):
        with self.assertRaises(ConfigurationError):
            create_model_adapter(
                str(self.model), backend="openvino", device="intel:cpu"
            )

    def test_tensorrt_adapter_requires_serialized_engine(self):
        with self.assertRaises(ConfigurationError):
            TensorRTModelAdapter("model.pt")


class _FakeRKNNLite:
    NPU_CORE_AUTO = 0
    NPU_CORE_0 = 1

    def __init__(self, *_args, **_kwargs):
        self.released = False

    def load_rknn(self, _path):
        return 0

    def init_runtime(self, core_mask=0):
        return 0

    def inference(self, inputs):
        return [np.zeros((1, 84, 8400), dtype=np.float32)]

    def release(self):
        self.released = True


class TestRKNNAdapter(unittest.TestCase):
    def test_adapter_uses_rknnlite_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model.rknn"
            model.write_bytes(b"fake-rknn")
            (root / "metadata.yaml").write_text(
                "task: detect\nimgsz: [64, 64]\nnames: {0: car}\n",
                encoding="utf-8",
            )
            fake_api = types.ModuleType("rknnlite.api")
            fake_api.RKNNLite = _FakeRKNNLite
            fake_rknn = types.ModuleType("rknnlite")
            fake_rknn.api = fake_api
            with patch.dict(
                sys.modules,
                {"rknnlite": fake_rknn, "rknnlite.api": fake_api},
            ):
                adapter = RKNNLiteAdapter(str(model))
                detections = adapter.predict_batch(
                    [np.zeros((32, 32, 3), dtype=np.uint8)]
                )
                adapter.close()
        self.assertEqual(adapter.device, "rknn")
        self.assertEqual(detections, [[]])


if __name__ == "__main__":
    unittest.main()
