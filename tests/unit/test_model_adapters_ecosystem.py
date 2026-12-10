from types import SimpleNamespace
import sys
import numpy as np
import pytest
import torch

from yolf.common.exceptions import ConfigurationError, MissingDependencyError
from yolf.models import (
    Detectron2Adapter,
    MMDetectionAdapter,
    RFDETRDetectionAdapter,
    RoboflowInferenceAdapter,
    create_model_adapter,
    normalize_detection_output,
)


def test_normalize_supervision_detections():
    sv = SimpleNamespace(
        xyxy=np.array([[10, 20, 50, 60], [1, 2, 3, 4]], dtype=np.float32),
        confidence=np.array([0.85, 0.10], dtype=np.float32),
        class_id=np.array([2, 0], dtype=np.int32),
        data={"class_name": ["car", "person"]},
    )
    out = normalize_detection_output([sv], [(100, 100)], conf_threshold=0.25)
    assert len(out) == 1 and len(out[0]) == 1
    assert out[0][0]["label"] == "car"
    assert out[0][0]["class_id"] == 2
    assert out[0][0]["box"] == [10.0, 20.0, 50.0, 60.0]


def test_normalize_roboflow_predictions():
    resp = SimpleNamespace(
        predictions=[
            SimpleNamespace(x=50.0, y=60.0, width=20.0, height=40.0, confidence=0.9, class_id=1, class_name="drone"),
            SimpleNamespace(x=10.0, y=10.0, width=4.0, height=4.0, confidence=0.05, class_id=0, class_name="noise"),
        ]
    )
    out = normalize_detection_output([resp], [(100, 100)], conf_threshold=0.25)
    assert len(out[0]) == 1
    assert out[0][0]["box"] == [40.0, 40.0, 60.0, 80.0]
    assert out[0][0]["label"] == "drone"


def test_normalize_mmdet_and_detectron2():
    mmdet_sample = SimpleNamespace(
        pred_instances=SimpleNamespace(
            bboxes=torch.tensor([[10.0, 10.0, 30.0, 40.0]]),
            scores=torch.tensor([0.75]),
            labels=torch.tensor([0]),
        )
    )
    out_mm = normalize_detection_output([mmdet_sample], [(100, 100)], conf_threshold=0.25, class_names=["ship"])
    assert out_mm[0][0]["label"] == "ship"

    d2_inst = SimpleNamespace(
        pred_boxes=SimpleNamespace(tensor=torch.tensor([[5.0, 5.0, 25.0, 35.0]])),
        scores=torch.tensor([0.8]),
        pred_classes=torch.tensor([0]),
    )
    out_d2 = normalize_detection_output([{"instances": d2_inst}], [(100, 100)], conf_threshold=0.25, class_names=["boat"])
    assert out_d2[0][0]["label"] == "boat"
    out_d2_bare = normalize_detection_output([d2_inst], [(100, 100)], conf_threshold=0.25, class_names=["boat"])
    assert out_d2_bare[0][0]["box"] == [5.0, 5.0, 25.0, 35.0]


def test_rfdetr_adapter_converts_bgr_to_rgb():
    seen = {}

    class FakeRFDETR:
        class_names = ["vehicle"]

        def predict(self, pil_img, threshold=0.25):
            seen["arr"] = np.asarray(pil_img)
            seen["threshold"] = threshold
            return SimpleNamespace(
                xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                confidence=np.array([0.9], dtype=np.float32),
                class_id=np.array([0], dtype=np.int32),
            )

    FakeRFDETR.__module__ = "rfdetr.detr"
    adapter = create_model_adapter(FakeRFDETR(), device="cpu")
    assert isinstance(adapter, RFDETRDetectionAdapter)

    bgr = np.zeros((8, 8, 3), dtype=np.uint8)
    bgr[..., 0] = 255  # B=255, G=0, R=0
    res = adapter.predict(bgr, conf=0.3)
    assert seen["arr"][0, 0].tolist() == [0, 0, 255]  # converted to RGB
    assert seen["threshold"] == 0.3
    assert res[0][0]["label"] == "vehicle"


def test_roboflow_mmdet_detectron2_adapters(monkeypatch):
    class FakeRFModel:
        def infer(self, img, confidence=0.25):
            return [
                SimpleNamespace(
                    predictions=[
                        SimpleNamespace(x=20.0, y=20.0, width=10.0, height=10.0, confidence=0.8, class_id=0, class_name="tank")
                    ]
                )
            ]

    FakeRFModel.__module__ = "inference.models.yolo"
    rf_adapter = create_model_adapter(FakeRFModel(), device="cpu")
    assert isinstance(rf_adapter, RoboflowInferenceAdapter)
    assert rf_adapter.predict(np.zeros((32, 32, 3), dtype=np.uint8), conf=0.25)[0][0]["label"] == "tank"

    # MMDet v2 list-of-arrays via fake mmdet.apis.inference_detector
    fake_apis = SimpleNamespace(
        init_detector=lambda cfg, ckpt, device="cpu": None,
        inference_detector=lambda model, img: [np.array([[1.0, 2.0, 11.0, 12.0, 0.9]], dtype=np.float32)],
    )
    monkeypatch.setitem(sys.modules, "mmdet", SimpleNamespace(apis=fake_apis))
    monkeypatch.setitem(sys.modules, "mmdet.apis", fake_apis)

    class FakeMMModel:
        dataset_meta = {"classes": ["pedestrian"]}

    FakeMMModel.__module__ = "mmdet.models.detectors.faster_rcnn"
    mm_adapter = create_model_adapter(FakeMMModel(), device="cpu")
    assert isinstance(mm_adapter, MMDetectionAdapter)
    assert mm_adapter.predict(np.zeros((32, 32, 3), dtype=np.uint8), conf=0.25)[0][0]["label"] == "pedestrian"

    class FakeD2Predictor:
        metadata = SimpleNamespace(thing_classes=["cyclist"])

        def __call__(self, img):
            return {
                "instances": SimpleNamespace(
                    pred_boxes=SimpleNamespace(tensor=torch.tensor([[2.0, 3.0, 12.0, 13.0]])),
                    scores=torch.tensor([0.7]),
                    pred_classes=torch.tensor([0]),
                )
            }

    FakeD2Predictor.__module__ = "detectron2.engine.defaults"
    d2_adapter = create_model_adapter(FakeD2Predictor(), device="cpu")
    assert isinstance(d2_adapter, Detectron2Adapter)
    assert d2_adapter.predict(np.zeros((32, 32, 3), dtype=np.uint8), conf=0.25)[0][0]["label"] == "cyclist"


def test_string_prefixes_and_missing_deps(monkeypatch):
    monkeypatch.delitem(sys.modules, "rfdetr", raising=False)
    with pytest.raises(MissingDependencyError):
        create_model_adapter("rfdetr:base", device="cpu")

    with pytest.raises(ConfigurationError):
        create_model_adapter("rfdetr:base", backend="onnxruntime", device="cpu")
