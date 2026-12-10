import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from yolf import YOLF
from yolf.common.exceptions import ConfigurationError, InferenceError, MissingDependencyError
from yolf.models import (
    Detectron2Adapter,
    MMDetectionAdapter,
    RFDETRDetectionAdapter,
    RoboflowInferenceAdapter,
    create_model_adapter,
    normalize_detection_output,
)


def test_normalize_supervision_detections_and_rounding_alignment():
    sv = SimpleNamespace(
        xyxy=np.array([[10, 20, 50, 60], [1, 2, 3, 4], [5, 5, 15, 15]], dtype=np.float32),
        confidence=np.array([0.85, 0.24999, 0.70], dtype=np.float32),
        class_id=np.array([2, 0, 1], dtype=np.int32),
        data={"class_name": ["car", "noise", "truck"]},
    )
    # 0.24999 rounds to 0.2500 in _validate_score, so all 3 survive and labels must stay aligned.
    out = normalize_detection_output([sv], [(100, 100)], conf_threshold=0.25)
    assert [d["label"] for d in out[0]] == ["car", "noise", "truck"]

    out_strict = normalize_detection_output([sv], [(100, 100)], conf_threshold=0.5)
    assert [d["label"] for d in out_strict[0]] == ["car", "truck"]


def test_normalize_roboflow_predictions_object_dict_and_malformed():
    resp = SimpleNamespace(
        predictions=[
            SimpleNamespace(x=50.0, y=60.0, width=20.0, height=40.0, confidence=0.9, class_id=1, class_name="drone"),
            {"x": 20.0, "y": 20.0, "width": 10.0, "height": 10.0, "confidence": 0.8, "class_id": 2, "class": "uav"},
            SimpleNamespace(x=10.0, y=10.0, width=4.0, height=4.0, confidence=0.05, class_id=0, class_name="noise"),
        ]
    )
    out = normalize_detection_output([resp], [(100, 100)], conf_threshold=0.25)
    assert len(out[0]) == 2
    assert out[0][0]["box"] == [40.0, 40.0, 60.0, 80.0]
    assert out[0][0]["label"] == "drone"
    assert out[0][1]["label"] == "uav"

    bad_resp = SimpleNamespace(predictions=[{"x": 10.0}])
    with pytest.raises(InferenceError):
        normalize_detection_output([bad_resp], [(100, 100)], conf_threshold=0.25)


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


def test_rfdetr_adapter_converts_bgr_and_bgra_to_rgb():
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
    assert adapter.names == {0: "vehicle"}
    assert adapter.predict_batch([]) == []

    bgra = np.zeros((8, 8, 4), dtype=np.uint8)
    bgra[..., 0] = 255  # B
    bgra[..., 1] = 10   # G
    bgra[..., 2] = 20   # R
    bgra[..., 3] = 128  # A (must be dropped)
    res = adapter.predict_batch([bgra], conf=0.3)
    assert seen["arr"][0, 0].tolist() == [20, 10, 255]
    assert seen["threshold"] == 0.3
    assert res[0][0]["label"] == "vehicle"


def test_roboflow_mmdet_detectron2_adapters_and_yolf_pipeline(monkeypatch):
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
    assert rf_adapter.predict_batch([np.zeros((32, 32, 3), dtype=np.uint8)], conf=0.25)[0][0]["label"] == "tank"

    # MMDet v2 instance-seg 2-tuple (bbox_result, segm_result)
    fake_apis = SimpleNamespace(
        init_detector=lambda cfg, ckpt, device="cpu": None,
        inference_detector=lambda model, img: ([np.array([[1.0, 2.0, 11.0, 12.0, 0.9]], dtype=np.float32)], [[]]),
    )
    monkeypatch.setitem(sys.modules, "mmdet", SimpleNamespace(apis=fake_apis))
    monkeypatch.setitem(sys.modules, "mmdet.apis", fake_apis)

    class FakeMMModel:
        dataset_meta = {"classes": ["pedestrian"]}

    FakeMMModel.__module__ = "mmdet.models.detectors.faster_rcnn"
    mm_adapter = create_model_adapter(FakeMMModel(), device="cpu")
    assert isinstance(mm_adapter, MMDetectionAdapter)
    assert mm_adapter.names == {0: "pedestrian"}
    assert mm_adapter.predict_batch([np.zeros((32, 32, 3), dtype=np.uint8)], conf=0.25)[0][0]["label"] == "pedestrian"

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
    assert d2_adapter.names == {0: "cyclist"}

    # End-to-end through real YOLF pipeline (exercises BaseDetectionModel.__call__ -> predict_batch)
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    for ad in (rf_adapter, mm_adapter, d2_adapter):
        det = YOLF(model=ad, device="cpu")
        result = det.predict(img)
        assert result.count >= 1


def test_string_prefixes_empty_ids_and_missing_deps(monkeypatch):
    monkeypatch.delitem(sys.modules, "rfdetr", raising=False)
    with pytest.raises(MissingDependencyError):
        create_model_adapter("rfdetr:base", device="cpu")

    with pytest.raises(ConfigurationError):
        create_model_adapter("rfdetr:base", backend="onnxruntime", device="cpu")

    with pytest.raises(ConfigurationError):
        create_model_adapter("roboflow:   ", device="cpu")

    with pytest.raises(ConfigurationError):
        create_model_adapter("mmdet:   ", device="cpu")


def test_adapter_loader_exceptions_and_cli_error_formatting(monkeypatch):
    from yolf import open_docs
    from yolf.cli import _error_docs_url, _format_cli_error, resolve_docs_url
    from yolf.common.exceptions import ModelLoadError, ModelNotFoundError

    def _raise_fnf(cfg, ckpt, device="cpu"):
        raise FileNotFoundError(ckpt)

    def _raise_rt(cfg, ckpt, device="cpu"):
        raise RuntimeError("incompatible checkpoint")

    fake_mmdet_fnf = SimpleNamespace(init_detector=_raise_fnf)
    monkeypatch.setitem(sys.modules, "mmdet", SimpleNamespace(apis=fake_mmdet_fnf))
    monkeypatch.setitem(sys.modules, "mmdet.apis", fake_mmdet_fnf)
    with pytest.raises(ModelNotFoundError) as exc_fnf:
        create_model_adapter("mmdet:cfg.py::missing.pth", device="cpu")
    assert "custom-models" in exc_fnf.value.remediation

    fake_mmdet_rt = SimpleNamespace(init_detector=_raise_rt)
    monkeypatch.setitem(sys.modules, "mmdet", SimpleNamespace(apis=fake_mmdet_rt))
    monkeypatch.setitem(sys.modules, "mmdet.apis", fake_mmdet_rt)
    with pytest.raises(ModelLoadError) as exc_rt:
        create_model_adapter("mmdet:cfg.py::bad.pth", device="cpu")
    assert exc_rt.value.details["config"] == "cfg.py"

    assert _error_docs_url("RFDETR_INFERENCE_FAILED").endswith("guide/custom-models/")
    assert _error_docs_url("BACKEND_REQUIRES_PATH").endswith("guide/backend-validation/")
    formatted = _format_cli_error(exc_rt.value)
    assert "Details: config='cfg.py'" in formatted

    assert resolve_docs_url("sahi").endswith("guide/yolf-vs-sahi/")
    assert resolve_docs_url("agent-skill").endswith("guide/agent-skill/")
    assert open_docs("examples").endswith("examples/")
