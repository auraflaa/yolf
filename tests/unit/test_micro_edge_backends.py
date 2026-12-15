import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from yolf import YOLF
from yolf.common.backends import (
    BACKEND_ALIASES,
    backend_diagnostics,
    infer_backend_from_model,
    resolve_backend_plan,
)
from yolf.common.exceptions import MissingDependencyError, ModelNotFoundError
from yolf.models import create_model_adapter


def test_tflite_and_ncnn_backend_routing(monkeypatch, tmp_path):
    assert BACKEND_ALIASES["tflite"] == "tflite"
    assert BACKEND_ALIASES["litert"] == "tflite"
    assert BACKEND_ALIASES["edgetpu"] == "tflite"
    assert BACKEND_ALIASES["coral"] == "tflite"
    assert BACKEND_ALIASES["ncnn"] == "ncnn"

    plan_tpu = resolve_backend_plan("model.tflite", backend="edgetpu")
    assert plan_tpu.backend == "tflite"
    assert plan_tpu.device == "edgetpu"

    plan_ncnn = resolve_backend_plan("model_ncnn_model", backend="ncnn", device="vulkan")
    assert plan_ncnn.backend == "ncnn"
    assert plan_ncnn.device == "vulkan"

    # Without ai_edge_litert/tflite_runtime, .tflite falls back to ultralytics.
    monkeypatch.setattr("yolf.common.backends._module_available", lambda name: name == "ai_edge_litert")
    assert infer_backend_from_model("model.tflite") == "tflite"

    ncnn_dir = tmp_path / "yolo_ncnn_model"
    ncnn_dir.mkdir()
    (ncnn_dir / "model.ncnn.param").write_text("param", encoding="utf-8")
    (ncnn_dir / "model.ncnn.bin").write_bytes(b"\x00")
    monkeypatch.setattr("yolf.common.backends._module_available", lambda name: name == "ncnn")
    assert infer_backend_from_model(str(ncnn_dir)) == "ncnn"

    diag = backend_diagnostics()
    assert "tflite" in diag and "ncnn" in diag


def test_tflite_adapter_int8_quantized_and_edgetpu(monkeypatch, tmp_path):
    tflite_file = tmp_path / "yolo26n_int8.tflite"
    tflite_file.write_bytes(b"TFL3")
    (tmp_path / "metadata.yaml").write_text("imgsz: [64, 64]\nnames:\n  0: person\n", encoding="utf-8")

    # Normalized [0, 1] YOLO output in (1, 5, 1) quantized to int8
    # [cx=0.5, cy=0.5, w=0.25, h=0.25, score=0.9] -> scale=0.01, zp=0 -> [50, 50, 25, 25, 90]
    raw_int8 = np.array([[[50], [50], [25], [25], [90]]], dtype=np.int8)
    loaded_delegates = []

    class FakeInterpreter:
        def __init__(self, model_path, experimental_delegates=None, num_threads=None):
            self.model_path = model_path
            self.tensor_set = None

        def allocate_tensors(self):
            pass

        def get_input_details(self):
            return [{"index": 0, "dtype": np.int8, "shape": [1, 64, 64, 3], "quantization": (1.0 / 255.0, -128)}]

        def get_output_details(self):
            return [{"index": 1, "dtype": np.int8, "quantization": (0.01, 0)}]

        def set_tensor(self, idx, arr):
            assert arr.dtype == np.int8
            assert arr.shape == (1, 64, 64, 3)
            self.tensor_set = arr

        def invoke(self):
            pass

        def get_tensor(self, idx):
            return raw_int8

    def fake_load_delegate(lib_name):
        loaded_delegates.append(lib_name)
        return f"delegate:{lib_name}"

    fake_litert = SimpleNamespace(
        interpreter=SimpleNamespace(Interpreter=FakeInterpreter, load_delegate=fake_load_delegate)
    )
    monkeypatch.setitem(sys.modules, "ai_edge_litert", fake_litert)
    monkeypatch.setitem(sys.modules, "ai_edge_litert.interpreter", fake_litert.interpreter)

    adapter = create_model_adapter(str(tflite_file), backend="edgetpu")
    assert adapter.backend_name == "tflite"
    assert adapter.device == "edgetpu"
    assert len(loaded_delegates) == 1

    img = np.zeros((128, 128, 3), dtype=np.uint8)
    det = YOLF(model=adapter, device="cpu")
    result = det.predict(img)
    assert result.count >= 1
    assert result.to_dict()[0]["label"] == "person"


def test_ncnn_adapter_and_missing_files(monkeypatch, tmp_path):
    ncnn_dir = tmp_path / "yolo_ncnn_model"
    ncnn_dir.mkdir()
    with pytest.raises(ModelNotFoundError):
        create_model_adapter(str(ncnn_dir), backend="ncnn")

    (ncnn_dir / "model.ncnn.param").write_text("7767517", encoding="utf-8")
    (ncnn_dir / "model.ncnn.bin").write_bytes(b"\x00\x01")
    (ncnn_dir / "metadata.yaml").write_text("imgsz: [64, 64]\nnames:\n  0: drone\n", encoding="utf-8")

    class FakeMat:
        PixelType = SimpleNamespace(PIXEL_BGR2RGB=1)

        def __init__(self, arr):
            self.arr = arr

        @classmethod
        def from_pixels(cls, data, pixel_type, w, h):
            return cls(np.zeros((5, 1), dtype=np.float32))

        def substract_mean_normalize(self, mean, norm):
            pass

        def __array__(self, dtype=None):
            return np.array([[32.0], [32.0], [16.0], [16.0], [0.9]], dtype=np.float32)

    class FakeExtractor:
        def input(self, name, mat):
            pass

        def extract(self, name):
            return 0, FakeMat(None)

    class FakeNet:
        def __init__(self):
            self.opt = SimpleNamespace(use_vulkan_compute=False)

        def load_param(self, p):
            pass

        def load_model(self, b):
            pass

        def input_names(self):
            return ["in0"]

        def output_names(self):
            return ["out0"]

        def create_extractor(self):
            return FakeExtractor()

    fake_ncnn = SimpleNamespace(Net=FakeNet, Mat=FakeMat)
    monkeypatch.setitem(sys.modules, "ncnn", fake_ncnn)

    adapter = create_model_adapter(str(ncnn_dir), backend="ncnn")
    assert adapter.backend_name == "ncnn"
    det = YOLF(model=adapter, device="cpu")
    result = det.predict(np.zeros((128, 128, 3), dtype=np.uint8))
    assert result.count >= 1
    assert result.to_dict()[0]["label"] == "drone"


def test_tflite_missing_dependency_error(monkeypatch, tmp_path):
    tflite_file = tmp_path / "m.tflite"
    tflite_file.write_bytes(b"TFL3")
    for mod in ("ai_edge_litert", "ai_edge_litert.interpreter", "tflite_runtime", "tflite_runtime.interpreter", "tensorflow", "tensorflow.lite"):
        monkeypatch.setitem(sys.modules, mod, None)
    with pytest.raises(MissingDependencyError):
        create_model_adapter(str(tflite_file), backend="tflite")


def test_embedded_c_header_exists():
    header = Path(__file__).resolve().parents[2] / "embedded" / "yolf_micro.h"
    if not header.exists():
        pytest.skip("Source tree embedded/ directory not present in wheel-check")
    text = header.read_text(encoding="utf-8")
    assert "yolf_generate_grid" in text
    assert "yolf_gnms_fuse" in text


def test_tflite_preserves_score_and_handles_empty_output(monkeypatch, tmp_path):
    tflite_file = tmp_path / "yolo26n.tflite"
    tflite_file.write_bytes(b"TFL3")
    (tmp_path / "metadata.yaml").write_text("imgsz: [64, 64]\nnames:\n  0: car\n", encoding="utf-8")

    # Normalized [0, 1] box + score=0.90 in channel 4: score must NOT be multiplied by 64!
    outputs_to_return = [
        np.array([[[0.5], [0.5], [0.25], [0.25], [0.90]]], dtype=np.float32),
        np.zeros((1, 5, 0), dtype=np.float32),
    ]

    class FakeInterp:
        def __init__(self, model_path, **kwargs):
            self.idx = 0

        def allocate_tensors(self):
            pass

        def get_input_details(self):
            return [{"index": 0, "dtype": np.float32, "shape": [1, 64, 64, 3], "quantization": (0.0, 0)}]

        def get_output_details(self):
            return [{"index": 1, "dtype": np.float32, "quantization": (0.0, 0)}]

        def set_tensor(self, idx, arr):
            pass

        def invoke(self):
            pass

        def get_tensor(self, idx):
            val = outputs_to_return[self.idx]
            self.idx += 1
            return val

    fake_litert = SimpleNamespace(interpreter=SimpleNamespace(Interpreter=FakeInterp, load_delegate=None))
    monkeypatch.setitem(sys.modules, "ai_edge_litert", fake_litert)
    monkeypatch.setitem(sys.modules, "ai_edge_litert.interpreter", fake_litert.interpreter)

    adapter = create_model_adapter(str(tflite_file), backend="tflite")
    res = adapter.predict_batch([np.zeros((64, 64, 3), dtype=np.uint8), np.zeros((64, 64, 3), dtype=np.uint8)], conf=0.25)
    assert res[0][0]["score"] == pytest.approx(0.9, abs=1e-3)
    assert res[1] == []


def test_ncnn_nonzero_return_codes_raise(monkeypatch, tmp_path):
    from yolf.common.exceptions import InferenceError, ModelLoadError

    ncnn_dir = tmp_path / "m_ncnn"
    ncnn_dir.mkdir()
    (ncnn_dir / "m.param").write_text("7767517", encoding="utf-8")
    (ncnn_dir / "m.bin").write_bytes(b"\x00")

    class BadLoadNet:
        def load_param(self, p):
            return -1

        def load_model(self, b):
            return 0

    monkeypatch.setitem(sys.modules, "ncnn", SimpleNamespace(Net=BadLoadNet))
    with pytest.raises(ModelLoadError):
        create_model_adapter(str(ncnn_dir), backend="ncnn")

    class BadExtractEx:
        def input(self, name, mat):
            pass

        def extract(self, name):
            return -1, None

    class BadExtractNet:
        def load_param(self, p):
            return 0

        def load_model(self, b):
            return 0

        def input_names(self):
            return ["in0"]

        def output_names(self):
            return ["out0"]

        def create_extractor(self):
            return BadExtractEx()

    class FakeMat2:
        PixelType = SimpleNamespace(PIXEL_BGR2RGB=1)

        @classmethod
        def from_pixels(cls, *a):
            return cls()

        def substract_mean_normalize(self, *a):
            pass

    monkeypatch.setitem(sys.modules, "ncnn", SimpleNamespace(Net=BadExtractNet, Mat=FakeMat2))
    adapter = create_model_adapter(str(ncnn_dir), backend="ncnn")
    with pytest.raises(InferenceError):
        adapter.predict_batch([np.zeros((32, 32, 3), dtype=np.uint8)])
