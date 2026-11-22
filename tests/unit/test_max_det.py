import unittest

import numpy as np

from yolf.common.models import UltralyticsModelAdapter
from yolf_a.predictor import Dataset as YOLFADataset
from yolf_s.predictor import Dataset as YOLFSDataset


class _FakeUltralyticsModel:
    task = "detect"
    names = {0: "person"}

    def __init__(self):
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(dict(kwargs))
        return []


class _FakeCallableModel:
    def __init__(self):
        self.calls = []

    def __call__(self, images, **kwargs):
        self.calls.append(dict(kwargs))
        return []


class MaxDetForwardingTest(unittest.TestCase):
    def test_backend_option_is_forwarded(self):
        model = _FakeUltralyticsModel()
        adapter = UltralyticsModelAdapter(model=model, device="cpu", max_det=500)
        adapter.predict_batch([np.zeros((8, 8, 3), dtype=np.uint8)], conf=0.25)
        self.assertEqual(model.calls[-1].get("max_det"), 500)

    def test_call_override_wins(self):
        model = _FakeUltralyticsModel()
        adapter = UltralyticsModelAdapter(model=model, device="cpu", max_det=500)
        adapter.predict_batch(
            [np.zeros((8, 8, 3), dtype=np.uint8)], conf=0.25, max_det=300
        )
        self.assertEqual(model.calls[-1].get("max_det"), 300)

    def test_absent_option_keeps_upstream_default(self):
        model = _FakeUltralyticsModel()
        adapter = UltralyticsModelAdapter(model=model, device="cpu")
        adapter.predict_batch([np.zeros((8, 8, 3), dtype=np.uint8)], conf=0.25)
        self.assertNotIn("max_det", model.calls[-1])


class VariantPredictorMaxDetTest(unittest.TestCase):
    def _dataset(self, cls):
        dataset = cls.__new__(cls)
        dataset.model = _FakeCallableModel()
        dataset.device = "cpu"
        import torch

        dataset.torch_device = torch.device("cpu")
        return dataset

    def test_yolf_a_forwards_max_det(self):
        dataset = self._dataset(YOLFADataset)
        dataset.predict_batch(
            [np.zeros((8, 8, 3), dtype=np.uint8)], conf=0.25, max_det=500
        )
        self.assertEqual(dataset.model.calls[-1].get("max_det"), 500)

    def test_yolf_s_forwards_max_det(self):
        dataset = self._dataset(YOLFSDataset)
        dataset.predict_batch(
            [np.zeros((8, 8, 3), dtype=np.uint8)], conf=0.25, max_det=500
        )
        self.assertEqual(dataset.model.calls[-1].get("max_det"), 500)

    def test_variants_omit_max_det_when_unset(self):
        for cls in (YOLFADataset, YOLFSDataset):
            dataset = self._dataset(cls)
            dataset.predict_batch(
                [np.zeros((8, 8, 3), dtype=np.uint8)], conf=0.25
            )
            self.assertNotIn("max_det", dataset.model.calls[-1], cls.__module__)


if __name__ == "__main__":
    unittest.main()
