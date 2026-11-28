# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

import unittest
from unittest.mock import patch

import yolf.common.device as dev_mod
from yolf.common.device import (
    get_default_device,
    get_device_info,
    is_mps_available,
    is_openvino_gpu_available,
    is_xpu_available,
    select_device,
    to_torch_device,
)
from yolf.errors import HardwareDeviceError

try:
    import torch
except ImportError:  # core-only test environments
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TestDeviceManagement(unittest.TestCase):

    def test_explicit_cpu(self):
        """Explicit cpu request must always return cpu."""
        self.assertEqual(select_device("cpu"), "cpu")
        self.assertEqual(select_device("CPU"), "cpu")

    def test_cuda_fallback_when_unavailable(self):
        """If CUDA is unavailable, requesting cuda should fall back to mps (if avail) or cpu."""
        with patch.object(torch.cuda, "is_available", return_value=False):
            with patch.object(dev_mod, "is_mps_available", return_value=False):
                dev = select_device("cuda")
                self.assertEqual(dev, "cpu")

    def test_cuda_selection_when_available(self):
        """If CUDA is available, requesting cuda should return cuda:0."""
        with patch.object(torch.cuda, "is_available", return_value=True):
            dev = select_device("cuda")
            self.assertEqual(dev, "cuda:0")
            dev1 = select_device("cuda:1")
            self.assertEqual(dev1, "cuda:1")

    def test_mps_fallback_when_unavailable(self):
        """If MPS is unavailable, fallback to cpu."""
        with patch.object(dev_mod, "is_mps_available", return_value=False):
            dev = select_device("mps")
            self.assertEqual(dev, "cpu")

    def test_mps_selection_when_available(self):
        """If MPS is available, returns mps."""
        with patch.object(dev_mod, "is_mps_available", return_value=True):
            dev = select_device("mps")
            self.assertEqual(dev, "mps")

    def test_xpu_selection(self):
        """Test Intel XPU selection and fallback."""
        with patch.object(dev_mod, "is_xpu_available", return_value=True):
            self.assertEqual(select_device("xpu"), "xpu:0")
        with patch.object(dev_mod, "is_xpu_available", return_value=False):
            self.assertEqual(select_device("xpu"), "cpu")

    def test_rocm_selection_and_failure(self):
        """ROCm aliases normalize to the CUDA namespace and fail loudly if absent."""
        with patch.object(dev_mod, "is_rocm_available", return_value=True):
            self.assertEqual(select_device("rocm"), "cuda:0")
            self.assertEqual(select_device("hip"), "cuda:0")
        with patch.object(dev_mod, "is_rocm_available", return_value=False):
            with self.assertRaises(HardwareDeviceError) as ctx:
                select_device("rocm")
        self.assertEqual(ctx.exception.code, "ROCM_UNAVAILABLE")
        self.assertIn("rocm", ctx.exception.remediation.lower())

    def test_directml_qualcomm_selection(self):
        """Qualcomm aliases resolve to the matching DirectML adapter."""
        fake_module = object()
        with patch.object(dev_mod, "_load_directml", return_value=fake_module):
            with patch.object(
                dev_mod,
                "get_directml_devices",
                return_value=["AMD Radeon", "Qualcomm Adreno 780"],
            ):
                self.assertEqual(select_device("dml"), "privateuseone:0")
                self.assertEqual(select_device("qualcomm"), "privateuseone:1")
                self.assertEqual(select_device("adreno"), "privateuseone:1")
                self.assertEqual(select_device("privateuseone:0"), "privateuseone:0")
                self.assertEqual(select_device("privateuseone:1"), "privateuseone:1")

    def test_qualcomm_unavailable(self):
        """A Qualcomm request fails with a targeted error when no Adreno adapter exists."""
        with patch.object(dev_mod, "_load_directml", return_value=object()):
            with patch.object(
                dev_mod, "get_directml_devices", return_value=["AMD Radeon"]
            ):
                with self.assertRaises(HardwareDeviceError) as ctx:
                    select_device("qualcomm")
        self.assertEqual(ctx.exception.code, "QUALCOMM_GPU_UNAVAILABLE")

    def test_directml_not_installed(self):
        """DirectML requests fail with installation guidance instead of CPU fallback."""
        with patch.object(dev_mod, "_load_directml", return_value=None):
            with self.assertRaises(HardwareDeviceError) as ctx:
                select_device("dml")
        self.assertEqual(ctx.exception.code, "DIRECTML_NOT_INSTALLED")
        self.assertIn("yolf[directml]", ctx.exception.remediation)

    def test_to_torch_device(self):
        """Non-OpenVINO devices become torch.device objects; Intel stays a string backend."""
        self.assertEqual(str(to_torch_device("cpu")), "cpu")
        self.assertIsNone(to_torch_device("intel:gpu"))

    def test_openvino_auto_prefers_gpu(self):
        """device='openvino' selects the OpenVINO GPU when one is present."""
        with patch.object(dev_mod, "is_openvino_available", return_value=True):
            with patch.object(dev_mod, "get_openvino_devices", return_value=["CPU", "GPU"]):
                self.assertEqual(select_device("openvino"), "intel:gpu")

    def test_openvino_auto_falls_back_to_openvino_cpu(self):
        """device='openvino' uses OpenVINO CPU, never PyTorch CPU, without a GPU."""
        with patch.object(dev_mod, "is_openvino_available", return_value=True):
            with patch.object(dev_mod, "get_openvino_devices", return_value=["CPU"]):
                self.assertEqual(select_device("openvino"), "intel:cpu")

    def test_openvino_explicit_cpu_aliases(self):
        """OpenVINO CPU aliases normalize to intel:cpu."""
        with patch.object(dev_mod, "is_openvino_available", return_value=True):
            with patch.object(dev_mod, "get_openvino_devices", return_value=["CPU", "GPU"]):
                self.assertEqual(select_device("intel:cpu"), "intel:cpu")
                self.assertEqual(select_device("openvino:cpu"), "intel:cpu")

    def test_openvino_gpu_fails_fast_when_unavailable(self):
        """intel:gpu must raise instead of silently running on PyTorch CPU."""
        with patch.object(dev_mod, "is_openvino_available", return_value=True):
            with patch.object(dev_mod, "get_openvino_devices", return_value=["CPU"]):
                with self.assertRaises(HardwareDeviceError) as ctx:
                    select_device("intel:gpu")
        self.assertEqual(ctx.exception.code, "OPENVINO_GPU_UNAVAILABLE")
        self.assertEqual(ctx.exception.details["openvino_devices"], ["CPU"])
        self.assertIn("yolf env", ctx.exception.remediation)
        self.assertIn("docs-src/api.md", ctx.exception.remediation)

    def test_openvino_not_installed_fails_fast(self):
        """Explicit OpenVINO requests raise when the runtime is missing."""
        with patch.object(dev_mod, "is_openvino_available", return_value=False):
            with patch.object(dev_mod, "get_openvino_devices", return_value=[]):
                with self.assertRaises(HardwareDeviceError) as ctx:
                    select_device("openvino")
        self.assertEqual(ctx.exception.code, "OPENVINO_NOT_INSTALLED")
        self.assertIn("yolf[openvino]", ctx.exception.remediation)

    def test_get_device_info_keys(self):
        """Verify device info dictionary contains expected diagnostic keys."""
        info = get_device_info()
        self.assertIn("accelerator", info)
        self.assertIn("active_device", info)
        self.assertIn("device_name", info)
        self.assertIn("cuda_available", info)
        self.assertIn("rocm_available", info)
        self.assertIn("rocm_version", info)
        self.assertIn("mps_available", info)
        self.assertIn("xpu_available", info)
        self.assertIn("directml_available", info)
        self.assertIn("directml_devices", info)
        self.assertIn("qualcomm_gpu_available", info)
        self.assertIn("openvino_available", info)
        self.assertIn("openvino_gpu_available", info)
        self.assertIn("openvino_devices", info)
        self.assertIn("torch_version", info)
        self.assertIn("os", info)
        self.assertIn("python_version", info)
        self.assertIn("inference_backends", info)
        self.assertIn("onnxruntime", info["inference_backends"])
        self.assertIn("tensorrt", info["inference_backends"])
        self.assertIn("rknn", info["inference_backends"])

    def test_intel_npu_device_resolution(self):
        with patch.object(dev_mod, "is_openvino_available", return_value=True), patch.object(
            dev_mod, "get_openvino_devices", return_value=["CPU", "GPU", "NPU"]
        ):
            self.assertEqual(select_device("intel:npu"), "intel:npu")
            self.assertEqual(select_device("openvino:npu"), "intel:npu")
            self.assertIsNone(to_torch_device("intel:npu"))

    def test_intel_npu_unavailable_raises(self):
        with patch.object(dev_mod, "is_openvino_available", return_value=True), patch.object(
            dev_mod, "get_openvino_devices", return_value=["CPU", "GPU"]
        ):
            with self.assertRaises(HardwareDeviceError) as ctx:
                select_device("intel:npu")
            self.assertEqual(ctx.exception.code, "OPENVINO_NPU_UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
