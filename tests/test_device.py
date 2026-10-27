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

import unittest
from unittest.mock import patch

import yolf.common.device as dev_mod
from yolf.common.device import (
    select_device,
    get_default_device,
    get_device_info,
    is_mps_available,
    is_xpu_available,
    is_openvino_gpu_available,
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
        self.assertIn("docs/api.md", ctx.exception.remediation)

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
        self.assertIn("active_device", info)
        self.assertIn("device_name", info)
        self.assertIn("cuda_available", info)
        self.assertIn("mps_available", info)
        self.assertIn("xpu_available", info)
        self.assertIn("openvino_available", info)
        self.assertIn("openvino_gpu_available", info)
        self.assertIn("openvino_devices", info)
        self.assertIn("torch_version", info)
        self.assertIn("os", info)
        self.assertIn("python_version", info)


if __name__ == "__main__":
    unittest.main()
