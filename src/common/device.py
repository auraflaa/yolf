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

import sys
import torch

# Monkeypatch OpenVINO structure for backward compatibility if present
try:
    import openvino as ov
    sys.modules['openvino.runtime'] = ov
    ov.runtime = ov
except Exception:
    pass


def get_default_device() -> str:
    """Detect available hardware execution device (CUDA GPU, Intel OpenVINO GPU, or CPU)."""
    has_openvino_gpu = False
    try:
        import openvino as ov
        core = ov.Core()
        if "GPU" in core.available_devices:
            has_openvino_gpu = True
    except Exception:
        pass

    if torch.cuda.is_available():
        return 'cuda:0'
    elif has_openvino_gpu:
        return 'intel:gpu'
    else:
        return 'cpu'


DEFAULT_DEVICE = get_default_device()
