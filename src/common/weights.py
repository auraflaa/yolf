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

import os
import urllib.request
from pathlib import Path
from src.common.logger import Logger

# The project's weights/ directory lives at the repository root. Resolve it
# from this module's own location (src/common/) so it stays correct no matter
# how deep the calling package is nested (e.g. src/yolo).
_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
WEIGHTS_DIR = os.path.join(_REPO_ROOT, 'weights')


def download_weight_file(model_path_or_name: str, base_dir: str = None) -> str:
    """Resolve model weight path or auto-download to project weights/ directory.

    Args:
        model_path_or_name: Path or model alias ('yolov8n.pt', 'yolov7', etc.)
        base_dir: Deprecated; kept for backward-compatible call signatures.
            The weights directory is always resolved from the repo root.

    Returns:
        str: Absolute or resolved path to weight file.
    """
    models_dir = WEIGHTS_DIR
    os.makedirs(models_dir, exist_ok=True)

    name = os.path.basename(model_path_or_name)
    if name.lower() in ("v7", "yolov7", "yolov7.pt"):
        name = "yolov7.pt"
    elif name.lower() in ("v7x", "yolov7x", "yolov7x.pt"):
        name = "yolov7x.pt"

    if not name.endswith(('.pt', '.onnx', '.engine', '.xml')):
        name = f"{name}.pt"

    local_path = os.path.join(models_dir, name)
    if os.path.exists(local_path):
        return local_path

    # Standard Ultralytics model prefixes (yolov3, yolov5, yolov8, yolov9, yolov10, yolov11, yolo11, rtdetr)
    native_prefixes = ("yolov3", "yolov5", "yolov8", "yolov9", "yolov10", "yolov11", "yolo11", "rtdetr")
    if any(name.lower().startswith(p) for p in native_prefixes):
        return local_path

    # Download YOLOv7 weights from official release if missing
    if "yolov7" in name.lower():
        url = f"https://github.com/WongKinYiu/yolov7/releases/download/v0.1/{name}"
        Logger.info(f"Model {name} not found. Downloading from {url}...")
        try:
            urllib.request.urlretrieve(url, local_path)
            Logger.info(f"Successfully downloaded {name} to {local_path}")
            return local_path
        except Exception as e:
            Logger.error(f"Failed to download {name}: {e}")

    return model_path_or_name


def get_openvino_export_path(model_path: str) -> str:
    """Resolve structured OpenVINO model directory under weights/openvino/<model_stem>_openvino_model.

    Args:
        model_path: Path to PyTorch .pt model file.

    Returns:
        str: Absolute path to the OpenVINO model folder under weights/openvino/
    """
    abs_model = os.path.abspath(model_path)
    base_dir = os.path.dirname(abs_model)
    stem = Path(abs_model).stem

    # Locate the project's weights directory
    if os.path.basename(base_dir) == "weights":
        weights_dir = base_dir
    else:
        weights_dir = WEIGHTS_DIR

    ov_dir = os.path.join(weights_dir, "openvino")
    os.makedirs(ov_dir, exist_ok=True)
    return os.path.join(ov_dir, f"{stem}_openvino_model")
