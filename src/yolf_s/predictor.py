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
YOLF-S Predictor
================
Ultralytics YOLO backend with fail-fast model loading guards and native BGR passing.
"""

import logging
import os
from typing import List, Tuple

import numpy as np
import torch
import yaml

from yolf.common.device import DEFAULT_DEVICE
from yolf.common.logger import Logger
from yolf.common.model_guards import raise_load_failure
from yolf.common.runtime import chunked, effective_dataset_files, max_batch
from yolf.common.weights import download_weight_file, get_openvino_export_path
from yolf.errors import ConfigurationError
from yolf.evaluation.labels import canonical_label


class Dataset:
    """Manages an Ultralytics YOLO model for a specific dataset/classes."""

    def __init__(self, dname: str, model_path: str, device: str = None):
        self.dname = dname

        # Load dataset config
        base_dir = os.path.dirname(os.path.abspath(__file__))
        data_config_path = os.path.join(base_dir, 'data', dname)
        if not os.path.exists(data_config_path):
            raise FileNotFoundError(f"Dataset config not found at: {data_config_path}")

        with open(data_config_path) as f:
            self.data = yaml.safe_load(f)

        self.names = [canonical_label(n) for n in self.data.get('names', [])]
        self.include = [
            canonical_label(n)
            for n in (self.data.get('include') or self.data.get('names', []))
        ]

        # Select device
        device_str = device if device is not None else DEFAULT_DEVICE
        if isinstance(device_str, str) and device_str.startswith("intel:"):
            self.device = device_str
            self.torch_device = torch.device("cpu")
        else:
            self.device = torch.device(device_str)
            self.torch_device = self.device

        # Resolve weights path
        self.model_path = download_weight_file(model_path, base_dir)

        Logger.info(f"{self.dname} labels to include: {self.include}")
        Logger.info(f"Loading YOLF-S model {self.model_path} on {self.device}")

        from ultralytics.utils import LOGGER as ULTRALYTICS_LOGGER
        ULTRALYTICS_LOGGER.setLevel(logging.WARNING)
        from ultralytics import YOLO

        try:
            self.model = YOLO(self.model_path, task='detect')
        except Exception as e:
            Logger.critical(f"Failed to load model from {self.model_path}: {e}")
            raise_load_failure(model_path, self.model_path, e)

        # Handle OpenVINO export if device is intel
        if isinstance(self.device, str) and self.device.startswith("intel:"):
            if self.model_path.endswith(".pt") or os.path.isfile(self.model_path):
                ov_path = get_openvino_export_path(self.model_path)
                if not os.path.exists(ov_path):
                    Logger.info(f"Exporting PyTorch model to OpenVINO at {ov_path}...")
                    exported = self.model.export(format="openvino", dynamic=True)
                    if exported and os.path.exists(exported) and os.path.abspath(exported) != os.path.abspath(ov_path):
                        import shutil
                        if os.path.exists(ov_path):
                            shutil.rmtree(ov_path)
                        shutil.move(exported, ov_path)
                self.model = YOLO(ov_path, task='detect')
                self.model_path = ov_path
        else:
            self.model.to(self.device)

        if hasattr(self.model, 'names') and self.model.names:
            self.names = [canonical_label(self.model.names[i]) for i in sorted(self.model.names.keys())]
        if not self.include:
            self.include = list(self.names)

        Logger.info(f"{self.dname} loaded successfully using Ultralytics YOLO.")

    def predict(self, image: np.ndarray, conf: float = 0.25, iou: float = 0.45) -> Tuple[List[torch.Tensor], float, Tuple[float, float]]:
        """Run single image inference."""
        detections, ratios, dwdhs = self.predict_batch([image], conf, iou)
        return detections, ratios[0], dwdhs[0]

    def predict_batch(self, images: List[np.ndarray], conf: float = 0.25, iou: float = 0.45) -> Tuple[List[torch.Tensor], List[float], List[Tuple[float, float]]]:
        """Run batched tile inference in a single forward pass.
        CRITICAL: Passes BGR image array directly to Ultralytics YOLO.
        Ultralytics handles internal BGR->RGB conversion automatically.
        """
        images = list(images)
        if not images:
            return [], [], []

        # Pass native BGR images directly (avoid double inversion defect)
        results = []
        for chunk in chunked(images, max_batch()):
            results.extend(self.model(chunk, conf=conf, iou=iou, device=self.device, verbose=False))

        detections_list = []
        for r in results:
            if r.boxes is not None and len(r.boxes) > 0:
                xyxy = r.boxes.xyxy
                scores = r.boxes.conf.unsqueeze(1)
                classes = r.boxes.cls.unsqueeze(1)
                det = torch.cat([xyxy, scores, classes], dim=1)
            else:
                det = torch.empty((0, 6), dtype=torch.float32, device=self.torch_device)
            detections_list.append(det)

        ratios = [1.0] * len(images)
        dwdhs = [(0.0, 0.0)] * len(images)
        return detections_list, ratios, dwdhs

    def label(self, index: int) -> str:
        if isinstance(self.names, dict):
            return self.names.get(index, str(index))
        if isinstance(self.names, (list, tuple)) and 0 <= index < len(self.names):
            return self.names[index]
        return str(index)


class Predictor:
    """Application-level singleton managing datasets and models."""
    instance = None
    datasets = {}
    input_size = 640
    num_workers = 4

    @classmethod
    def initialize(cls, num_workers=1, model_name=None):
        cls.num_workers = num_workers
        base_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(base_dir, 'config.yaml')
        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        active_model = model_name or cfg.get('model')
        if not active_model:
            raise ConfigurationError(
                "A model is required to initialize the predictor.",
                code="MODEL_REQUIRED",
                remediation=(
                    "Pass model_name= with a local checkpoint path or a "
                    "supported model name, for example "
                    "model_name='yolo26s.pt'. There is no default checkpoint. "
                    "Docs: https://auraflaa.github.io/yolf/guide/custom-models/"
                ),
            )
        dataset_files = effective_dataset_files(cfg)

        cls.datasets = {}
        for dfile in dataset_files:
            cls.datasets[dfile] = Dataset(dfile, active_model)
        cls.instance = cls
