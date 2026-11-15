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
Yolf-A Model Management using Ultralytics
=========================================
Encapsulates YOLO model loading, batch inference execution, and global
hardware configuration using the model-agnostic ultralytics library.
"""

import os
import time
from typing import List

import cv2
import torch
import yaml

from yolf.common.device import DEFAULT_DEVICE
from yolf.common.logger import Logger
from yolf.common.model_guards import raise_load_failure
from yolf.common.runtime import chunked, effective_dataset_files, max_batch
from yolf.common.weights import download_weight_file, get_openvino_export_path
from yolf.errors import ConfigurationError, ModelLoadError
from yolf.evaluation.labels import canonical_label


class Dataset:
    """
    Inference wrapper for a single YOLO checkpoint using Ultralytics.
    """
    def __init__(self, dataset: str, model_path: str, names: List[str], include: List[str] = None, device: str = None):
        self.dname = dataset
        self.names = [canonical_label(n) for n in names]
        self.include = [canonical_label(n) for n in (include or names)]

        # Select device
        device_str = device if device is not None else DEFAULT_DEVICE
        if isinstance(device_str, str) and device_str.startswith("intel:"):
            self.device = device_str
            self.torch_device = torch.device("cpu")
        else:
            self.device = torch.device(device_str)
            self.torch_device = self.device

        # Resolve model path and run download check if not available
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.model_path = download_weight_file(model_path, base_dir)

        Logger.info(f"{self.dname} labels to include: {self.include}")
        Logger.info(f"Loading initial model {self.model_path}")

        # Load model using Ultralytics (initially on CPU/PyTorch)
        import logging

        from ultralytics.utils import LOGGER
        LOGGER.setLevel(logging.WARNING)
        from ultralytics import YOLO
        try:
            self.model = YOLO(self.model_path, task='detect')
        except Exception as e:
            Logger.critical(f"Failed to load model {self.model_path} via Ultralytics YOLO: {e}")
            raise_load_failure(model_path, self.model_path, e)

        # Handle OpenVINO export and conversion if device is Intel CPU/GPU/NPU
        if isinstance(self.device, str) and self.device.startswith("intel:"):
            if self.model_path.endswith(".pt") or os.path.isfile(self.model_path):
                ov_path = get_openvino_export_path(self.model_path)
                if not os.path.exists(ov_path):
                    Logger.info(f"OpenVINO model not found at {ov_path}. Exporting PyTorch model to OpenVINO...")
                    exported = self.model.export(format="openvino", dynamic=True)
                    if exported and os.path.exists(exported) and os.path.abspath(exported) != os.path.abspath(ov_path):
                        import shutil
                        if os.path.exists(ov_path):
                            shutil.rmtree(ov_path)
                        shutil.move(exported, ov_path)
                # Reload model from OpenVINO folder
                Logger.info(f"Reloading model from OpenVINO export: {ov_path}")
                self.model = YOLO(ov_path, task='detect')
                self.model_path = ov_path
        else:
            self.model.to(self.device)

        # Merge class names from the model if available
        if hasattr(self.model, 'names') and self.model.names:
            self.names = [canonical_label(self.model.names[i]) for i in sorted(self.model.names.keys())]
            if include is None:
                self.include = self.names[:]

        Logger.info(f"{self.dname} loaded successfully using ultralytics.")

    def predict(self, image, conf=0.65, iou=0.25, patch_no=None):
        """
        Run inference on a single image patch.

        Returns:
                detections : list[torch.Tensor] Containing a single tensor of shape (N, 6).
                ratio      : float              Uniform letterbox scale factor (1.0 for ultralytics).
                dwdh       : tuple[float, float] Half-padding (0.0, 0.0).
        """
        detections, ratios, dwdhs = self.predict_batch([image], conf, iou)
        return detections, ratios[0], dwdhs[0]

    def predict_batch(self, images, conf=0.65, iou=0.25):
        """
        Run inference on a batch of image tiles in a single forward pass.

        Returns:
                detections_list : list[torch.Tensor] One tensor (N, 6) per image [x1, y1, x2, y2, conf, cls].
                ratios          : list[float]        All 1.0 (scaling handled internally).
                dwdhs           : list[tuple]        All (0.0, 0.0).
        """
        if not images:
            return [], [], []

        bgr_images = list(images)
        results = []
        for chunk in chunked(bgr_images, max_batch()):
            results.extend(self.model(chunk, conf=conf, iou=iou, device=self.device, verbose=False))

        detections_list = []
        for r in results:
            if len(r.boxes) > 0:
                xyxy = r.boxes.xyxy  # Tensor (N, 4)
                scores = r.boxes.conf.unsqueeze(1)  # Tensor (N, 1)
                classes = r.boxes.cls.unsqueeze(1)  # Tensor (N, 1)
                det = torch.cat([xyxy, scores, classes], dim=1)
            else:
                det = torch.empty((0, 6), dtype=torch.float32, device=self.torch_device)
            detections_list.append(det)

        ratios = [1.0] * len(bgr_images)
        dwdhs = [(0.0, 0.0)] * len(bgr_images)

        return detections_list, ratios, dwdhs

    def label(self, index: int) -> str:
        return self.names[index]


class Predictor:
    """
    Application-level singleton managing all loaded model datasets.
    """
    instance = None
    datasets = {}
    input_size = 640
    num_workers = 4

    class __Predictor:
        def __init__(self):
            self.name = 'Predictor'
        def __str__(self):
            return repr(self)

    def __init__(self):
        if not Predictor.instance:
            Predictor.instance = Predictor.__Predictor()

    def __getattr__(self, name):
        return getattr(self.instance, name)

    @staticmethod
    def initialize(num_workers=4, device=None, model_name=None):
        if Predictor.instance is not None:
            return Predictor.instance

        Predictor()
        Predictor.num_workers = num_workers
        Logger.info('Ultralytics YOLO predictors starting ...')

        base_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(base_dir, 'config.yaml')

        with open(config_path) as f:
            config = yaml.safe_load(f)
            os.environ['DEBUG'] = str(config.get('debug', False))
            data_files = effective_dataset_files(config)

        Predictor.datasets = {}
        try:
            device_to_use = device if device is not None else DEFAULT_DEVICE

            for filename in data_files:
                if not filename.endswith(".yaml"):
                    continue

                yaml_path = os.path.join(base_dir, 'data', filename)
                with open(yaml_path) as f:
                    dataset_config = yaml.safe_load(f)

                model_path = model_name or config.get('model')
                if not model_path:
                    raise ConfigurationError(
                        "A model is required to initialize the predictor.",
                        code="MODEL_REQUIRED",
                        remediation=(
                            "Pass model_name= with a local checkpoint path or a "
                            "supported model name, for example "
                            "model_name='yolo26s.pt'. There is no default "
                            "checkpoint. Docs: "
                            "https://auraflaa.github.io/yolf/guide/custom-models/"
                        ),
                    )

                if not os.path.isabs(model_path) and not any(model_path.lower().startswith(p) for p in ("yolov3", "yolov5", "yolov8", "yolov9", "yolov10", "yolov11", "yolo11")):
                    model_path = os.path.normpath(os.path.join(base_dir, model_path))

                dataset_name = filename.split('/')[-1].split('.')[0]

                Predictor.datasets[dataset_name] = Dataset(
                    dataset=dataset_name,
                    model_path=model_path,
                    names=dataset_config['names'],
                    include=dataset_config.get('include'),
                    device=device_to_use
                )
                Logger.info(f"Loaded dataset: {dataset_name}")

            # Dynamic batch warmup for CUDA speedups
            image_path = os.path.join(base_dir, 'image_jumper.jpg')
            if os.path.exists(image_path):
                image_jump = cv2.imread(image_path)
                start = time.time()
                for dataset in Predictor.datasets:
                    for b in [1, 2, 4, 8, 12, 15, 16]:
                        Predictor.datasets[dataset].predict_batch([image_jump] * b)
                end = time.time()
                Logger.info(f'Warming up predictors with file [{image_path}] in {end - start:.2f} sec')

        except Exception as ex:
            Predictor.instance = None
            Logger.critical(f'Exception during initialization: {ex}')
            raise ModelLoadError(
                f"Failed to initialize YOLF-A predictors: {ex}",
                details={"model": model_name, "device": device},
                remediation=(
                    "Run 'yolf env' to verify hardware and PyTorch, then check that the "
                    "model checkpoint is readable. Install missing extras with: "
                    'pip install "yolf[detect]"'
                ),
            ) from ex

        return Predictor.instance
