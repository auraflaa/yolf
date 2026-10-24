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
Universal Detection Model Adapters
==================================
Provides model-agnostic inference wrappers for:
  - Ultralytics YOLO models (YOLOv5, YOLOv8, YOLOv9, YOLOv10, YOLO11, YOLO-World)
  - Transformer-based detectors: RT-DETR (rtdetr-l, rtdetr-x)
  - Hugging Face Transformers object detection models (DETR, Deformable DETR, YOLOS)
  - Custom user models & callables
"""

import os
import sys
import logging
from typing import List, Dict, Any, Union, Optional, Tuple
import numpy as np
import cv2
import torch

try:
    from common.device import select_device, DEFAULT_DEVICE
except ImportError:
    from src.common.device import select_device, DEFAULT_DEVICE

logger = logging.getLogger("yolf.models")


class BaseDetectionModel:
    """
    Abstract detection model interface.
    Subclasses must implement `predict_batch(images, conf)`.
    """
    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None, **kwargs):
        self.model_path = model_path
        self.device = select_device(device)
        self.kwargs = kwargs

    def predict_batch(self, images: List[np.ndarray], conf: float = 0.25, **kwargs) -> List[List[Dict[str, Any]]]:
        """
        Run inference on a batch of BGR NumPy images.

        Args:
            images: List of BGR images, each of shape (H, W, 3).
            conf: Confidence threshold for predictions.

        Returns:
            List of lists of detections, one list per input image:
            [
                [
                    {"box": [x1, y1, x2, y2], "score": float, "label": str, "class_id": int},
                    ...
                ],
                ...
            ]
        """
        raise NotImplementedError("Subclasses must implement predict_batch.")

    def __call__(self, images: Union[np.ndarray, List[np.ndarray]], conf: float = 0.25, **kwargs) -> List[List[Dict[str, Any]]]:
        if isinstance(images, np.ndarray):
            images = [images]
        return self.predict_batch(images, conf=conf, **kwargs)


class UltralyticsModelAdapter(BaseDetectionModel):
    """
    Wraps Ultralytics models for YOLO (v5, v8, v9, v10, 11, World) and RT-DETR Transformers.
    Supports .pt, .onnx, .engine, and OpenVINO formats.
    """
    def __init__(
        self,
        model: Union[str, Any] = "yolov8x.pt",
        device: Optional[str] = None,
        task: str = "detect",
        **kwargs,
    ):
        super().__init__(model_path=str(model) if isinstance(model, (str, os.PathLike)) else "loaded_model", device=device, **kwargs)
        self.task = task
        self.model = None

        if isinstance(model, str) or isinstance(model, os.PathLike):
            self._init_from_path(str(model))
        else:
            # Already instantiated Ultralytics model
            self.model = model

    def _init_from_path(self, path: str):
        try:
            import logging as py_logging
            from ultralytics.utils import LOGGER as ULTRALYTICS_LOGGER
            ULTRALYTICS_LOGGER.setLevel(py_logging.WARNING)
        except Exception:
            pass

        # Check for RT-DETR vs standard YOLO
        lower_path = path.lower()
        if "rtdetr" in lower_path:
            try:
                from ultralytics import RTDETR
                self.model = RTDETR(path)
            except Exception:
                from ultralytics import YOLO
                self.model = YOLO(path, task=self.task)
        else:
            from ultralytics import YOLO
            self.model = YOLO(path, task=self.task)

        # Move to target device for PyTorch checkpoints
        if path.endswith(".pt") and hasattr(self.model, "to"):
            try:
                # Map device to torch device
                if not self.device.startswith("intel:"):
                    self.model.to(self.device)
            except Exception as e:
                logger.warning(f"Could not move model to {self.device}: {e}")

    def predict_batch(self, images: List[np.ndarray], conf: float = 0.25, **kwargs) -> List[List[Dict[str, Any]]]:
        if self.model is None or len(images) == 0:
            return [[] for _ in images]

        # Call Ultralytics model batch prediction
        results = self.model.predict(
            source=images,
            conf=conf,
            verbose=False,
            device=self.device if not self.device.startswith("intel:") else "cpu",
            **kwargs,
        )

        batch_output = []
        for r in results:
            dets = []
            if hasattr(r, "boxes") and r.boxes is not None:
                boxes_xyxy = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                classes = r.boxes.cls.cpu().numpy()
                names = r.names if hasattr(r, "names") else {}

                for i in range(len(boxes_xyxy)):
                    cls_id = int(classes[i])
                    label = names.get(cls_id, str(cls_id))
                    dets.append({
                        "box": [float(coord) for coord in boxes_xyxy[i]],
                        "score": float(confs[i]),
                        "label": label,
                        "class_id": cls_id,
                    })
            batch_output.append(dets)

        return batch_output


class HuggingFaceModelAdapter(BaseDetectionModel):
    """
    Wraps Hugging Face Transformers object detection models:
    - DETR (facebook/detr-resnet-50, etc.)
    - Deformable DETR (SenseTime/deformable-detr)
    - YOLOS (hustvl/yolos-small)
    """
    def __init__(self, model_id: str = "facebook/detr-resnet-50", device: Optional[str] = None, **kwargs):
        super().__init__(model_path=model_id, device=device, **kwargs)
        self.model_id = model_id
        self.processor = None
        self.model = None
        self._load_hf_model()

    def _load_hf_model(self):
        try:
            from transformers import AutoImageProcessor, AutoModelForObjectDetection
            self.processor = AutoImageProcessor.from_pretrained(self.model_id)
            self.model = AutoModelForObjectDetection.from_pretrained(self.model_id)
            if self.device != "cpu" and not self.device.startswith("intel:"):
                self.model.to(self.device)
            self.model.eval()
        except Exception as e:
            logger.warning(f"Failed to load Hugging Face model {self.model_id}: {e}")

    def predict_batch(self, images: List[np.ndarray], conf: float = 0.25, **kwargs) -> List[List[Dict[str, Any]]]:
        if self.model is None or self.processor is None or len(images) == 0:
            return [[] for _ in images]

        import torch
        from PIL import Image

        pil_images = [Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)) for img in images]
        inputs = self.processor(images=pil_images, return_tensors="pt")
        if self.device != "cpu" and not self.device.startswith("intel:"):
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        target_sizes = torch.tensor([img.shape[:2] for img in images])
        results = self.processor.post_process_object_detection(outputs, threshold=conf, target_sizes=target_sizes)

        batch_output = []
        for r in results:
            dets = []
            boxes = r["boxes"].cpu().numpy()
            scores = r["scores"].cpu().numpy()
            labels = r["labels"].cpu().numpy()
            id2label = getattr(self.model.config, "id2label", {})

            for i in range(len(boxes)):
                cls_id = int(labels[i])
                dets.append({
                    "box": [float(c) for c in boxes[i]],
                    "score": float(scores[i]),
                    "label": id2label.get(cls_id, str(cls_id)),
                    "class_id": cls_id,
                })
            batch_output.append(dets)

        return batch_output


class MockDetectionModel(BaseDetectionModel):
    """
    Fast offline mock model for tests and unit verification.
    """
    def __init__(self, mock_boxes=None, **kwargs):
        super().__init__(model_path="mock", **kwargs)
        self.mock_boxes = mock_boxes or []

    def predict_batch(self, images: List[np.ndarray], conf: float = 0.25, **kwargs) -> List[List[Dict[str, Any]]]:
        batch_output = []
        for img in images:
            h, w = img.shape[:2]
            dets = []
            for b in self.mock_boxes:
                if b.get("score", 1.0) >= conf:
                    dets.append({
                        "box": b.get("box", [w * 0.2, h * 0.2, w * 0.4, h * 0.4]),
                        "score": float(b.get("score", 0.8)),
                        "label": b.get("label", "mock_object"),
                        "class_id": int(b.get("class_id", 0)),
                    })
            batch_output.append(dets)
        return batch_output


def create_model_adapter(model: Union[str, BaseDetectionModel, Any], device: Optional[str] = None, **kwargs) -> BaseDetectionModel:
    """
    Factory function to create an appropriate detection model adapter.
    """
    if isinstance(model, BaseDetectionModel):
        return model

    if isinstance(model, (str, os.PathLike)):
        str_model = str(model)
        # Check for Hugging Face identifiers (e.g., 'facebook/detr-resnet-50' or 'hf:...')
        if str_model.startswith("hf:") or "/" in str_model and not os.path.exists(str_model):
            clean_id = str_model[3:] if str_model.startswith("hf:") else str_model
            return HuggingFaceModelAdapter(clean_id, device=device, **kwargs)

        return UltralyticsModelAdapter(str_model, device=device, **kwargs)

    # If it is an Ultralytics YOLO / RTDETR object
    return UltralyticsModelAdapter(model, device=device, **kwargs)
