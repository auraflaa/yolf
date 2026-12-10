# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for the full license text.

"""
Universal Detection Model Adapters
==================================
Provides model-agnostic inference wrappers and output normalization for:
  - Ultralytics YOLO models (YOLOv5, YOLOv8, YOLOv9, YOLOv10, YOLO11, YOLO-World) & RT-DETR
  - Torchvision Object Detection models (Faster R-CNN, RetinaNet, SSD, FCOS)
  - Hugging Face Transformers object detection models (DETR, Deformable DETR, YOLOS)
  - Generic PyTorch nn.Module object detectors
  - Custom user callables and functions

All adapters normalize predictions into a unified schema:
  List[List[Dict[str, Any]]] where each detection is:
  {"box": [x1, y1, x2, y2], "score": float, "label": str, "class_id": int}
"""

import inspect
import math
import os
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from yolf.common.backends import normalize_backend, resolve_backend_plan
from yolf.common.device import select_device, to_torch_device
from yolf.common.exceptions import (
    ConfigurationError,
    HardwareDeviceError,
    InferenceError,
    MissingDependencyError,
    ModelLoadError,
    ModelNotFoundError,
    YOLFError,
)
from yolf.common.logger import get_logger
from yolf.common.weights import (
    _looks_like_hf_identifier,
    get_openvino_export_path,
    resolve_model_weights,
)

logger = get_logger("yolf.models")

# Standard COCO 91-category class map for Torchvision models
TORCHVISION_COCO_CLASSES = [
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "N/A", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse",
    "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "N/A", "backpack", "umbrella", "N/A", "N/A",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "N/A", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "N/A", "dining table", "N/A", "N/A", "toilet",
    "N/A", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "N/A", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]


def normalize_detection_output(
    raw_output: Any,
    image_shapes: List[Tuple[int, int]],
    conf_threshold: float = 0.25,
    class_names: Optional[Union[Dict[int, str], List[str]]] = None,
) -> List[List[Dict[str, Any]]]:
    """
    Robust universal normalizer converting diverse model output formats
    (Ultralytics Results, Torchvision dicts, HuggingFace dicts, raw Tensors,
    NumPy arrays, or custom tuples) into the standard YOLF detection schema.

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
    if raw_output is None or (
        isinstance(raw_output, (list, tuple)) and len(raw_output) == 0
    ):
        return [[] for _ in image_shapes]

    batch_output: List[List[Dict[str, Any]]] = []

    # Handle single image output vs batch
    if not isinstance(raw_output, (list, tuple)) or (
        len(raw_output) > 0 and isinstance(raw_output[0], (float, int))
    ):
        raw_output = [raw_output]

    # Helper to resolve class label
    def _get_label(cls_id: int) -> str:
        if isinstance(class_names, dict):
            # Hugging Face configs may preserve JSON string keys.
            return class_names.get(
                cls_id, class_names.get(str(cls_id), str(cls_id))
            )
        elif isinstance(class_names, (list, tuple)) and 0 <= cls_id < len(class_names):
            return str(class_names[cls_id])
        return str(cls_id)

    def _validate_box(box_raw: Any) -> List[float]:
        try:
            coords = [float(c) for c in box_raw]
        except (TypeError, ValueError) as exc:
            raise InferenceError(
                f"Detector returned malformed bounding box: {box_raw!r}.",
                code="INVALID_DETECTION_SCHEMA",
            ) from exc
        if len(coords) != 4 or not all(math.isfinite(c) for c in coords):
            raise InferenceError(
                f"Bounding box must contain 4 finite coordinates, got {box_raw!r}.",
                code="INVALID_DETECTION_SCHEMA",
            )
        return coords

    def _validate_score(score_raw: Any) -> float:
        if isinstance(score_raw, bool):
            raise InferenceError(
                f"Detector returned boolean score: {score_raw!r}.",
                code="INVALID_DETECTION_SCHEMA",
            )
        try:
            score_val = float(score_raw)
        except (TypeError, ValueError) as exc:
            raise InferenceError(
                f"Detector returned non-numeric score: {score_raw!r}.",
                code="INVALID_DETECTION_SCHEMA",
            ) from exc
        if not math.isfinite(score_val):
            raise InferenceError(
                f"Detector returned non-finite score: {score_raw!r}.",
                code="INVALID_DETECTION_SCHEMA",
            )
        return round(score_val, 4)

    def _validate_class_id(cid_raw: Any) -> int:
        if isinstance(cid_raw, bool):
            raise InferenceError(
                f"Detector returned boolean class ID: {cid_raw!r}.",
                code="INVALID_DETECTION_SCHEMA",
            )
        try:
            cid_f = float(cid_raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise InferenceError(
                f"Detector returned invalid class ID: {cid_raw!r}.",
                code="INVALID_DETECTION_SCHEMA",
            ) from exc
        if not math.isfinite(cid_f) or not cid_f.is_integer():
            raise InferenceError(
                f"Detector returned non-integer class ID: {cid_raw!r}.",
                code="INVALID_DETECTION_SCHEMA",
            )
        return int(cid_f)

    def _reshape_boxes(boxes_np: np.ndarray) -> np.ndarray:
        if boxes_np.size == 0:
            return np.zeros((0, 4), dtype=np.float32)
        if boxes_np.ndim == 1 and boxes_np.size == 4:
            return boxes_np.reshape(1, 4)
        if boxes_np.ndim != 2 or boxes_np.shape[1] != 4:
            raise InferenceError(
                f"Detector boxes must have shape (N, 4), got {boxes_np.shape}.",
                code="INVALID_DETECTION_SCHEMA",
                details={"shape": list(boxes_np.shape)},
            )
        return boxes_np

    def _extract_boxes_array(boxes_raw: Any) -> np.ndarray:
        if hasattr(boxes_raw, "detach"):
            arr = boxes_raw.detach().cpu().numpy()
        else:
            try:
                arr = np.asarray(boxes_raw)
            except (TypeError, ValueError) as exc:
                raise InferenceError(
                    f"Detector returned malformed bounding boxes: {exc}",
                    code="INVALID_DETECTION_SCHEMA",
                ) from exc
        if arr.dtype == object:
            raise InferenceError(
                "Detector bounding boxes must form a numeric array of shape (N, 4).",
                code="INVALID_DETECTION_SCHEMA",
            )
        return _reshape_boxes(arr)

    def _extract_1d_field(
        raw: Any, count: int, dtype: Any, field_name: str, default_value: float
    ) -> np.ndarray:
        if raw is None:
            return np.full(count, default_value, dtype=dtype)
        if hasattr(raw, "detach"):
            arr = raw.detach().cpu().numpy()
        else:
            try:
                arr = np.asarray(raw)
            except (TypeError, ValueError) as exc:
                raise InferenceError(
                    f"Detector returned malformed {field_name}: {exc}",
                    code="INVALID_DETECTION_SCHEMA",
                ) from exc
        if arr.dtype == object:
            raise InferenceError(
                f"Detector returned ragged or non-numeric {field_name}.",
                code="INVALID_DETECTION_SCHEMA",
            )
        if arr.ndim > 1:
            raise InferenceError(
                f"Detector {field_name} must be 1D or scalar, got shape {arr.shape}.",
                code="INVALID_DETECTION_SCHEMA",
                details={"shape": list(arr.shape), "field": field_name},
            )
        if arr.size == 0:
            return np.zeros((0,), dtype=dtype)
        return np.atleast_1d(arr)

    def _normalize_box_arrays(
        boxes_raw: Any,
        scores_raw: Any,
        labels_raw: Any,
        *,
        length_err_prefix: str,
    ) -> List[Dict[str, Any]]:
        boxes_np = _extract_boxes_array(boxes_raw)
        scores_np = _extract_1d_field(
            scores_raw, len(boxes_np), np.float32, "scores", 1.0
        )
        labels_np = _extract_1d_field(
            labels_raw, len(boxes_np), np.int32, "labels", 0
        )
        if len(scores_np) != len(boxes_np) or len(labels_np) != len(boxes_np):
            raise InferenceError(
                f"{length_err_prefix}: boxes={len(boxes_np)}, scores={len(scores_np)}, labels={len(labels_np)}.",
                code="INVALID_DETECTION_SCHEMA",
            )
        records: List[Dict[str, Any]] = []
        for i in range(len(boxes_np)):
            score = _validate_score(scores_np[i])
            cid = _validate_class_id(labels_np[i])
            coords = _validate_box(boxes_np[i])
            if score >= conf_threshold:
                records.append({
                    "box": coords,
                    "score": score,
                    "label": _get_label(cid),
                    "class_id": cid,
                })
        return records

    # Process each item in the batch
    for idx, item in enumerate(raw_output):
        img_h, img_w = image_shapes[idx] if idx < len(image_shapes) else (640, 640)
        dets: List[Dict[str, Any]] = []

        if item is None:
            batch_output.append([])
            continue

        # Format 1: Ultralytics Results object (has .boxes attribute)
        if hasattr(item, "boxes") and item.boxes is not None:
            boxes_obj = item.boxes
            if hasattr(boxes_obj, "xyxy"):
                xyxy = boxes_obj.xyxy.cpu().numpy() if hasattr(boxes_obj.xyxy, "cpu") else np.asarray(boxes_obj.xyxy)
                confs = boxes_obj.conf.cpu().numpy() if hasattr(boxes_obj.conf, "cpu") else np.asarray(boxes_obj.conf)
                classes = boxes_obj.cls.cpu().numpy() if hasattr(boxes_obj.cls, "cpu") else np.asarray(boxes_obj.cls)
                names = getattr(item, "names", {}) or {}

                if len(confs) != len(xyxy) or len(classes) != len(xyxy):
                    raise InferenceError(
                        "Detector returned mismatched lengths for boxes, scores, and classes.",
                        code="INVALID_DETECTION_SCHEMA",
                    )
                for i in range(len(xyxy)):
                    score = _validate_score(confs[i])
                    cid = _validate_class_id(classes[i])
                    coords = _validate_box(xyxy[i])
                    if score >= conf_threshold:
                        lbl = names.get(cid, _get_label(cid))
                        dets.append({
                            "box": coords,
                            "score": score,
                            "label": str(lbl),
                            "class_id": cid,
                        })
            batch_output.append(dets)
            continue

        # Format 1b: supervision.Detections (used by RF-DETR & Roboflow inference)
        if (
            not isinstance(item, (dict, np.ndarray))
            and hasattr(item, "xyxy")
            and (hasattr(item, "confidence") or hasattr(item, "class_id"))
        ):
            dets = _normalize_box_arrays(
                item.xyxy,
                getattr(item, "confidence", None),
                getattr(item, "class_id", None),
                length_err_prefix="Detector returned mismatched supervision.Detections lengths",
            )
            data_map = getattr(item, "data", None)
            if isinstance(data_map, dict) and "class_name" in data_map:
                names_seq = data_map["class_name"]
                raw_xyxy = _extract_boxes_array(item.xyxy)
                if len(names_seq) >= len(raw_xyxy):
                    raw_scores = getattr(item, "confidence", None)
                    scores_arr = _extract_1d_field(raw_scores, len(raw_xyxy), np.float32, "scores", 1.0)
                    kept_idx = [
                        i for i in range(len(raw_xyxy))
                        if _validate_score(scores_arr[i]) >= conf_threshold
                    ]
                    for rec, orig_i in zip(dets, kept_idx):
                        rec["label"] = str(names_seq[orig_i])
            batch_output.append(dets)
            continue

        # Format 1c: Roboflow ObjectDetectionInferenceResponse (.predictions)
        if (
            not isinstance(item, dict)
            and hasattr(item, "predictions")
            and isinstance(getattr(item, "predictions", None), (list, tuple))
        ):
            for pred in item.predictions:
                try:
                    if isinstance(pred, dict):
                        score = _validate_score(pred.get("confidence", 1.0))
                        if score < conf_threshold:
                            continue
                        cx = float(pred["x"])
                        cy = float(pred["y"])
                        w = float(pred["width"])
                        h = float(pred["height"])
                        cid = _validate_class_id(pred.get("class_id", 0))
                        lbl = pred.get("class_name") or pred.get("class") or _get_label(cid)
                    else:
                        score = _validate_score(getattr(pred, "confidence", 1.0))
                        if score < conf_threshold:
                            continue
                        cx = float(pred.x)
                        cy = float(pred.y)
                        w = float(pred.width)
                        h = float(pred.height)
                        cid = _validate_class_id(getattr(pred, "class_id", 0))
                        lbl = getattr(pred, "class_name", None) or getattr(pred, "class", None) or _get_label(cid)
                except (AttributeError, KeyError, TypeError, ValueError) as exc:
                    raise InferenceError(
                        f"Roboflow prediction has invalid schema: {exc}",
                        code="INVALID_DETECTION_SCHEMA",
                    ) from exc
                coords = _validate_box([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0])
                dets.append({
                    "box": coords,
                    "score": score,
                    "label": str(lbl),
                    "class_id": cid,
                })
            batch_output.append(dets)
            continue

        # Format 1d: MMDetection v3 DetDataSample (.pred_instances)
        if not isinstance(item, dict) and hasattr(item, "pred_instances") and item.pred_instances is not None:
            pi = item.pred_instances
            dets = _normalize_box_arrays(
                getattr(pi, "bboxes", []),
                getattr(pi, "scores", None),
                getattr(pi, "labels", None),
                length_err_prefix="MMDetection pred_instances returned mismatched lengths",
            )
            batch_output.append(dets)
            continue

        # Format 1e: Bare Detectron2 Instances (.pred_boxes)
        if not isinstance(item, dict) and hasattr(item, "pred_boxes"):
            pb = item.pred_boxes
            boxes_raw = pb.tensor if hasattr(pb, "tensor") else pb
            dets = _normalize_box_arrays(
                boxes_raw,
                getattr(item, "scores", None),
                getattr(item, "pred_classes", None),
                length_err_prefix="Detectron2 Instances returned mismatched lengths",
            )
            batch_output.append(dets)
            continue

        # Format 2: Dictionary (Torchvision / Hugging Face / Detectron2 / Custom Dict)
        if isinstance(item, dict):
            if "instances" in item and hasattr(item["instances"], "pred_boxes"):
                inst = item["instances"]
                pb = inst.pred_boxes
                boxes_raw = pb.tensor if hasattr(pb, "tensor") else pb
                dets = _normalize_box_arrays(
                    boxes_raw,
                    getattr(inst, "scores", None),
                    getattr(inst, "pred_classes", None),
                    length_err_prefix="Detectron2 Instances returned mismatched lengths",
                )
                batch_output.append(dets)
                continue
            boxes_raw = item.get("boxes", item.get("box", item.get("bbox", item.get("pred_boxes"))))
            scores_raw = item.get("scores", item.get("score", item.get("conf", item.get("confidence"))))
            labels_raw = item.get("labels", item.get("label", item.get("class_ids", item.get("classes"))))

            if boxes_raw is not None:
                dets = _normalize_box_arrays(
                    boxes_raw,
                    scores_raw,
                    labels_raw,
                    length_err_prefix="Detector returned mismatched lengths",
                )
            batch_output.append(dets)
            continue

        # Format 3: Tuple or List of (boxes, scores, [labels]).  A list of
        # detection dictionaries is handled by Format 5 below; without this
        # guard, a list of exactly two or three records is mistaken for a
        # (boxes, scores, labels) tuple.
        if (
            isinstance(item, (tuple, list))
            and len(item) in (2, 3)
            and not (
                len(item) > 0
                and isinstance(item[0], dict)
            )
        ):
            boxes_raw = item[0]
            scores_raw = item[1]
            labels_raw = item[2] if len(item) >= 3 else None

            dets = _normalize_box_arrays(
                boxes_raw,
                scores_raw,
                labels_raw,
                length_err_prefix="Detector returned mismatched tuple lengths",
            )
            batch_output.append(dets)
            continue

        # Format 4: Raw 2D NumPy array or PyTorch Tensor of shape (N, 5) or (N, 6)
        if hasattr(item, "detach") or isinstance(item, np.ndarray):
            arr = item.detach().cpu().numpy() if hasattr(item, "detach") else np.asarray(item)
            if arr.size > 0 and (arr.ndim != 2 or arr.shape[1] < 5):
                raise InferenceError(
                    f"Raw detector array must have shape (N, 5) or (N, 6), got {arr.shape}.",
                    code="INVALID_DETECTION_SCHEMA",
                    details={"shape": list(arr.shape)},
                )
            if arr.ndim == 2 and arr.shape[1] >= 5:
                for row in arr:
                    score = _validate_score(row[4])
                    cid = _validate_class_id(row[5]) if arr.shape[1] >= 6 else 0
                    coords = _validate_box(row[:4])
                    if score >= conf_threshold:
                        dets.append({
                            "box": coords,
                            "score": score,
                            "label": _get_label(cid),
                            "class_id": cid,
                        })
            batch_output.append(dets)
            continue

        # Format 5: List of existing dictionary records
        if isinstance(item, (list, tuple)) and len(item) > 0 and isinstance(item[0], dict):
            for d in item:
                if not isinstance(d, dict):
                    raise InferenceError(
                        f"Detection record list must contain dictionaries, got {type(d).__name__}.",
                        code="INVALID_DETECTION_SCHEMA",
                    )
                score = _validate_score(d.get("score", d.get("confidence", 1.0)))
                box = _validate_box(d.get("box", d.get("bbox", [0.0, 0.0, 0.0, 0.0])))
                cid = _validate_class_id(d.get("class_id", d.get("class", 0)))
                if score >= conf_threshold:
                    lbl = d.get("label", _get_label(cid))
                    dets.append({
                        "box": box,
                        "score": score,
                        "label": str(lbl),
                        "class_id": cid,
                    })
            batch_output.append(dets)
            continue

        # Empty fallback
        batch_output.append([])

    return batch_output


class BaseDetectionModel:
    """
    Abstract detection model interface.
    Subclasses must implement `predict_batch(images, conf)`.
    """

    #: Stable runtime family recorded in result metadata and benchmarks.
    backend_name = "custom"
    #: Runtime-specific execution provider, when relevant.
    provider: Optional[str] = None

    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None, **kwargs):
        self.model_path = model_path
        self.device = select_device(device)
        #: Class-name map ``{class_id: label}`` populated by concrete adapters.
        self.names: Dict[int, str] = {}
        self.kwargs = kwargs

    def predict_batch(self, images: List[np.ndarray], conf: float = 0.25, **kwargs) -> List[List[Dict[str, Any]]]:
        raise NotImplementedError("Subclasses must implement predict_batch.")

    def __call__(self, images: Union[np.ndarray, List[np.ndarray]], conf: float = 0.25, **kwargs) -> List[List[Dict[str, Any]]]:
        if isinstance(images, np.ndarray):
            images = [images]
        return self.predict_batch(images, conf=conf, **kwargs)


@contextmanager
def _cpu_nms_on_xpu():
    """Run Ultralytics NMS on CPU while an XPU model runs on the accelerator.

    Level Zero currently raises ``UR_RESULT_ERROR_OUT_OF_RESOURCES`` when
    Ultralytics divides a non-contiguous box slice during ``xywh2xyxy``.
    NMS is a small post-processing step, so moving its input to CPU is cheap
    and avoids the backend bug.  The patch is scoped to the ``predict`` call.
    """
    try:
        from ultralytics.utils import nms as nms_module
    except Exception:  # pragma: no cover - ultralytics is optional
        yield
        return

    original = nms_module.non_max_suppression
    if getattr(original, "_yolf_cpu_xpu_nms", False):
        yield
        return

    def _cpu_nms(prediction, *args, **kwargs):
        if isinstance(prediction, (list, tuple)):
            if any(
                torch.is_tensor(item) and item.device.type == "xpu"
                for item in prediction
            ):
                prediction = type(prediction)(
                    item.cpu()
                    if torch.is_tensor(item) and item.device.type == "xpu"
                    else item
                    for item in prediction
                )
        elif torch.is_tensor(prediction) and prediction.device.type == "xpu":
            prediction = prediction.cpu()
        return original(prediction, *args, **kwargs)

    _cpu_nms._yolf_cpu_xpu_nms = True
    nms_module.non_max_suppression = _cpu_nms
    try:
        yield
    finally:
        nms_module.non_max_suppression = original


class UltralyticsModelAdapter(BaseDetectionModel):
    """
    Wraps Ultralytics models for YOLO (v5, v8, v9, v10, 11, World) and RT-DETR Transformers.
    Supports .pt, .onnx, .engine, and OpenVINO formats.
    """

    backend_name = "ultralytics"
    def __init__(
        self,
        model: Union[str, Any] = "yolov8x.pt",
        device: Optional[str] = None,
        task: str = "detect",
        **kwargs,
    ):
        is_path_str = isinstance(model, str)
        is_path_obj = isinstance(model, Path) and not hasattr(model, "_mock_return_value")
        has_model_api = hasattr(model, "predict") or hasattr(model, "task")
        model_is_path = (is_path_str or is_path_obj) and not has_model_api

        super().__init__(model_path=str(model) if model_is_path else "loaded_model", device=device, **kwargs)
        self.task = task
        self.model = None

        if model_is_path:
            self._init_from_path(str(model))
        else:
            self.model = model
            self._record_names()

        # Strict validation: verify that model is an object detector
        self._validate_task()

    def _validate_task(self):
        """Ensure the Ultralytics model task is 'detect'."""
        if self.model is None:
            return
        task = getattr(self.model, "task", None)
        if task is not None and task != "detect":
            logger.warning(
                f"Unsupported model task '{task}'. YOLF requires an object detection model (task='detect')."
            )
            raise ConfigurationError(
                f"Model '{self.model_path}' has task '{task}', not 'detect'. YOLF only supports object detection models.",
                code="INVALID_MODEL_TASK",
                details={"model": str(self.model_path), "task": task, "expected_task": "detect"},
                remediation=f"Please provide an object detection model (e.g. 'yolov8n.pt') instead of a {task} model.",
            )

    def _init_from_path(self, path: str):
        try:
            import logging as py_logging

            from ultralytics.utils import LOGGER as ULTRALYTICS_LOGGER
            ULTRALYTICS_LOGGER.setLevel(py_logging.WARNING)
        except Exception:
            pass

        # Explicit filesystem paths (with directory separators or drive letters)
        # must exist on disk rather than letting Ultralytics auto-download into
        # an arbitrary missing directory.
        if (
            "/" in path
            or "\\" in path
            or (len(path) >= 2 and path[1] == ":")
            or os.path.isabs(path)
        ) and not os.path.exists(path):
            raise ModelNotFoundError(
                f"Model checkpoint not found at '{path}'.",
                code="MODEL_NOT_FOUND",
                details={"path": path},
                remediation="Verify that the model file exists or pass a recognized checkpoint name (e.g. 'yolo26s.pt') to auto-download into ./weights/.",
            )

        lower_path = path.lower()
        try:
            if "rtdetr" in lower_path:
                try:
                    from ultralytics import RTDETR
                    self.model = RTDETR(path)
                except ImportError:
                    raise
                except Exception:
                    from ultralytics import YOLO
                    self.model = YOLO(path, task=self.task)
            else:
                from ultralytics import YOLO
                self.model = YOLO(path, task=self.task)
        except ImportError as err:
            raise MissingDependencyError(
                f"Ultralytics runtime is required to load '{path}': {err}",
                code="ULTRALYTICS_NOT_INSTALLED",
                details={"path": path, "error": str(err)},
                remediation='Install detection dependencies with: pip install "yolf[detect]"',
            ) from err
        except (ConfigurationError, MissingDependencyError):
            raise
        except Exception as err:
            if not os.path.exists(path):
                raise ModelNotFoundError(
                    f"Model checkpoint not found at '{path}'.",
                    code="MODEL_NOT_FOUND",
                    details={"path": path},
                    remediation="Verify that model file exists or specify a recognized YOLO checkpoint to auto-download into ./weights/",
                ) from err
            raise ModelLoadError(
                f"Failed to load Ultralytics model from '{path}': {err}",
                code="MODEL_LOAD_FAILED",
                details={"path": path, "error": str(err)},
                remediation="Ensure the weights file is uncorrupted and compatible with ultralytics>=8.0.0.",
            ) from err

        # Move to target device for PyTorch checkpoints.  A failed transfer is
        # fatal: silently keeping the model on CPU while tensors target an
        # accelerator would produce confusing runtime failures later.
        if path.endswith(".pt") and hasattr(self.model, "to"):
            if not self.device.startswith("intel:"):
                try:
                    self.model.to(self.device)
                except Exception as e:
                    raise HardwareDeviceError(
                        f"Could not move the Ultralytics model to device "
                        f"{self.device!r}: {e}",
                        code="DEVICE_TRANSFER_FAILED",
                        details={
                            "device": self.device,
                            "model": path,
                            "error": str(e),
                        },
                        remediation=(
                            "Verify the accelerator runtime and driver (CUDA/"
                            "ROCm, MPS, XPU, or DirectML) with `yolf env`, or "
                            "run with device='cpu'. See "
                            "docs-src/guide/hardware.md."
                        ),
                    ) from e

        # ``intel:*`` devices execute through the Ultralytics OpenVINO backend,
        # which maps ``device="intel:gpu"`` onto the OpenVINO device "GPU".
        # Export the checkpoint to IR on first use and reload it. Export
        # failures propagate: silently running the intel device on CPU is not
        # an acceptable fallback.
        if path.endswith(".pt") and self.device.startswith("intel:"):
            self._materialize_openvino_export(path)

        self._record_names()

    def _record_names(self) -> None:
        """Expose the backend's class-name map for the dataset bridge."""
        try:
            self.names = dict(getattr(self.model, "names", {}) or {})
        except Exception:  # pragma: no cover - defensive
            self.names = {}

    def _materialize_openvino_export(self, path: str) -> None:
        """Export ``path`` to OpenVINO IR (if needed) and reload the model."""
        import shutil

        is_npu = str(self.device).lower() == "intel:npu"
        ov_path = get_openvino_export_path(path, static=is_npu)
        if os.path.exists(ov_path):
            reload_path = ov_path
        else:
            logger.info(
                "OpenVINO IR not found for %s; exporting to %s for device %s...",
                path,
                ov_path,
                self.device,
            )
            try:
                exported = self.model.export(format="openvino", dynamic=not is_npu)
            except Exception as err:
                raise ModelLoadError(
                    f"OpenVINO export of {path!r} failed: {err}",
                    code="OPENVINO_EXPORT_FAILED",
                    details={"path": path, "device": self.device, "error": str(err)},
                    remediation=(
                        "Install or repair the OpenVINO runtime with "
                        '`pip install "yolf[openvino]"` and verify it with '
                        "`yolf env`. Export manually with `yolo export "
                        "model=<weights> format=openvino`, or run with "
                        "device='cpu' to use PyTorch instead. See docs-src/api.md "
                        "(Hardware Acceleration & Device Matrix), "
                        "docs-src/troubleshooting.md (OpenVINO export failed), and "
                        "docs-src/errors.md (OPENVINO_EXPORT_FAILED)."
                    ),
                ) from err
            if not exported or not os.path.exists(exported):
                partial = os.path.dirname(str(exported)) if exported else ov_path
                raise ModelLoadError(
                    f"OpenVINO export of {path!r} did not produce an export "
                    f"directory (got {exported!r}).",
                    code="OPENVINO_EXPORT_FAILED",
                    details={
                        "path": path,
                        "export_result": str(exported),
                        "partial_output": partial,
                    },
                    remediation=(
                        "Export manually with `yolo export model=<weights> "
                        "format=openvino` or run with device='cpu'. Intel "
                        "device execution requires OpenVINO IR; YOLF never "
                        "falls back to CPU silently. See docs-src/api.md (Hardware "
                        "Acceleration & Device Matrix), "
                        "docs-src/troubleshooting.md (OpenVINO export failed), and "
                        "docs-src/errors.md (OPENVINO_EXPORT_FAILED)."
                    ),
                )
            if os.path.abspath(exported) != os.path.abspath(ov_path):
                if os.path.exists(ov_path):
                    shutil.rmtree(ov_path)
                shutil.move(exported, ov_path)
            reload_path = ov_path

        reload_cls = type(self.model)
        try:
            init_params = inspect.signature(reload_cls.__init__).parameters
        except (TypeError, ValueError):  # pragma: no cover - defensive
            init_params = {}
        try:
            if "task" in init_params:
                self.model = reload_cls(str(reload_path), task=self.task)
            else:
                self.model = reload_cls(str(reload_path))
        except Exception as err:
            raise ModelLoadError(
                f"Failed to load OpenVINO IR from {reload_path!r}: {err}",
                code="OPENVINO_LOAD_FAILED",
                details={"path": path, "ir_path": str(reload_path), "error": str(err)},
                remediation=(
                    f"Delete the cached IR directory {ov_path!r} and rerun so "
                    "YOLF can re-export it, or export manually with `yolo export "
                    "model=<weights> format=openvino`. Verify the OpenVINO "
                    "runtime with `yolf env`. See docs-src/troubleshooting.md "
                    "(OpenVINO export failed) and docs-src/errors.md "
                    "(OPENVINO_LOAD_FAILED)."
                ),
            ) from err
        self.model_path = reload_path
        logger.info(
            "Loaded OpenVINO model %s for device %s.", reload_path, self.device
        )

    def predict_batch(self, images: List[np.ndarray], conf: float = 0.25, **kwargs) -> List[List[Dict[str, Any]]]:
        if self.model is None or len(images) == 0:
            return [[] for _ in images]

        # ``max_det`` is a detector-level cap.  Accept it per call or from the
        # adapter options resolved from ``backend_options``.  Ultralytics
        # defaults to 300 when the value is absent.
        max_det = kwargs.pop("max_det", None)
        if max_det is None:
            max_det = self.kwargs.get("max_det")
        if max_det is not None:
            kwargs["max_det"] = int(max_det)

        # Ultralytics' own device parser only knows CUDA/MPS/CPU strings.
        # Passing a ``torch.device`` object bypasses that parser and keeps XPU,
        # DirectML (``privateuseone``), and other PyTorch backends intact.
        predict_device = (
            self.device
            if self.device.startswith("intel:")
            else to_torch_device(self.device) or self.device
        )
        # Static ONNX/TensorRT/OpenVINO exports commonly have batch=1.
        # Ultralytics does not split a multi-image list for those backends, so
        # call them one image at a time; native PyTorch checkpoints keep the
        # faster batched path.
        exported = not str(self.model_path).lower().endswith(".pt")
        try:
            nms_scope = (
                _cpu_nms_on_xpu()
                if str(self.device).startswith("xpu")
                else nullcontext()
            )
            with nms_scope:
                if exported and len(images) > 1:
                    results = []
                    for image in images:
                        results.extend(
                            self.model.predict(
                                source=[image],
                                conf=conf,
                                verbose=False,
                                device=predict_device,
                                **kwargs,
                            )
                        )
                else:
                    results = self.model.predict(
                        source=images,
                        conf=conf,
                        verbose=False,
                        device=predict_device,
                        **kwargs,
                    )
        except Exception as err:
            raise InferenceError(
                f"Model forward pass failed during batch inference: {err}",
                code="INFERENCE_FAILED",
                details={"batch_size": len(images), "device": self.device, "error": str(err)},
                remediation="If out of GPU memory (CUDA OOM), reduce grid_size or run on CPU with device='cpu'.",
            ) from err

        image_shapes = [img.shape[:2] for img in images]
        names = getattr(self.model, "names", {})
        return normalize_detection_output(results, image_shapes=image_shapes, conf_threshold=conf, class_names=names)


class TensorRTModelAdapter(UltralyticsModelAdapter):
    """Serialized TensorRT engine for NVIDIA Jetson and edge GPUs.

    Ultralytics loads ``.engine``/``.plan`` files through the TensorRT runtime;
    this adapter adds the deployment checks and a stable backend label so a
    benchmark records the runtime rather than guessing from a file suffix.
    """

    backend_name = "tensorrt"

    def __init__(
        self,
        model: Union[str, Path],
        device: Optional[str] = None,
        **kwargs: Any,
    ):
        path = str(model)
        if not path.lower().endswith((".engine", ".plan")):
            raise ConfigurationError(
                "backend='tensorrt' requires a serialized .engine or .plan file.",
                code="INVALID_TENSORRT_MODEL",
                details={"path": path},
                remediation=(
                    "Export first, for example: "
                    "yolo export model=yolov8s.pt format=engine half=True device=0"
                ),
            )
        try:
            import tensorrt  # noqa: F401
        except ImportError as exc:
            raise MissingDependencyError(
                "The TensorRT backend requires the tensorrt Python runtime.",
                code="TENSORRT_NOT_INSTALLED",
                details={"error": str(exc)},
                remediation=(
                    "On Jetson, install the TensorRT runtime from JetPack and "
                    "run the export on the target device. On x86, install the "
                    "TensorRT wheel matching your CUDA/cuDNN versions."
                ),
            ) from exc

        super().__init__(path, device=device, **kwargs)


class TorchvisionDetectionAdapter(BaseDetectionModel):
    """
    Adapter for PyTorch Torchvision object detection models:
      - Faster R-CNN (fasterrcnn_resnet50_fpn, fasterrcnn_mobilenet_v3_large_fpn)
      - RetinaNet (retinanet_resnet50_fpn)
      - SSD (ssdlite320_mobilenet_v3_large, ssd300_vgg16)
      - FCOS (fcos_resnet50_fpn)
      - Any instantiated torchvision.models.detection or custom PyTorch detection module.
    """

    backend_name = "torchvision"
    def __init__(
        self,
        model: Union[str, nn.Module] = "fasterrcnn_resnet50_fpn",
        device: Optional[str] = None,
        weights: str = "DEFAULT",
        **kwargs,
    ):
        super().__init__(
            model_path=model if isinstance(model, str) else model.__class__.__name__,
            device=device,
            **kwargs,
        )
        self.model_name = str(model) if isinstance(model, str) else model.__class__.__name__
        self.weights_name = weights
        self.torch_device = self._resolve_torch_device(self.device)
        self.model = None

        if isinstance(model, str):
            self._init_from_name(model)
        elif isinstance(model, nn.Module):
            self.model = model
        else:
            raise ConfigurationError(
                f"Expected model name string or torch.nn.Module, got {type(model)}.",
                code="INVALID_MODEL_TYPE",
            )

        # Validate task: ensure the model is an object detector, not a classifier
        self._validate_detection_model()

        # Place model on target device & set to evaluation mode
        try:
            self.model.to(self.torch_device)
            self.model.eval()
        except Exception as err:
            raise HardwareDeviceError(
                f"Could not move the Torchvision model to {self.torch_device}: {err}",
                code="DEVICE_TRANSFER_FAILED",
                details={
                    "device": str(self.torch_device),
                    "model": self.model_name,
                    "error": str(err),
                },
                remediation=(
                    "Verify the accelerator runtime and driver with `yolf env`, "
                    "or choose a supported model/device combination. See "
                    "docs-src/guide/hardware.md."
                ),
            ) from err

    def _resolve_torch_device(self, dev: str) -> torch.device:
        if dev == "cpu":
            return torch.device("cpu")
        if dev.startswith("intel:"):
            raise HardwareDeviceError(
                "Torchvision models cannot execute through the OpenVINO backend. "
                "The Intel OpenVINO path is only available for Ultralytics "
                "checkpoints.",
                code="DEVICE_UNSUPPORTED",
                details={"device": dev, "adapter": "torchvision"},
                remediation=(
                    "Use a YOLO/RT-DETR checkpoint with device='intel:gpu' or "
                    "'intel:cpu', or run this Torchvision model with device='cpu', "
                    "'cuda', 'mps', 'xpu', or 'dml'."
                ),
            )
        try:
            return torch.device(dev)
        except Exception as err:
            raise HardwareDeviceError(
                f"Unsupported Torchvision device {dev!r}.",
                code="DEVICE_UNAVAILABLE",
                details={"device": dev},
                remediation="Run `yolf env` to inspect available accelerators.",
            ) from err

    def _init_from_name(self, name: str):
        clean_name = name.replace("torchvision:", "").strip()
        try:
            import torchvision.models.detection as tv_detection
        except ImportError as err:
            raise MissingDependencyError(
                "torchvision is required to load Torchvision detection models.",
                code="TORCHVISION_NOT_INSTALLED",
                details={"error": str(err)},
                remediation='Install detection dependencies with: pip install "yolf[detect]"',
            ) from err

        if not hasattr(tv_detection, clean_name):
            available = [m for m in dir(tv_detection) if not m.startswith("_")]
            raise ConfigurationError(
                f"Unknown Torchvision detection model '{clean_name}'.",
                code="UNKNOWN_TORCHVISION_MODEL",
                details={"model": clean_name, "available_sample": available[:8]},
                remediation="Choose a valid model such as 'fasterrcnn_resnet50_fpn' or 'ssdlite320_mobilenet_v3_large'.",
            )

        model_fn = getattr(tv_detection, clean_name)
        try:
            # Modern torchvision uses weights="DEFAULT"
            self.model = model_fn(weights=self.weights_name)
        except Exception:
            try:
                # Legacy torchvision uses pretrained=True
                self.model = model_fn(pretrained=True)
            except Exception as err:
                raise ModelLoadError(
                    f"Failed to load Torchvision model '{clean_name}': {err}",
                    code="MODEL_LOAD_FAILED",
                    remediation="Ensure internet connectivity or specify local weights.",
                ) from err

    def _validate_detection_model(self):
        """Verify the model is an object detection model, not a classification/segmentation model."""
        if self.model is None:
            return

        cls_name = self.model.__class__.__name__

        # Reject pure classification models (e.g. ResNet, ViT, VGG without detection heads)
        if hasattr(self.model, "fc") and not hasattr(self.model, "roi_heads") and not hasattr(self.model, "head"):
            logger.warning(
                f"Model '{cls_name}' appears to be an image classifier, not an object detector."
            )
            raise ConfigurationError(
                f"Model '{cls_name}' is not an object detection model. Expected a detection model from torchvision.models.detection, but received a classifier.",
                code="INVALID_MODEL_TASK",
                details={"model_type": cls_name},
                remediation="Please use a detection model such as 'torchvision:fasterrcnn_resnet50_fpn' or an Ultralytics YOLO model.",
            )

    def predict_batch(self, images: List[np.ndarray], conf: float = 0.25, **kwargs) -> List[List[Dict[str, Any]]]:
        if self.model is None or len(images) == 0:
            return [[] for _ in images]

        # Convert BGR numpy images to normalized [C, H, W] torch tensors
        tensor_list = []
        for img in images:
            rgb = img[:, :, ::-1].copy()
            t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
            tensor_list.append(t.to(self.torch_device))

        try:
            with torch.no_grad():
                raw_outputs = self.model(tensor_list)
        except Exception as err:
            raise InferenceError(
                f"Torchvision forward pass failed: {err}",
                code="INFERENCE_FAILED",
                details={"device": str(self.torch_device), "error": str(err)},
                remediation="If out of GPU memory, switch to CPU with device='cpu'.",
            ) from err

        image_shapes = [img.shape[:2] for img in images]
        return normalize_detection_output(
            raw_outputs,
            image_shapes=image_shapes,
            conf_threshold=conf,
            class_names=TORCHVISION_COCO_CLASSES,
        )


class HuggingFaceModelAdapter(BaseDetectionModel):
    """
    Wraps Hugging Face Transformers object detection models:
    - DETR (facebook/detr-resnet-50, etc.)
    - Deformable DETR (SenseTime/deformable-detr)
    - YOLOS (hustvl/yolos-small)
    """

    backend_name = "huggingface"
    def __init__(self, model_id: str = "facebook/detr-resnet-50", device: Optional[str] = None, **kwargs):
        super().__init__(model_path=model_id, device=device, **kwargs)
        self.model_id = model_id
        self.processor = None
        self.model = None
        self._load_hf_model()
        self._validate_task()

    def _load_hf_model(self):
        try:
            from transformers import AutoImageProcessor, AutoModelForObjectDetection
            self.processor = AutoImageProcessor.from_pretrained(self.model_id)
            self.model = AutoModelForObjectDetection.from_pretrained(self.model_id)
            if self.device.startswith("intel:"):
                raise HardwareDeviceError(
                    "Hugging Face models cannot execute through the OpenVINO "
                    "backend. The Intel OpenVINO path is only available for "
                    "Ultralytics checkpoints.",
                    code="DEVICE_UNSUPPORTED",
                    details={"device": self.device, "adapter": "huggingface"},
                    remediation=(
                        "Use a YOLO/RT-DETR checkpoint with device='intel:gpu' "
                        "or 'intel:cpu', or run the Hugging Face model on "
                        "device='cpu', 'cuda', 'mps', 'xpu', or 'dml'."
                    ),
                )
            if self.device != "cpu":
                try:
                    self.model.to(self.device)
                except Exception as err:
                    raise HardwareDeviceError(
                        f"Could not move the Hugging Face model to "
                        f"{self.device!r}: {err}",
                        code="DEVICE_TRANSFER_FAILED",
                        details={
                            "device": self.device,
                            "model_id": self.model_id,
                            "error": str(err),
                        },
                        remediation=(
                            "Verify the accelerator runtime with `yolf env`, or "
                            "run with device='cpu'. See docs-src/guide/hardware.md."
                        ),
                    ) from err
            self.model.eval()
        except (ConfigurationError, HardwareDeviceError, MissingDependencyError):
            raise
        except ImportError as e:
            raise MissingDependencyError(
                f"transformers is required to load Hugging Face model {self.model_id!r}: {e}",
                code="TRANSFORMERS_NOT_INSTALLED",
                details={"model_id": self.model_id, "error": str(e)},
                remediation='Install Hugging Face dependencies with: pip install "yolf[hf]"',
            ) from e
        except Exception as e:
            logger.warning(f"Failed to load Hugging Face model {self.model_id}: {e}")
            raise ModelLoadError(
                f"Failed to load Hugging Face model '{self.model_id}': {e}",
                code="HF_LOAD_FAILED",
                details={"model_id": self.model_id, "error": str(e)},
                remediation="Verify the Hugging Face repository exists and that 'transformers' is installed.",
            ) from e

    def _validate_task(self):
        """Ensure the Hugging Face model is an object detector."""
        if self.model is None:
            return
        archs = getattr(getattr(self.model, "config", None), "architectures", [])
        class_name = self.model.__class__.__name__
        is_det = (
            any("ObjectDetection" in a or "Detr" in a or "Yolos" in a for a in archs)
            or ("ObjectDetection" in class_name or "DETR" in class_name or "Yolos" in class_name)
        )
        if not is_det:
            logger.warning(
                f"Hugging Face model '{self.model_id}' (class: {class_name}) is not an object detection model."
            )
            raise ConfigurationError(
                f"Hugging Face model '{self.model_id}' is not an object detection model (found class: {class_name}).",
                code="INVALID_MODEL_TASK",
                details={"model_id": self.model_id, "class": class_name, "architectures": archs},
                remediation="Please specify an object detection model such as 'facebook/detr-resnet-50' or 'hustvl/yolos-small'.",
            )

    def predict_batch(self, images: List[np.ndarray], conf: float = 0.25, **kwargs) -> List[List[Dict[str, Any]]]:
        if self.model is None or self.processor is None or len(images) == 0:
            return [[] for _ in images]

        from PIL import Image

        pil_images = [
            Image.fromarray(img[:, :, ::-1].copy()) for img in images
        ]
        inputs = self.processor(images=pil_images, return_tensors="pt")
        target_device = to_torch_device(self.device)
        if target_device is not None:
            inputs = {k: v.to(target_device) for k, v in inputs.items()}

        try:
            with torch.no_grad():
                outputs = self.model(**inputs)
        except Exception as err:
            raise InferenceError(
                f"Hugging Face forward pass failed: {err}",
                code="INFERENCE_FAILED",
                details={"model_id": self.model_id, "error": str(err)},
                remediation="Reduce image batch size or use CPU device.",
            ) from err

        target_sizes = torch.tensor([img.shape[:2] for img in images])
        results = self.processor.post_process_object_detection(outputs, threshold=conf, target_sizes=target_sizes)

        image_shapes = [img.shape[:2] for img in images]
        id2label = getattr(self.model.config, "id2label", {})
        return normalize_detection_output(results, image_shapes=image_shapes, conf_threshold=conf, class_names=id2label)


class GenericPyTorchDetectionAdapter(BaseDetectionModel):
    """
    Adapter for custom user PyTorch nn.Module detection models.
    """

    backend_name = "pytorch"

    def __init__(self, model: nn.Module, device: Optional[str] = None, class_names: Optional[Dict[int, str]] = None, **kwargs):
        super().__init__(model_path=model.__class__.__name__, device=device, **kwargs)
        self.model = model
        self.class_names = class_names or {}
        if self.device.startswith("intel:"):
            raise HardwareDeviceError(
                "Custom PyTorch models cannot execute through the OpenVINO "
                "backend. The Intel OpenVINO path is only available for "
                "Ultralytics checkpoints.",
                code="DEVICE_UNSUPPORTED",
                details={"device": self.device, "adapter": "custom-pytorch"},
                remediation=(
                    "Use a YOLO/RT-DETR checkpoint with device='intel:gpu' or "
                    "'intel:cpu', or run this model with device='cpu', 'cuda', "
                    "'mps', 'xpu', or 'dml'."
                ),
            )
        self.torch_device = to_torch_device(self.device) or torch.device("cpu")

        try:
            self.model.to(self.torch_device)
            self.model.eval()
        except Exception as err:
            raise HardwareDeviceError(
                f"Could not move the custom model to {self.torch_device}: {err}",
                code="DEVICE_TRANSFER_FAILED",
                details={
                    "device": str(self.torch_device),
                    "error": str(err),
                },
                remediation=(
                    "Verify the accelerator runtime with `yolf env`, or run "
                    "with device='cpu'. See docs-src/guide/hardware.md."
                ),
            ) from err

    def predict_batch(self, images: List[np.ndarray], conf: float = 0.25, **kwargs) -> List[List[Dict[str, Any]]]:
        if self.model is None or len(images) == 0:
            return [[] for _ in images]

        tensor_list = []
        for img in images:
            rgb = img[:, :, ::-1].copy()
            t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
            tensor_list.append(t.to(self.torch_device))

        batch_tensor = torch.stack(tensor_list, dim=0)

        try:
            with torch.no_grad():
                raw_output = self.model(batch_tensor)
        except Exception as err:
            raise InferenceError(
                f"Custom model forward pass failed: {err}",
                code="INFERENCE_FAILED",
                details={"error": str(err)},
            ) from err

        image_shapes = [img.shape[:2] for img in images]
        return normalize_detection_output(raw_output, image_shapes=image_shapes, conf_threshold=conf, class_names=self.class_names)


class CallableDetectionAdapter(BaseDetectionModel):
    """
    Adapter wrapping an arbitrary Python callable / function: `fn(images) -> detections`.
    """

    backend_name = "callable"

    def __init__(
        self,
        fn: Callable,
        device: Optional[str] = None,
        class_names: Optional[Union[Dict[int, str], List[str]]] = None,
        **kwargs,
    ):
        super().__init__(model_path="callable", device=device, **kwargs)
        self.fn = fn
        resolved_names = (
            class_names
            if class_names is not None
            else getattr(fn, "names", getattr(fn, "class_names", None))
        )
        self.class_names = resolved_names
        if resolved_names is not None:
            self.names = _to_names_dict(resolved_names)

    def predict_batch(self, images: List[np.ndarray], conf: float = 0.25, **kwargs) -> List[List[Dict[str, Any]]]:
        if not images:
            return []
        candidate_kwargs: Dict[str, Any] = {"conf": conf, **kwargs}
        try:
            signature = inspect.signature(self.fn)
            has_var_kw = any(
                parameter.kind == parameter.VAR_KEYWORD
                for parameter in signature.parameters.values()
            )
            if has_var_kw:
                call_kwargs = candidate_kwargs
            else:
                call_kwargs = {
                    k: v
                    for k, v in candidate_kwargs.items()
                    if k in signature.parameters
                }
        except (TypeError, ValueError):
            call_kwargs = {"conf": conf}
        try:
            raw_output = self.fn(images, **call_kwargs)
        except Exception as err:
            raise InferenceError(f"Callable model failed: {err}", code="CALLABLE_FAILED") from err

        image_shapes = [img.shape[:2] for img in images]
        return normalize_detection_output(
            raw_output,
            image_shapes=image_shapes,
            conf_threshold=conf,
            class_names=self.class_names,
        )


class MockDetectionModel(BaseDetectionModel):
    """
    Fast offline mock model for tests and unit verification.
    """

    backend_name = "mock"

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


def _to_names_dict(class_names: Optional[Union[Dict[int, str], List[str], Tuple[str, ...]]]) -> Dict[int, str]:
    """Normalize a list, tuple, or dict of class names into ``{int: str}``."""
    if isinstance(class_names, dict):
        return {int(k): str(v) for k, v in class_names.items()}
    if isinstance(class_names, (list, tuple)):
        return {i: str(v) for i, v in enumerate(class_names)}
    return {}


class RFDETRDetectionAdapter(BaseDetectionModel):
    """Adapter for Roboflow RF-DETR models (``rfdetr`` package)."""

    backend_name = "rfdetr"

    _VARIANTS = {
        "nano": "RFDETRNano",
        "small": "RFDETRSmall",
        "medium": "RFDETRMedium",
        "base": "RFDETRBase",
        "large": "RFDETRLarge",
    }

    def __init__(
        self,
        model: Union[str, Any] = "rfdetr:base",
        device: Optional[str] = None,
        pretrain_weights: Optional[str] = None,
        class_names: Optional[Union[Dict[int, str], List[str]]] = None,
        **kwargs,
    ):
        model_label = model if isinstance(model, str) else type(model).__name__
        super().__init__(model_path=model_label, device=device, **kwargs)
        self.class_names = class_names
        if isinstance(model, str):
            variant = model.split(":", 1)[1].strip().lower() if ":" in model else model.strip().lower()
            variant = variant or "base"
            cls_name = self._VARIANTS.get(variant)
            if cls_name is None:
                raise ConfigurationError(
                    f"Unknown RF-DETR variant {variant!r}. Choose from: {', '.join(self._VARIANTS)}.",
                    code="INVALID_MODEL_VARIANT",
                )
            try:
                import rfdetr
            except ImportError as exc:
                raise MissingDependencyError(
                    "RF-DETR adapter requires the 'rfdetr' package.",
                    code="MISSING_OPTIONAL_DEPENDENCY",
                    remediation="Install with: pip install rfdetr",
                ) from exc
            cls = getattr(rfdetr, cls_name)
            init_kwargs: Dict[str, Any] = {"device": str(self.device)}
            if pretrain_weights:
                init_kwargs["pretrain_weights"] = pretrain_weights
            init_kwargs.update(kwargs)
            try:
                self._model: Any = cls(**init_kwargs)
            except YOLFError:
                raise
            except FileNotFoundError as exc:
                raise ModelNotFoundError(
                    f"RF-DETR weights file not found: {pretrain_weights or exc}",
                    code="MODEL_NOT_FOUND",
                    details={"variant": variant, "pretrain_weights": pretrain_weights},
                    remediation="Pass a valid local 'pretrain_weights' path or omit it to use default RF-DETR weights. Docs: https://auraflaa.github.io/yolf/guide/custom-models/",
                ) from exc
            except Exception as exc:
                raise ModelLoadError(
                    f"Failed to initialize RF-DETR {cls_name}: {exc}",
                    code="MODEL_LOAD_FAILED",
                    details={"variant": variant, "device": str(self.device), "error": str(exc)},
                    remediation="Verify 'rfdetr' installation, checkpoint compatibility, and target device. Docs: https://auraflaa.github.io/yolf/guide/custom-models/",
                ) from exc
        else:
            self._model = model
        if self.class_names is None:
            self.class_names = getattr(self._model, "class_names", None)
        self.names = _to_names_dict(self.class_names)

    def predict_batch(self, images: List[np.ndarray], conf: float = 0.25, **kwargs) -> List[List[Dict[str, Any]]]:
        if not images:
            return []
        from PIL import Image
        raw_outputs = []
        shapes = [(img.shape[0], img.shape[1]) for img in images]
        try:
            for img in images:
                rgb = img[:, :, 2::-1] if img.ndim == 3 and img.shape[2] >= 3 else img
                pil_img = Image.fromarray(np.ascontiguousarray(rgb))
                raw_outputs.append(self._model.predict(pil_img, threshold=conf))
        except YOLFError:
            raise
        except Exception as err:
            raise InferenceError(f"RF-DETR inference failed: {err}", code="RFDETR_INFERENCE_FAILED") from err
        return normalize_detection_output(raw_outputs, shapes, conf_threshold=conf, class_names=self.class_names)

    def predict(self, images: Union[np.ndarray, List[np.ndarray]], conf: float = 0.25, **kwargs) -> List[List[Dict[str, Any]]]:
        return self(images, conf=conf, **kwargs)


class RoboflowInferenceAdapter(BaseDetectionModel):
    """Adapter for Roboflow ``inference`` models (``inference.get_model``)."""

    backend_name = "roboflow"

    def __init__(
        self,
        model: Union[str, Any],
        device: Optional[str] = None,
        api_key: Optional[str] = None,
        class_names: Optional[Union[Dict[int, str], List[str]]] = None,
        **kwargs,
    ):
        model_label = model if isinstance(model, str) else type(model).__name__
        super().__init__(model_path=model_label, device=device, **kwargs)
        self.class_names = class_names
        if isinstance(model, str):
            model_id = model.split(":", 1)[1].strip() if ":" in model else model.strip()
            if not model_id:
                raise ConfigurationError(
                    "Roboflow model identifier cannot be empty (expected 'roboflow:<model_id>').",
                    code="INVALID_MODEL_ID",
                )
            try:
                from inference import get_model
            except ImportError as exc:
                raise MissingDependencyError(
                    "Roboflow Inference adapter requires the 'inference' package.",
                    code="MISSING_OPTIONAL_DEPENDENCY",
                    remediation="Install with: pip install inference",
                ) from exc
            try:
                self._model: Any = get_model(model_id=model_id, api_key=api_key, **kwargs)
            except YOLFError:
                raise
            except FileNotFoundError as exc:
                raise ModelNotFoundError(
                    f"Roboflow model artifact not found for {model_id!r}: {exc}",
                    code="MODEL_NOT_FOUND",
                    details={"model_id": model_id},
                    remediation="Check the Roboflow model_id ('project/version') or local model path. Docs: https://auraflaa.github.io/yolf/guide/custom-models/",
                ) from exc
            except Exception as exc:
                raise ModelLoadError(
                    f"Failed to load Roboflow Inference model {model_id!r}: {exc}",
                    code="MODEL_LOAD_FAILED",
                    details={"model_id": model_id, "error": str(exc)},
                    remediation="Verify ROBOFLOW_API_KEY / api_key, network access, and model_id. Docs: https://auraflaa.github.io/yolf/guide/custom-models/",
                ) from exc
        else:
            self._model = model
        self.names = _to_names_dict(self.class_names)

    def predict_batch(self, images: List[np.ndarray], conf: float = 0.25, **kwargs) -> List[List[Dict[str, Any]]]:
        if not images:
            return []
        raw_outputs = []
        shapes = [(img.shape[0], img.shape[1]) for img in images]
        try:
            for img in images:
                res = self._model.infer(img, confidence=conf)
                if isinstance(res, (list, tuple)) and len(res) == 1:
                    res = res[0]
                raw_outputs.append(res)
        except YOLFError:
            raise
        except Exception as err:
            raise InferenceError(f"Roboflow Inference failed: {err}", code="ROBOFLOW_INFERENCE_FAILED") from err
        return normalize_detection_output(raw_outputs, shapes, conf_threshold=conf, class_names=self.class_names)

    def predict(self, images: Union[np.ndarray, List[np.ndarray]], conf: float = 0.25, **kwargs) -> List[List[Dict[str, Any]]]:
        return self(images, conf=conf, **kwargs)


class MMDetectionAdapter(BaseDetectionModel):
    """Adapter for OpenMMLab MMDetection models (v2 and v3)."""

    backend_name = "mmdet"

    def __init__(
        self,
        model: Union[str, Any],
        device: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
        class_names: Optional[Union[Dict[int, str], List[str]]] = None,
        **kwargs,
    ):
        model_label = model if isinstance(model, str) else type(model).__name__
        super().__init__(model_path=model_label, device=device, **kwargs)
        self.class_names = class_names
        if isinstance(model, str):
            spec = model.split(":", 1)[1].strip() if model.startswith("mmdet:") else model.strip()
            ckpt_path: Optional[str]
            if "::" in spec:
                cfg_path, ckpt_path = spec.split("::", 1)
            else:
                cfg_path, ckpt_path = spec, checkpoint_path
            if not cfg_path.strip():
                raise ConfigurationError(
                    "MMDetection config path cannot be empty (expected 'mmdet:<config>::<checkpoint>').",
                    code="INVALID_MODEL_CONFIG",
                )
            try:
                from mmdet.apis import init_detector
            except ImportError as exc:
                raise MissingDependencyError(
                    "MMDetection adapter requires 'mmdet' and 'mmengine'.",
                    code="MISSING_OPTIONAL_DEPENDENCY",
                    remediation="Install with: pip install mmdet mmengine",
                ) from exc
            try:
                self._model: Any = init_detector(cfg_path, ckpt_path, device=str(self.device))
            except YOLFError:
                raise
            except FileNotFoundError as exc:
                raise ModelNotFoundError(
                    f"MMDetection config or checkpoint not found: {exc}",
                    code="MODEL_NOT_FOUND",
                    details={"config": cfg_path, "checkpoint": ckpt_path},
                    remediation="Pass 'mmdet:<config.py>::<checkpoint.pth>' with existing file paths. Docs: https://auraflaa.github.io/yolf/guide/custom-models/",
                ) from exc
            except Exception as exc:
                raise ModelLoadError(
                    f"Failed to initialize MMDetection model from {cfg_path!r}: {exc}",
                    code="MODEL_LOAD_FAILED",
                    details={"config": cfg_path, "checkpoint": ckpt_path, "device": str(self.device), "error": str(exc)},
                    remediation="Verify 'mmdet'/'mmengine' versions, config/checkpoint compatibility, and device. Docs: https://auraflaa.github.io/yolf/guide/custom-models/",
                ) from exc
        else:
            self._model = model
        if self.class_names is None:
            meta = getattr(self._model, "dataset_meta", None)
            if isinstance(meta, dict) and "classes" in meta:
                self.class_names = list(meta["classes"])
            elif hasattr(self._model, "CLASSES"):
                self.class_names = list(self._model.CLASSES)
        self.names = _to_names_dict(self.class_names)

    def predict_batch(self, images: List[np.ndarray], conf: float = 0.25, **kwargs) -> List[List[Dict[str, Any]]]:
        if not images:
            return []
        try:
            from mmdet.apis import inference_detector
        except ImportError as exc:
            raise MissingDependencyError(
                "MMDetection adapter requires 'mmdet' and 'mmengine'.",
                code="MISSING_OPTIONAL_DEPENDENCY",
                remediation="Install with: pip install mmdet mmengine",
            ) from exc
        shapes = [(img.shape[0], img.shape[1]) for img in images]
        raw_outputs = []
        try:
            for img in images:
                res = inference_detector(self._model, img)
                # MMDet v2 instance-seg models return (bbox_result, segm_result).
                if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], list):
                    res = res[0]
                # MMDet v2 returns a list of per-class (N, 5) arrays; flatten to (M, 6) [x1,y1,x2,y2,score,cls_id]
                if isinstance(res, (list, tuple)) and not hasattr(res, "pred_instances"):
                    rows = []
                    for cls_id, cls_arr in enumerate(res):
                        arr = np.asarray(cls_arr)
                        if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] >= 5:
                            cls_col = np.full((arr.shape[0], 1), cls_id, dtype=arr.dtype)
                            rows.append(np.hstack([arr[:, :5], cls_col]))
                    res = np.vstack(rows) if rows else np.zeros((0, 6), dtype=np.float32)
                raw_outputs.append(res)
        except YOLFError:
            raise
        except Exception as err:
            raise InferenceError(f"MMDetection inference failed: {err}", code="MMDET_INFERENCE_FAILED") from err
        return normalize_detection_output(raw_outputs, shapes, conf_threshold=conf, class_names=self.class_names)

    def predict(self, images: Union[np.ndarray, List[np.ndarray]], conf: float = 0.25, **kwargs) -> List[List[Dict[str, Any]]]:
        return self(images, conf=conf, **kwargs)


class Detectron2Adapter(BaseDetectionModel):
    """Adapter for Meta Detectron2 predictors (``DefaultPredictor``)."""

    backend_name = "detectron2"

    def __init__(
        self,
        predictor: Any,
        device: Optional[str] = None,
        class_names: Optional[Union[Dict[int, str], List[str]]] = None,
        **kwargs,
    ):
        super().__init__(model_path=type(predictor).__name__, device=device, **kwargs)
        self._predictor = predictor
        self.class_names = class_names
        if self.class_names is None:
            meta = getattr(predictor, "metadata", None)
            if meta is not None and hasattr(meta, "thing_classes"):
                self.class_names = list(meta.thing_classes)
        self.names = _to_names_dict(self.class_names)

    def predict_batch(self, images: List[np.ndarray], conf: float = 0.25, **kwargs) -> List[List[Dict[str, Any]]]:
        if not images:
            return []
        shapes = [(img.shape[0], img.shape[1]) for img in images]
        try:
            raw_outputs = [self._predictor(img) for img in images]
        except YOLFError:
            raise
        except Exception as err:
            raise InferenceError(f"Detectron2 inference failed: {err}", code="DETECTRON2_INFERENCE_FAILED") from err
        return normalize_detection_output(raw_outputs, shapes, conf_threshold=conf, class_names=self.class_names)

    def predict(self, images: Union[np.ndarray, List[np.ndarray]], conf: float = 0.25, **kwargs) -> List[List[Dict[str, Any]]]:
        return self(images, conf=conf, **kwargs)


def create_model_adapter(
    model: Union[str, BaseDetectionModel, nn.Module, Callable, Any],
    device: Optional[str] = None,
    weights_dir: Optional[Union[str, os.PathLike]] = None,
    auto_download: bool = True,
    backend: Optional[str] = None,
    provider: Optional[str] = None,
    backend_options: Optional[Dict[str, Any]] = None,
    **kwargs,
) -> BaseDetectionModel:
    """Create a detector adapter for a research or edge runtime.

    ``backend='auto'`` infers the runtime from the model path.  ONNX Runtime
    is selected for ``.onnx`` files when it is installed, TensorRT for
    ``.engine``/``.plan``, OpenVINO for IR directories, and RKNN for ``.rknn``.
    """
    # 1. Check if model is already an instantiated BaseDetectionModel
    if isinstance(model, BaseDetectionModel):
        return model

    explicit_backend = None
    if backend is not None and str(backend).strip().lower() not in ("", "auto", "default"):
        explicit_backend = normalize_backend(backend, model)

    def _reject_non_path_backend(kind: str) -> None:
        if explicit_backend and explicit_backend != "ultralytics":
            raise ConfigurationError(
                f"backend={explicit_backend!r} requires a checkpoint path or "
                f"exported model, not a {kind}.",
                code="BACKEND_REQUIRES_PATH",
                details={"backend": explicit_backend, "model_type": kind},
            )

    # 1b. Check instantiated ecosystem models before generic callable/nn.Module fallbacks
    model_mod = getattr(type(model), "__module__", "") or ""
    if model_mod.startswith("rfdetr"):
        _reject_non_path_backend("RF-DETR model")
        return RFDETRDetectionAdapter(model, device=device, **kwargs)
    if model_mod.startswith("inference.") or model_mod == "inference":
        _reject_non_path_backend("Roboflow Inference model")
        return RoboflowInferenceAdapter(model, device=device, **kwargs)
    if model_mod.startswith("mmdet"):
        _reject_non_path_backend("MMDetection model")
        return MMDetectionAdapter(model, device=device, **kwargs)
    if model_mod.startswith("detectron2"):
        _reject_non_path_backend("Detectron2 predictor")
        return Detectron2Adapter(model, device=device, **kwargs)

    # 2. Check for callable function (not class/module)
    if callable(model) and not isinstance(model, (nn.Module, type)):
        _reject_non_path_backend("callable")
        return CallableDetectionAdapter(model, device=device, **kwargs)

    # 3. Check for Torchvision string identifiers
    if isinstance(model, str) and (
        model.startswith("torchvision:")
        or model in (
            "fasterrcnn_resnet50_fpn", "fasterrcnn_resnet50_fpn_v2",
            "fasterrcnn_mobilenet_v3_large_fpn", "fasterrcnn_mobilenet_v3_large_320_fpn",
            "retinanet_resnet50_fpn", "retinanet_resnet50_fpn_v2",
            "ssdlite320_mobilenet_v3_large", "ssd300_vgg16", "fcos_resnet50_fpn"
        )
    ):
        _reject_non_path_backend("torchvision model")
        return TorchvisionDetectionAdapter(model, device=device, **kwargs)

    # 4. Check for Hugging Face identifiers
    if isinstance(model, str) and _looks_like_hf_identifier(model.strip()):
        _reject_non_path_backend("Hugging Face model")
        text = model.strip()
        clean_id = text[3:] if text.startswith("hf:") else text
        return HuggingFaceModelAdapter(clean_id, device=device, **kwargs)

    # 4b. Check for RF-DETR, Roboflow, and MMDetection string prefixes
    if isinstance(model, str):
        lower_str = model.strip().lower()
        if lower_str.startswith("rfdetr:"):
            _reject_non_path_backend("RF-DETR model")
            return RFDETRDetectionAdapter(model.strip(), device=device, **kwargs)
        if lower_str.startswith("roboflow:"):
            _reject_non_path_backend("Roboflow Inference model")
            return RoboflowInferenceAdapter(model.strip(), device=device, **kwargs)
        if lower_str.startswith("mmdet:"):
            _reject_non_path_backend("MMDetection model")
            return MMDetectionAdapter(model.strip(), device=device, **kwargs)

    # 5. Check if model is an instantiated PyTorch nn.Module (not Ultralytics YOLO)
    if isinstance(model, nn.Module) and not hasattr(model, "predict"):
        _reject_non_path_backend("PyTorch module")
        return TorchvisionDetectionAdapter(model, device=device, **kwargs)

    # 6. Resolve the backend and weights before instantiating the adapter.
    plan = resolve_backend_plan(model, backend=backend, provider=provider, device=device)
    resolved = resolve_model_weights(model, weights_dir=weights_dir, auto_download=auto_download)
    adapter_options: Dict[str, Any] = dict(backend_options or {})
    adapter_options.update(kwargs)

    if not isinstance(resolved, (str, os.PathLike)):
        if plan.backend != "ultralytics":
            raise ConfigurationError(
                f"backend={plan.backend!r} requires a file path or exported model.",
                code="BACKEND_REQUIRES_PATH",
                details={"backend": plan.backend},
            )
        return UltralyticsModelAdapter(resolved, device=plan.device, **adapter_options)

    str_model = str(resolved)
    lower = str_model.lower()

    if (
        plan.backend == "ultralytics"
        and lower.endswith((".onnx", ".ort"))
        and str(plan.device or "").startswith("intel:")
    ):
        raise ConfigurationError(
            "Ultralytics ONNX execution does not accept an Intel OpenVINO "
            "device string.",
            code="BACKEND_DEVICE_MISMATCH",
            details={"path": str_model, "device": str(plan.device)},
            remediation=(
                "Use backend='onnxruntime' with provider='openvino' for an "
                "ONNX model, or use backend='openvino' with a PyTorch "
                "checkpoint or OpenVINO IR."
            ),
        )

    if plan.backend == "onnxruntime":
        if not lower.endswith((".onnx", ".ort")):
            raise ConfigurationError(
                "backend='onnxruntime' requires a .onnx or .ort file.",
                code="INVALID_ONNX_MODEL",
                details={"path": str_model},
                remediation="Export the detector with format='onnx'.",
            )
        from yolf.common.onnx_backend import ONNXRuntimeAdapter

        return ONNXRuntimeAdapter(
            str_model,
            device=plan.device,
            provider=plan.provider,
            **adapter_options,
        )

    if plan.backend == "rknn":
        if not lower.endswith(".rknn"):
            raise ConfigurationError(
                "backend='rknn' requires a .rknn file.",
                code="INVALID_RKNN_MODEL",
                details={"path": str_model},
                remediation="Export the detector with format='rknn'.",
            )
        from yolf.common.onnx_backend import RKNNLiteAdapter

        return RKNNLiteAdapter(
            str_model,
            device=plan.device,
            **adapter_options,
        )

    if plan.backend == "tflite":
        if not lower.endswith(".tflite"):
            raise ConfigurationError(
                "backend='tflite' requires a .tflite file.",
                code="INVALID_TFLITE_MODEL",
                details={"path": str_model},
                remediation="Export the detector with format='tflite' or 'edgetpu'.",
            )
        from yolf.common.onnx_backend import TFLiteAdapter

        return TFLiteAdapter(
            str_model,
            device=plan.device,
            **adapter_options,
        )

    if plan.backend == "ncnn":
        if not (lower.endswith(".param") or os.path.isdir(str_model)):
            raise ConfigurationError(
                "backend='ncnn' requires a .param file or NCNN model directory.",
                code="INVALID_NCNN_MODEL",
                details={"path": str_model},
                remediation="Export the detector with format='ncnn'.",
            )
        from yolf.common.onnx_backend import NCNNAdapter

        return NCNNAdapter(
            str_model,
            device=plan.device,
            **adapter_options,
        )

    if plan.backend == "tensorrt":
        return TensorRTModelAdapter(
            str_model,
            device=plan.device,
            **adapter_options,
        )

    if plan.backend == "openvino":
        if lower.endswith((".onnx", ".ort", ".engine", ".plan", ".rknn")):
            raise ConfigurationError(
                "backend='openvino' requires a PyTorch checkpoint or an "
                "OpenVINO IR directory, not an ONNX/TensorRT/RKNN file.",
                code="INVALID_OPENVINO_MODEL",
                details={"path": str_model},
                remediation=(
                    "Export the checkpoint with format='openvino', or use "
                    "backend='onnxruntime' with provider='openvino' for an "
                    "ONNX model."
                ),
            )
        adapter = UltralyticsModelAdapter(
            str_model,
            device=plan.device,
            **adapter_options,
        )
        adapter.backend_name = "openvino"
        return adapter

    return UltralyticsModelAdapter(
        str_model,
        device=plan.device,
        **adapter_options,
    )
