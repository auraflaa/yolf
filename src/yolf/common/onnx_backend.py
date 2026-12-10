# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for the full license text.

"""Edge detector runtimes: ONNX Runtime and Rockchip RKNN.

Both adapters keep YOLF's core geometry independent of the runtime.  They
letterbox each patch, execute the exported detector, decode the standard
YOLO output, run class-aware NMS, and map boxes back to the original image.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from yolf.common.backends import (
    ORT_AUTO_PRIORITY,
    ORT_PROVIDER_NAMES,
    normalize_provider,
    provider_device_label,
    provider_key_from_execution_provider,
)
from yolf.common.logger import get_logger
from yolf.common.models import BaseDetectionModel
from yolf.errors import (
    ConfigurationError,
    HardwareDeviceError,
    InferenceError,
    MissingDependencyError,
    ModelLoadError,
    ModelNotFoundError,
)

logger = get_logger("yolf.edge")

def _require_cv2():
    try:
        import cv2

        return cv2
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise MissingDependencyError(
            "OpenCV is required for the ONNX Runtime and RKNN backends.",
            code="OPENCV_NOT_INSTALLED",
            details={"error": str(exc)},
            remediation='Install the detection stack with: pip install "yolf[detect]"',
        ) from exc


def _letterbox(
    image: np.ndarray,
    new_shape: Tuple[int, int],
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resize and pad an image, returning the image, scale, and (left, top) pad."""
    cv2 = _require_cv2()
    height, width = image.shape[:2]
    ratio = min(new_shape[0] / height, new_shape[1] / width)
    new_unpad = (int(round(width * ratio)), int(round(height * ratio)))
    pad_w = (new_shape[1] - new_unpad[0]) / 2.0
    pad_h = (new_shape[0] - new_unpad[1]) / 2.0

    if (width, height) != new_unpad:
        image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)

    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    image = cv2.copyMakeBorder(
        image,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=color,
    )
    return image, ratio, (float(left), float(top))


def _xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert an ``(N, 4)`` xywh array to xyxy without modifying the input."""
    converted = boxes.astype(np.float32, copy=True)
    half_w = converted[:, 2] / 2.0
    half_h = converted[:, 3] / 2.0
    converted[:, 0] -= half_w
    converted[:, 1] -= half_h
    converted[:, 2] = converted[:, 0] + 2.0 * half_w
    converted[:, 3] = converted[:, 1] + 2.0 * half_h
    return converted


def _map_boxes(
    boxes: np.ndarray,
    ratio: float,
    pad: Tuple[float, float],
    original_shape: Tuple[int, int],
) -> np.ndarray:
    """Map letterboxed xyxy boxes back to the original image."""
    if boxes.size == 0:
        return boxes
    mapped = boxes.astype(np.float32, copy=True)
    mapped[:, [0, 2]] = (mapped[:, [0, 2]] - pad[0]) / max(ratio, 1e-9)
    mapped[:, [1, 3]] = (mapped[:, [1, 3]] - pad[1]) / max(ratio, 1e-9)
    height, width = original_shape
    mapped[:, [0, 2]] = np.clip(mapped[:, [0, 2]], 0.0, float(width))
    mapped[:, [1, 3]] = np.clip(mapped[:, [1, 3]], 0.0, float(height))
    return mapped


def _class_aware_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float,
    max_det: int,
) -> np.ndarray:
    """Greedy class-aware NMS for small edge-device outputs."""
    if boxes.size == 0:
        return np.empty((0,), dtype=np.int64)

    max_coord = float(np.max(np.abs(boxes))) + 1.0
    # The offset must exceed twice the largest possible coordinate span so
    # boxes from different classes can never overlap after shifting.
    offsets = class_ids.astype(np.float32) * (2.0 * max_coord + 1.0)
    shifted = boxes + offsets[:, None]
    order = np.argsort(scores)[::-1]

    keep: List[int] = []
    while order.size > 0 and len(keep) < max_det:
        index = int(order[0])
        keep.append(index)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(shifted[index, 0], shifted[rest, 0])
        yy1 = np.maximum(shifted[index, 1], shifted[rest, 1])
        xx2 = np.minimum(shifted[index, 2], shifted[rest, 2])
        yy2 = np.minimum(shifted[index, 3], shifted[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_i = max(0.0, shifted[index, 2] - shifted[index, 0]) * max(
            0.0, shifted[index, 3] - shifted[index, 1]
        )
        areas = np.maximum(0.0, shifted[rest, 2] - shifted[rest, 0]) * np.maximum(
            0.0, shifted[rest, 3] - shifted[rest, 1]
        )
        union = area_i + areas - inter
        iou = inter / np.maximum(union, 1e-9)
        order = rest[iou <= iou_threshold]

    return np.asarray(keep, dtype=np.int64)


def _decode_yolo_output(
    output: Any,
    *,
    conf_threshold: float,
    iou_threshold: float,
    original_shapes: Sequence[Tuple[int, int]],
    ratios: Sequence[float],
    pads: Sequence[Tuple[float, float]],
    class_names: Dict[int, str],
    max_det: int = 300,
    end2end_hint: Optional[bool] = None,
) -> List[List[Dict[str, Any]]]:
    """Decode standard YOLO ``[B, 4+nc, N]`` or end-to-end ``[B, N, 6]`` outputs."""
    if isinstance(output, (list, tuple)):
        if not output:
            return [[] for _ in original_shapes]
        # Some runtimes append auxiliary tensors.  The detection tensor is the
        # first output for Ultralytics YOLO exports.
        output = output[0]

    predictions = np.asarray(output)
    if predictions.ndim == 2:
        predictions = predictions[None, ...]
    if predictions.ndim != 3:
        raise InferenceError(
            f"Expected a 3-D detection tensor, got shape {predictions.shape}.",
            code="INVALID_ONNX_OUTPUT",
            details={"shape": list(predictions.shape)},
            remediation=(
                "Export the detector with a standard YOLO head (one output of "
                "shape [batch, 4+classes, anchors] or [batch, anchors, 6])."
            ),
        )

    # A standard YOLO head with two classes also has six channels
    # (4 box + 2 class scores). Prefer exporter metadata when present;
    # otherwise use the anchor count, since standard exports have thousands
    # of anchors while end-to-end exports are capped at max_det.
    if end2end_hint is not None:
        end2end = predictions.shape[2] == 6 and bool(end2end_hint)
    else:
        end2end = predictions.shape[2] == 6 and predictions.shape[1] <= max_det
    if not end2end:
        # Standard YOLO heads are BCN; transpose to BNC when needed.  A
        # six-channel tensor is already BNC when the anchor axis is small,
        # so never treat that known two-class layout as BCN.
        if predictions.shape[2] < 5 or (
            predictions.shape[1] < predictions.shape[2]
            and predictions.shape[2] != 6
        ):
            predictions = predictions.transpose(0, 2, 1)
        if predictions.shape[2] < 5:
            raise InferenceError(
                f"Detector output has too few channels: {predictions.shape}.",
                code="INVALID_ONNX_OUTPUT",
                details={"shape": list(predictions.shape)},
            )

    batch_output: List[List[Dict[str, Any]]] = []
    for batch_index in range(predictions.shape[0]):
        image_index = min(batch_index, len(original_shapes) - 1)
        original_shape = original_shapes[image_index]
        ratio = ratios[image_index]
        pad = pads[image_index]
        frame = predictions[batch_index]

        if end2end:
            scores = frame[:, 4].astype(np.float32)
            keep = scores >= conf_threshold
            class_ids = frame[keep, 5].astype(np.int32)
            boxes = frame[keep, :4].astype(np.float32)
            scores = scores[keep]
        else:
            class_scores = frame[:, 4:]
            class_ids = np.argmax(class_scores, axis=1).astype(np.int32)
            scores = class_scores.max(axis=1).astype(np.float32)
            keep = scores >= conf_threshold
            class_ids = class_ids[keep]
            scores = scores[keep]
            boxes = _xywh_to_xyxy(frame[keep, :4])

        if boxes.size == 0:
            batch_output.append([])
            continue

        keep_indices = _class_aware_nms(
            boxes, scores, class_ids, iou_threshold, max_det
        )
        boxes = _map_boxes(boxes[keep_indices], ratio, pad, original_shape)
        scores = scores[keep_indices]
        class_ids = class_ids[keep_indices]

        detections: List[Dict[str, Any]] = []
        for box, score, class_id in zip(boxes, scores, class_ids):
            cid = int(class_id)
            detections.append(
                {
                    "box": [float(value) for value in box],
                    "score": round(float(score), 4),
                    "label": class_names.get(cid, str(cid)),
                    "class_id": cid,
                }
            )
        batch_output.append(detections)

    while len(batch_output) < len(original_shapes):
        batch_output.append([])
    return batch_output


def _parse_names(raw: Any) -> Dict[int, str]:
    """Parse Ultralytics metadata names from a dict, list, or literal string."""
    if raw is None:
        return {}
    if isinstance(raw, dict):
        items = raw.items()
    elif isinstance(raw, (list, tuple)):
        return {index: str(name) for index, name in enumerate(raw)}
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                return {}
        return _parse_names(parsed)
    else:
        return {}

    names: Dict[int, str] = {}
    for key, value in items:
        try:
            names[int(key)] = str(value)
        except (TypeError, ValueError):
            continue
    return names


def _default_openvino_device_type() -> str:
    """Pick the OpenVINO GPU device when the runtime exposes one."""
    try:
        import openvino as ov

        devices = {str(device).split(".")[0] for device in ov.Core().available_devices}
        return "GPU" if "GPU" in devices else "CPU"
    except Exception:
        return "CPU"


def _metadata_dict(session: Any) -> Dict[str, str]:
    try:
        return dict(session.get_modelmeta().custom_metadata_map or {})
    except Exception:  # pragma: no cover - runtime-specific metadata failure
        return {}


def _metadata_value(metadata: Dict[str, str], key: str) -> Any:
    value = metadata.get(key)
    if value is None:
        return None
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def _metadata_flag(metadata: Dict[str, str], key: str) -> Optional[bool]:
    """Read a boolean exporter flag, tolerating ``true``/``True`` strings."""
    value = _metadata_value(metadata, key)
    if value is None or isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return None


def _input_shape(
    shape: Sequence[Any], imgsz: Optional[Sequence[int]]
) -> Tuple[str, Tuple[int, int], Optional[int]]:
    """Return layout, (height, width), and fixed batch size."""
    if isinstance(imgsz, (int, np.integer)):
        imgsz = (int(imgsz), int(imgsz))
    if len(shape) != 4:
        raise ModelLoadError(
            f"Expected a 4-D detector input, got {tuple(shape)}.",
            code="INVALID_ONNX_INPUT",
            details={"input_shape": list(shape)},
        )

    if shape[1] == 3:
        layout = "nchw"
        height, width = shape[2], shape[3]
    elif shape[3] == 3:
        layout = "nhwc"
        height, width = shape[1], shape[2]
    else:
        raise ModelLoadError(
            f"Cannot infer NCHW/NHWC layout from input shape {tuple(shape)}.",
            code="INVALID_ONNX_INPUT",
            details={"input_shape": list(shape)},
        )

    default_height = int(imgsz[0]) if imgsz else 640
    default_width = int(imgsz[1]) if imgsz else default_height
    resolved_height = int(height) if isinstance(height, int) and height > 0 else default_height
    resolved_width = int(width) if isinstance(width, int) and width > 0 else default_width
    batch = int(shape[0]) if isinstance(shape[0], int) and shape[0] > 0 else None
    return layout, (resolved_height, resolved_width), batch


def _input_dtype(type_string: str) -> np.dtype:
    text = str(type_string).lower()
    if "float16" in text:
        return np.dtype(np.float16)
    if "float64" in text or "double" in text:
        return np.dtype(np.float64)
    if "uint8" in text:
        return np.dtype(np.uint8)
    if "int8" in text:
        return np.dtype(np.int8)
    return np.dtype(np.float32)


class ONNXRuntimeAdapter(BaseDetectionModel):
    """Portable ONNX Runtime detector with execution-provider selection."""

    backend_name = "onnxruntime"

    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
        provider: Optional[str] = None,
        provider_options: Optional[Dict[str, Any]] = None,
        session_options: Optional[Dict[str, Any]] = None,
        imgsz: Optional[Sequence[int]] = None,
        class_names: Optional[Any] = None,
        max_det: int = 300,
        batch_size: Optional[int] = None,
        **kwargs: Any,
    ):
        super().__init__(model_path=str(model_path), device="cpu", **kwargs)
        path = os.fspath(model_path)
        if not os.path.isfile(path):
            raise ModelNotFoundError(
                f"ONNX model not found at {path!r}.",
                code="MODEL_NOT_FOUND",
                details={"path": path},
                remediation="Pass the path to an exported .onnx detector.",
            )

        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise MissingDependencyError(
                "The ONNX Runtime backend requires the onnxruntime package.",
                code="ONNXRUNTIME_NOT_INSTALLED",
                details={"error": str(exc)},
                remediation=(
                    'Install with: pip install "yolf[onnx]" (CPU) or the '
                    "NVIDIA onnxruntime-gpu wheel/build for Jetson CUDA/TensorRT."
                ),
            ) from exc

        self._ort = ort
        self.model_path = path
        self.provider_options = dict(provider_options or {})
        self.session_options = dict(session_options or {})
        self._requested_device = str(device or "")
        self.max_det = int(max_det)
        self.batch_size = int(batch_size) if batch_size else None
        self.requested_provider = normalize_provider(provider, device)

        self._session = self._create_session(self.requested_provider)
        self.actual_providers = list(self._session.get_providers())
        self.provider = self._resolved_provider(self.requested_provider)
        self.device = provider_device_label(self.provider)

        inputs = self._session.get_inputs()
        if not inputs:
            raise ModelLoadError(
                "The ONNX model exposes no inputs.",
                code="INVALID_ONNX_MODEL",
                details={"path": path},
            )
        self.input = inputs[0]
        self.output_names = [item.name for item in self._session.get_outputs()]

        metadata = _metadata_dict(self._session)
        self.end2end = _metadata_flag(metadata, "end2end")
        task = str(metadata.get("task", "detect")).lower()
        if task and task != "detect":
            raise ConfigurationError(
                f"ONNX model task is {task!r}, not 'detect'.",
                code="INVALID_MODEL_TASK",
                details={"path": path, "task": task},
                remediation="Export an object-detection model.",
            )
        self.task = "detect"

        metadata_imgsz = _metadata_value(metadata, "imgsz")
        if metadata_imgsz is None:
            metadata_imgsz = imgsz
        elif imgsz is not None:
            metadata_imgsz = imgsz
        self.layout, self.input_hw, self.fixed_batch = _input_shape(
            self.input.shape, metadata_imgsz
        )
        self.input_dtype = _input_dtype(self.input.type)

        raw_names = class_names if class_names is not None else metadata.get("names")
        self.names = _parse_names(raw_names)
        if not self.names:
            self.names = {}

        logger.info(
            "ONNX Runtime detector ready | model=%s | provider=%s | "
            "input=%s | names=%d",
            path,
            ", ".join(self.actual_providers),
            self.input_hw,
            len(self.names),
        )

    def _provider_options(self, provider: str) -> Dict[str, Any]:
        options = dict(self.provider_options)
        if provider == "tensorrt":
            if "trt_engine_cache_enable" not in options:
                options["trt_engine_cache_enable"] = True
            if "trt_engine_cache_path" not in options:
                cache_dir = Path(self.model_path or ".").parent / ".trt_cache"
                try:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                except OSError:
                    pass
                options["trt_engine_cache_path"] = str(cache_dir)
            if "trt_timing_cache_enable" not in options:
                options["trt_timing_cache_enable"] = True
            if "trt_fp16_enable" not in options:
                options["trt_fp16_enable"] = bool(self.kwargs.get("half", True))
        elif provider == "openvino":
            if "device_type" not in options:
                requested = self._requested_device.lower()
                if "gpu" in requested:
                    options["device_type"] = "GPU"
                elif "npu" in requested:
                    options["device_type"] = "NPU"
                elif "cpu" in requested:
                    options["device_type"] = "CPU"
                else:
                    options["device_type"] = _default_openvino_device_type()
        return options

    def _create_session(self, provider: Optional[str]) -> Any:
        available = set(self._ort.get_available_providers())
        if provider:
            execution_provider = ORT_PROVIDER_NAMES[provider]
            if execution_provider not in available:
                raise HardwareDeviceError(
                    f"ONNX Runtime provider {provider!r} is not available.",
                    code="ONNX_PROVIDER_UNAVAILABLE",
                    details={
                        "provider": provider,
                        "execution_provider": execution_provider,
                        "available_providers": sorted(available),
                    },
                    remediation=(
                        "Install an ONNX Runtime build that includes the "
                        "requested execution provider. On Jetson, use NVIDIA's "
                        "onnxruntime-gpu wheel or the TensorRT .engine backend."
                    ),
                )
            providers: List[Any] = []
            options = self._provider_options(provider)
            providers.append((execution_provider, options) if options else execution_provider)
            if execution_provider != "CPUExecutionProvider":
                providers.append("CPUExecutionProvider")
            provider_candidates = [providers]
        else:
            providers = []
            for execution_provider in ORT_AUTO_PRIORITY:
                if execution_provider not in available:
                    continue
                provider_key = provider_key_from_execution_provider(execution_provider)
                options = self._provider_options(provider_key) if provider_key else {}
                providers.append(
                    (execution_provider, options) if options else execution_provider
                )
                if execution_provider != "CPUExecutionProvider":
                    providers.append("CPUExecutionProvider")
                break
            if not providers:
                providers = ["CPUExecutionProvider"]
            provider_candidates = [providers]
            if providers != ["CPUExecutionProvider"]:
                provider_candidates.append(["CPUExecutionProvider"])

        session_options = self._ort.SessionOptions()
        for key, value in self.session_options.items():
            if key == "graph_optimization_level" and isinstance(value, str):
                mapping = {
                    "disabled": self._ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
                    "basic": self._ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
                    "extended": self._ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
                    "all": self._ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
                }
                value = mapping.get(value.lower(), self._ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
            if hasattr(session_options, key):
                setattr(session_options, key, value)

        last_error: Optional[Exception] = None
        for candidate in provider_candidates:
            try:
                return self._ort.InferenceSession(
                    self.model_path,
                    sess_options=session_options,
                    providers=candidate,
                )
            except Exception as exc:
                last_error = exc
                if len(provider_candidates) == 1:
                    break
                logger.warning(
                    "ONNX Runtime session failed with %s; trying CPU fallback.",
                    candidate[0] if candidate else "no provider",
                )
        raise ModelLoadError(
            f"Failed to create an ONNX Runtime session: {last_error}",
            code="ONNX_SESSION_FAILED",
            details={
                "path": self.model_path,
                "provider": provider,
                "available_providers": sorted(available),
            },
            remediation=(
                "Check the ONNX export and provider installation, or try "
                "provider='cpu' to isolate a provider-specific failure."
            ),
        ) from last_error

    def _resolved_provider(self, requested: Optional[str]) -> str:
        if requested:
            expected = ORT_PROVIDER_NAMES[requested]
            if expected not in self.actual_providers:
                raise HardwareDeviceError(
                    f"ONNX Runtime did not activate provider {requested!r}.",
                    code="ONNX_PROVIDER_INACTIVE",
                    details={
                        "requested_provider": requested,
                        "active_providers": self.actual_providers,
                    },
                    remediation=(
                        "Verify the provider is installed and supported by "
                        "this ONNX Runtime build; try provider='cpu'."
                    ),
                )
            return requested
        primary = next(
            (
                name
                for name in self.actual_providers
                if name != "CPUExecutionProvider"
            ),
            "CPUExecutionProvider",
        )
        return provider_key_from_execution_provider(primary) or "cpu"

    def _prepare_batch(
        self, images: Sequence[np.ndarray]
    ) -> Tuple[np.ndarray, List[float], List[Tuple[float, float]]]:
        cv2 = _require_cv2()
        prepared: List[np.ndarray] = []
        ratios: List[float] = []
        pads: List[Tuple[float, float]] = []

        for image in images:
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif image.ndim == 3 and image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            if image.ndim != 3 or image.shape[2] != 3:
                raise InferenceError(
                    f"Expected an HxWx3 image, got shape {image.shape}.",
                    code="INVALID_IMAGE_SHAPE",
                    details={"shape": list(image.shape)},
                )

            letterboxed, ratio, pad = _letterbox(image, self.input_hw)
            rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)
            if self.input_dtype == np.uint8:
                array = rgb.astype(np.uint8, copy=False)
            elif self.input_dtype == np.int8:
                # Map [0, 255] to the signed 8-bit range without allowing the
                # 255 divisor to wrap to -1.
                array = (rgb.astype(np.int16) - 128).astype(np.int8)
            else:
                array = rgb.astype(self.input_dtype) / self.input_dtype.type(255.0)
            if self.layout == "nchw":
                array = np.transpose(array, (2, 0, 1))
            prepared.append(array)
            ratios.append(ratio)
            pads.append(pad)

        return np.stack(prepared, axis=0).astype(self.input_dtype, copy=False), ratios, pads

    def predict_batch(
        self, images: List[np.ndarray], conf: float = 0.25, **kwargs: Any
    ) -> List[List[Dict[str, Any]]]:
        if not images:
            return []

        iou_threshold = float(kwargs.get("iou", 0.45))
        max_batch = self.fixed_batch or self.batch_size or 8
        detections: List[List[Dict[str, Any]]] = []

        for start in range(0, len(images), max_batch):
            chunk = list(images[start : start + max_batch])
            original_shapes = [image.shape[:2] for image in chunk]

            if self.fixed_batch and len(chunk) < self.fixed_batch:
                pad_count = self.fixed_batch - len(chunk)
                chunk.extend([chunk[-1]] * pad_count)

            tensor, ratios, pads = self._prepare_batch(chunk)
            try:
                outputs = self._session.run(
                    self.output_names, {self.input.name: tensor}
                )
            except Exception as exc:
                raise InferenceError(
                    f"ONNX Runtime inference failed: {exc}",
                    code="ONNX_INFERENCE_FAILED",
                    details={
                        "provider": self.provider,
                        "batch_size": len(chunk),
                        "input_shape": list(tensor.shape),
                    },
                    remediation=(
                        "Try provider='cpu', a smaller input size, or a "
                        "TensorRT engine for the target device."
                    ),
                ) from exc

            decoded = _decode_yolo_output(
                outputs,
                conf_threshold=conf,
                iou_threshold=iou_threshold,
                original_shapes=original_shapes,
                ratios=ratios,
                pads=pads,
                class_names=self.names,
                max_det=self.max_det,
                end2end_hint=self.end2end,
            )
            detections.extend(decoded[: len(original_shapes)])

        return detections


class RKNNLiteAdapter(BaseDetectionModel):
    """Rockchip RK3588/RK3588S detector through ``rknn-toolkit-lite2``.

    The adapter targets the standard Ultralytics RKNN export, which preserves
    the YOLO detection head as a single output tensor.
    """

    backend_name = "rknn"

    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
        core_mask: Optional[int] = None,
        imgsz: Optional[Sequence[int]] = None,
        class_names: Optional[Any] = None,
        max_det: int = 300,
        **kwargs: Any,
    ):
        super().__init__(model_path=str(model_path), device="cpu", **kwargs)
        path = os.fspath(model_path)
        if not os.path.isfile(path):
            raise ModelNotFoundError(
                f"RKNN model not found at {path!r}.",
                code="MODEL_NOT_FOUND",
                details={"path": path},
                remediation="Export an RKNN model and copy it to the board.",
            )

        try:
            from rknnlite.api import RKNNLite
        except ImportError as exc:
            raise MissingDependencyError(
                "The RKNN backend requires rknn-toolkit-lite2 on the board.",
                code="RKNN_NOT_INSTALLED",
                details={"error": str(exc)},
                remediation=(
                    "Install Rockchip's rknn-toolkit-lite2 runtime on the "
                    "RK3588/RK3588S board."
                ),
            ) from exc

        self._rknn = RKNNLite()
        if self._rknn.load_rknn(path) != 0:
            raise ModelLoadError(
                f"RKNNLite failed to load {path!r}.",
                code="RKNN_LOAD_FAILED",
                details={"path": path},
            )
        init_ret = self._rknn.init_runtime(
            core_mask=core_mask
            if core_mask is not None
            else getattr(RKNNLite, "NPU_CORE_AUTO", 0)
        )
        if init_ret != 0:
            raise HardwareDeviceError(
                "RKNNLite failed to initialize the NPU runtime.",
                code="RKNN_RUNTIME_FAILED",
                details={"path": path, "return_code": init_ret},
                remediation="Verify the board kernel driver and RKNN runtime versions.",
            )

        metadata = self._load_metadata(path)
        task = str(metadata.get("task", "detect")).lower()
        if task and task != "detect":
            raise ConfigurationError(
                f"RKNN model task is {task!r}, not 'detect'.",
                code="INVALID_MODEL_TASK",
                details={"path": path, "task": task},
            )
        self.task = "detect"
        metadata_imgsz = metadata.get("imgsz") or imgsz or (640, 640)
        if isinstance(metadata_imgsz, int):
            metadata_imgsz = (metadata_imgsz, metadata_imgsz)
        self.input_hw = (int(metadata_imgsz[0]), int(metadata_imgsz[1]))
        self.layout = "nhwc"
        self.max_det = int(max_det)
        self.end2end = _metadata_flag(metadata, "end2end")
        self.names = _parse_names(
            class_names if class_names is not None else metadata.get("names")
        )
        self.device = "rknn"
        logger.info("RKNN detector ready | model=%s | input=%s", path, self.input_hw)

    @staticmethod
    def _load_metadata(path: str) -> Dict[str, Any]:
        import yaml

        for candidate in (
            Path(path).with_suffix(".yaml"),
            Path(path).parent / "metadata.yaml",
        ):
            if not candidate.is_file():
                continue
            try:
                data = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
            except Exception:
                continue
            if isinstance(data, dict):
                return data
        return {}

    def _prepare_image(self, image: np.ndarray) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        cv2 = _require_cv2()
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        letterboxed, ratio, pad = _letterbox(image, self.input_hw)
        rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)
        return np.expand_dims(rgb.astype(np.uint8, copy=False), axis=0), ratio, pad

    def predict_batch(
        self, images: List[np.ndarray], conf: float = 0.25, **kwargs: Any
    ) -> List[List[Dict[str, Any]]]:
        if not images:
            return []

        iou_threshold = float(kwargs.get("iou", 0.45))
        detections: List[List[Dict[str, Any]]] = []
        for image in images:
            tensor, ratio, pad = self._prepare_image(image)
            try:
                outputs = self._rknn.inference(inputs=[tensor])
            except Exception as exc:
                raise InferenceError(
                    f"RKNN inference failed: {exc}",
                    code="RKNN_INFERENCE_FAILED",
                    details={"input_shape": list(tensor.shape)},
                    remediation="Verify the RKNN runtime and model target platform.",
                ) from exc

            if not outputs:
                raise InferenceError(
                    "RKNN inference returned no outputs.",
                    code="RKNN_INFERENCE_FAILED",
                )
            if len(outputs) != 1:
                raise InferenceError(
                    "This RKNN adapter expects a single YOLO detection output; "
                    f"the model returned {len(outputs)} outputs.",
                    code="RKNN_UNSUPPORTED_OUTPUT",
                    details={"outputs": len(outputs)},
                    remediation=(
                        "Export the detector without split heads or use an "
                        "ONNX/TensorRT backend."
                    ),
                )
            decoded = _decode_yolo_output(
                outputs,
                conf_threshold=conf,
                iou_threshold=iou_threshold,
                original_shapes=[image.shape[:2]],
                ratios=[ratio],
                pads=[pad],
                class_names=self.names,
                max_det=self.max_det,
                end2end_hint=self.end2end,
            )
            detections.extend(decoded[:1])
        return detections

    def close(self) -> None:
        """Release the RKNN runtime."""
        try:
            runtime = getattr(self, "_rknn", None)
            if runtime is not None:
                runtime.release()
        except Exception:  # pragma: no cover - runtime-specific cleanup
            pass

    def __del__(self):  # pragma: no cover - best-effort cleanup
        self.close()


def _load_tflite_interpreter():
    """Import LiteRT / TFLite Interpreter and optional delegate loader."""
    for mod_name in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter", "tensorflow.lite"):
        try:
            import importlib

            mod = importlib.import_module(mod_name)
            interp = getattr(mod, "Interpreter", None)
            if interp is not None:
                return interp, getattr(mod, "load_delegate", None)
        except ImportError:
            continue
    raise MissingDependencyError(
        "TFLite/LiteRT backend requires 'ai-edge-litert' or 'tflite-runtime'.",
        code="MISSING_OPTIONAL_DEPENDENCY",
        remediation="Install with: pip install ai-edge-litert (or tflite-runtime on older ARM boards).",
    )


class TFLiteAdapter(BaseDetectionModel):
    """Edge adapter for LiteRT / TFLite (`.tflite`) and Coral Edge TPU."""

    backend_name = "tflite"

    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
        class_names: Optional[Any] = None,
        imgsz: Optional[Tuple[int, int]] = None,
        max_det: int = 300,
        delegate: Optional[str] = None,
        num_threads: Optional[int] = None,
        **kwargs: Any,
    ):
        path = str(model_path)
        if not Path(path).is_file():
            raise ModelNotFoundError(
                f"TFLite model not found: {path}",
                code="MODEL_NOT_FOUND",
                details={"path": path},
                remediation="Pass an existing .tflite file path. Docs: https://auraflaa.github.io/yolf/guide/edge-deployment/",
            )

        Interpreter, load_delegate = _load_tflite_interpreter()
        use_edgetpu = (
            str(delegate or "").strip().lower() in ("edgetpu", "coral")
            or str(device or "").strip().lower() in ("edgetpu", "coral", "tpu")
        )
        delegates = []
        if use_edgetpu:
            if load_delegate is None:
                raise HardwareDeviceError(
                    "Edge TPU delegate requested, but load_delegate is unavailable in this TFLite runtime.",
                    code="TFLITE_DELEGATE_FAILED",
                    details={"path": path},
                )
            import sys as _sys

            lib_name = (
                "edgetpu.dll"
                if _sys.platform.startswith("win")
                else ("libedgetpu.1.dylib" if _sys.platform == "darwin" else "libedgetpu.so.1")
            )
            try:
                delegates.append(load_delegate(lib_name))
            except Exception as exc:
                raise HardwareDeviceError(
                    f"Failed to load Coral Edge TPU delegate ({lib_name}): {exc}",
                    code="TFLITE_DELEGATE_FAILED",
                    details={"path": path, "library": lib_name, "error": str(exc)},
                    remediation="Connect the Coral Edge TPU and install libedgetpu, or run with device='cpu'.",
                ) from exc

        interp_kwargs: Dict[str, Any] = {}
        if delegates:
            interp_kwargs["experimental_delegates"] = delegates
        if num_threads is not None:
            interp_kwargs["num_threads"] = int(num_threads)

        try:
            self._interpreter = Interpreter(model_path=path, **interp_kwargs)
            self._interpreter.allocate_tensors()
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load TFLite model {path!r}: {exc}",
                code="MODEL_LOAD_FAILED",
                details={"path": path, "error": str(exc)},
                remediation="Verify the .tflite file and LiteRT/TFLite runtime version.",
            ) from exc

        in_det = self._interpreter.get_input_details()[0]
        self._in_index = in_det["index"]
        self._in_dtype = np.dtype(in_det["dtype"])
        self._in_quant = in_det.get("quantization", (0.0, 0))
        in_shape = tuple(int(x) for x in in_det["shape"])
        if len(in_shape) == 4 and in_shape[1] == 3 and in_shape[3] != 3:
            self.layout = "nchw"
            default_hw = (in_shape[2], in_shape[3])
        elif len(in_shape) == 4:
            self.layout = "nhwc"
            default_hw = (in_shape[1], in_shape[2])
        else:
            self.layout = "nhwc"
            default_hw = (640, 640)

        metadata = RKNNLiteAdapter._load_metadata(path)
        meta_hw = metadata.get("imgsz") or imgsz or default_hw
        if isinstance(meta_hw, int):
            meta_hw = (meta_hw, meta_hw)
        self.input_hw = (int(meta_hw[0]), int(meta_hw[1]))
        self.max_det = int(max_det)
        self.end2end = _metadata_flag(metadata, "end2end")
        resolved_names = _parse_names(class_names if class_names is not None else metadata.get("names"))
        super().__init__(model_path=path, device="cpu", **kwargs)
        self.device = "edgetpu" if use_edgetpu else "cpu"
        self.names = resolved_names
        self._out_details = self._interpreter.get_output_details()

    def _prepare_input(self, image: np.ndarray) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        cv2 = _require_cv2()
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        letterboxed, ratio, pad = _letterbox(image, self.input_hw)
        rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)
        arr = rgb.astype(np.float32) / 255.0
        if self.layout == "nchw":
            arr = np.transpose(arr, (2, 0, 1))
        arr = np.expand_dims(arr, axis=0)
        if self._in_dtype in (np.int8, np.uint8):
            scale, zp = self._in_quant
            if scale and float(scale) > 0.0:
                arr = np.round(arr / float(scale) + float(zp))
            else:
                arr = arr * 255.0
            info = np.iinfo(self._in_dtype)
            arr = np.clip(arr, info.min, info.max).astype(self._in_dtype)
        else:
            arr = arr.astype(self._in_dtype, copy=False)
        return np.ascontiguousarray(arr), ratio, pad

    def predict_batch(self, images: List[np.ndarray], conf: float = 0.25, **kwargs: Any) -> List[List[Dict[str, Any]]]:
        if not images:
            return []
        iou_threshold = float(kwargs.get("iou", 0.45))
        detections: List[List[Dict[str, Any]]] = []
        for image in images:
            tensor, ratio, pad = self._prepare_input(image)
            try:
                self._interpreter.set_tensor(self._in_index, tensor)
                self._interpreter.invoke()
                raw_outs = []
                for od in self._out_details:
                    out_arr = np.asarray(self._interpreter.get_tensor(od["index"]))
                    scale, zp = od.get("quantization", (0.0, 0))
                    if np.issubdtype(out_arr.dtype, np.integer) and scale and float(scale) > 0.0:
                        out_arr = (out_arr.astype(np.float32) - float(zp)) * float(scale)
                    else:
                        out_arr = out_arr.astype(np.float32, copy=False)
                    raw_outs.append(out_arr)
            except Exception as exc:
                raise InferenceError(
                    f"TFLite inference failed: {exc}",
                    code="TFLITE_INFERENCE_FAILED",
                    details={"input_shape": list(tensor.shape)},
                    remediation="Verify the .tflite model input shape and delegate.",
                ) from exc

            # Ultralytics TFLite exports often emit normalized [0, 1] box coordinates.
            if len(raw_outs) == 1 and raw_outs[0].ndim == 3 and raw_outs[0].size > 0:
                arr0 = raw_outs[0]
                if arr0.shape[1] < arr0.shape[2]:
                    # (1, 4+C, N) — scale only box channels 0..3, never class scores!
                    if arr0.shape[1] >= 4 and float(np.max(np.abs(arr0[:, :4, :]))) <= 2.0:
                        arr0 = arr0.copy()
                        arr0[:, 0:4:2, :] *= float(self.input_hw[1])
                        arr0[:, 1:4:2, :] *= float(self.input_hw[0])
                        raw_outs[0] = arr0
                elif arr0.shape[2] >= 4 and float(np.max(np.abs(arr0[:, :, :4]))) <= 2.0:
                    arr0 = arr0.copy()
                    arr0[:, :, 0:4:2] *= float(self.input_hw[1])
                    arr0[:, :, 1:4:2] *= float(self.input_hw[0])
                    raw_outs[0] = arr0

            decoded = _decode_yolo_output(
                raw_outs,
                conf_threshold=conf,
                iou_threshold=iou_threshold,
                original_shapes=[image.shape[:2]],
                ratios=[ratio],
                pads=[pad],
                class_names=self.names,
                max_det=self.max_det,
                end2end_hint=self.end2end,
            )
            detections.extend(decoded[:1])
        return detections


class NCNNAdapter(BaseDetectionModel):
    """Edge adapter for Tencent NCNN models (`.param` + `.bin` or `*_ncnn_model/`)."""

    backend_name = "ncnn"

    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
        class_names: Optional[Any] = None,
        imgsz: Optional[Tuple[int, int]] = None,
        max_det: int = 300,
        **kwargs: Any,
    ):
        p = Path(model_path)
        if p.is_dir():
            params = sorted(p.glob("*.param"))
            bins = sorted(p.glob("*.bin"))
            if not params or not bins:
                raise ModelNotFoundError(
                    f"NCNN directory must contain .param and .bin files: {model_path}",
                    code="MODEL_NOT_FOUND",
                    details={"path": str(model_path)},
                )
            param_path, bin_path = str(params[0]), str(bins[0])
        else:
            param_path = str(p)
            bin_path = str(p.with_suffix(".bin"))
            if not Path(param_path).is_file() or not Path(bin_path).is_file():
                raise ModelNotFoundError(
                    f"NCNN .param or .bin file not found: {param_path} / {bin_path}",
                    code="MODEL_NOT_FOUND",
                    details={"param": param_path, "bin": bin_path},
                )

        try:
            import ncnn
        except ImportError as exc:
            raise MissingDependencyError(
                "NCNN backend requires the 'ncnn' package.",
                code="MISSING_OPTIONAL_DEPENDENCY",
                remediation="Install with: pip install ncnn",
            ) from exc

        self._ncnn = ncnn
        self._net = ncnn.Net()
        use_vulkan = str(device or "").strip().lower() in ("vulkan", "gpu")
        if hasattr(self._net, "opt") and use_vulkan:
            self._net.opt.use_vulkan_compute = True
        try:
            rc_param = self._net.load_param(param_path)
            rc_bin = self._net.load_model(bin_path)
            if (isinstance(rc_param, int) and rc_param != 0) or (isinstance(rc_bin, int) and rc_bin != 0):
                raise RuntimeError(f"load_param={rc_param}, load_model={rc_bin}")
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load NCNN model {param_path!r}: {exc}",
                code="MODEL_LOAD_FAILED",
                details={"param": param_path, "bin": bin_path, "error": str(exc)},
            ) from exc

        metadata = RKNNLiteAdapter._load_metadata(param_path)
        meta_hw = metadata.get("imgsz") or imgsz or (640, 640)
        if isinstance(meta_hw, int):
            meta_hw = (meta_hw, meta_hw)
        self.input_hw = (int(meta_hw[0]), int(meta_hw[1]))
        self.max_det = int(max_det)
        self.end2end = _metadata_flag(metadata, "end2end")
        resolved_names = _parse_names(class_names if class_names is not None else metadata.get("names"))
        super().__init__(model_path=param_path, device="cpu", **kwargs)
        self.device = "vulkan" if use_vulkan else "cpu"
        self.names = resolved_names
        in_names = (list(self._net.input_names()) if hasattr(self._net, "input_names") else []) or ["in0"]
        out_names = (list(self._net.output_names()) if hasattr(self._net, "output_names") else []) or ["out0"]
        self._in_name = in_names[0]
        self._out_names = out_names

    def predict_batch(self, images: List[np.ndarray], conf: float = 0.25, **kwargs: Any) -> List[List[Dict[str, Any]]]:
        if not images:
            return []
        cv2 = _require_cv2()
        iou_threshold = float(kwargs.get("iou", 0.45))
        detections: List[List[Dict[str, Any]]] = []
        for image in images:
            img = image
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.ndim == 3 and img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            letterboxed, ratio, pad = _letterbox(img, self.input_hw)
            try:
                mat_in = self._ncnn.Mat.from_pixels(
                    np.ascontiguousarray(letterboxed),
                    self._ncnn.Mat.PixelType.PIXEL_BGR2RGB,
                    self.input_hw[1],
                    self.input_hw[0],
                )
                mat_in.substract_mean_normalize([0.0, 0.0, 0.0], [1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0])
                ex = self._net.create_extractor()
                ex.input(self._in_name, mat_in)
                raw_outs = []
                for out_name in self._out_names:
                    ret, mat_out = ex.extract(out_name)
                    if isinstance(ret, int) and ret != 0:
                        raise RuntimeError(f"ncnn extractor.extract({out_name!r}) returned {ret}")
                    arr = np.asarray(mat_out, dtype=np.float32)
                    if arr.ndim == 2:
                        arr = np.expand_dims(arr, axis=0)
                    raw_outs.append(arr)
            except Exception as exc:
                raise InferenceError(
                    f"NCNN inference failed: {exc}",
                    code="NCNN_INFERENCE_FAILED",
                    details={"input_hw": list(self.input_hw)},
                ) from exc

            decoded = _decode_yolo_output(
                raw_outs,
                conf_threshold=conf,
                iou_threshold=iou_threshold,
                original_shapes=[image.shape[:2]],
                ratios=[ratio],
                pads=[pad],
                class_names=self.names,
                max_det=self.max_det,
                end2end_hint=self.end2end,
            )
            detections.extend(decoded[:1])
        return detections
