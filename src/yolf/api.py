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
YOLF High-Level Python Package API
==================================
Provides user-facing classes (YOLF, YOLFA, YOLFS) and functions (detect, predict)
allowing YOLF to be used as a Python library on file paths, NumPy arrays,
and PIL Images without needing an HTTP server.
"""

import os
import time
from pathlib import Path
from typing import Union, List, Dict, Any, Optional, Tuple
import cv2
import numpy as np
import torch

try:
    from common.device import select_device, DEFAULT_DEVICE
    from common.models import BaseDetectionModel, create_model_adapter, MockDetectionModel
    from common.weights import get_weights_dir, resolve_model_weights, download_model_weights
    from common.image_loader import load_image
    from common.exceptions import (
        YOLFError,
        InvalidImageError,
        ConfigurationError,
        ModelNotFoundError,
        ModelLoadError,
        InferenceError,
        HardwareDeviceError,
    )
except ImportError:
    from src.common.device import select_device, DEFAULT_DEVICE
    from src.common.models import BaseDetectionModel, create_model_adapter, MockDetectionModel
    from src.common.weights import get_weights_dir, resolve_model_weights, download_model_weights
    from src.common.image_loader import load_image
    from src.common.exceptions import (
        YOLFError,
        InvalidImageError,
        ConfigurationError,
        ModelNotFoundError,
        ModelLoadError,
        InferenceError,
        HardwareDeviceError,
    )


# Default configurations for each framework
DEFAULT_BASE_CONFIG = {
    "variant": "base",
    "grid_size": 640,
    "zoom_size": 320,
    "enable_zoom": True,
    "overlap_ratio": 0.2,
    "confidence": 0.25,
    "iou_threshold": 0.4,
    "alpha_c": 1.0,
    "centrality_mode": "v4",
    "grid_edge_drop": True,
    "zoom_filter": True,
    "base_trust_px": 160,
    "fragment_contain": 0.8,
    "frs": True,
    "frs_dynamic": True,
}

DEFAULT_A_CONFIG = {
    "variant": "a",
    "confidence": 0.25,
    "iou_threshold": 0.4,
    "cluster_eps": 120,
    "cluster_min_samples": 2,
    "refinement_first": True,
    "enable_zoom": True,
    "residual_coverage": True,
    "alpha_c": 1.0,
    "centrality_mode": "v4",
}

DEFAULT_S_CONFIG = {
    "variant": "s",
    "skip_base_pass": True,
    "static_grid": True,
    "grid_size": 640,
    "zoom_size": 320,
    "routing": True,
    "r_eff_threshold": 0.35,
    "enable_zoom": True,
    "confidence": 0.25,
    "iou_threshold": 0.4,
    "alpha_c": 1.0,
    "centrality_mode": "v4",
}


class DetectionResult:
    """
    Encapsulates detection outputs, latencies, tile allocation telemetry,
    and post-run numeric analysis.

    All post-run metrics and analytics are computed and stored cleanly as
    numerical variables (int, float, ndarray, dict) directly on this object,
    avoiding heavy charting libraries while providing complete numeric telemetry.

    Attributes:
        boxes: NumPy array of shape (N, 4) in [x1, y1, x2, y2] coordinates.
        scores: NumPy array of shape (N,) with confidence scores in [0.0, 1.0].
        labels: List of N string class labels.
        class_ids: NumPy array of shape (N,) with integer class IDs.
        orig_shape: Tuple of (height, width) of input image.
        timings: Dict of stage execution latencies in milliseconds.
        stats: Dict of tile allocation and suppression counts.
        metadata: Dict with variant info, device, and hyperparameters.

        Post-Run Numeric Analytics (stored variables):
        count / num_detections: Total detections kept (int).
        class_counts: Frequency map of detected labels (Dict[str, int]).
        mean_confidence: Mean confidence score (float).
        std_confidence: Standard deviation of confidence (float).
        min_confidence / max_confidence: Confidence range (float).
        box_areas: Array of bounding box areas in px² (np.ndarray).
        mean_box_area / median_box_area: Mean and median box area (float).
        min_box_area / max_box_area: Area range (float).
        small_objects: Detections with area < 1024 px² (32x32 px COCO standard) (int).
        medium_objects: Detections with 1024 <= area <= 9216 px² (int).
        large_objects: Detections with area > 9216 px² (96x96 px COCO standard) (int).
        small_object_ratio: Ratio of small objects to total detections (float).
        density_per_mp: Number of detections per 1,000,000 image pixels (float).
        coverage_ratio: Total bounding box area divided by image area (float).
        latency_ms: Total pipeline latency in milliseconds (float).
        fps: Inferred throughput in frames per second (float).
        tiles_evaluated: Number of static/coverage grid slices processed (int).
        zoom_crops: Number of dynamic Layer 2 zoom crops processed (int).
        total_patches: Total image patches submitted to detector (int).
        pixels_processed: Cumulative pixel count evaluated across patches (int).
        pixel_amplification: Ratio of evaluated pixels to original image pixels (float).
        analytics: Dictionary containing all computed numeric variables (Dict[str, Any]).
    """
    def __init__(
        self,
        boxes: Union[np.ndarray, List[List[float]]],
        scores: Union[np.ndarray, List[float]],
        labels: List[str],
        class_ids: Optional[Union[np.ndarray, List[int]]] = None,
        orig_shape: Optional[Tuple[int, int]] = None,
        timings: Optional[Dict[str, float]] = None,
        stats: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        source_image: Optional[np.ndarray] = None,
    ):
        self.boxes = np.asarray(boxes, dtype=np.float32) if len(boxes) > 0 else np.zeros((0, 4), dtype=np.float32)
        self.scores = np.asarray(scores, dtype=np.float32) if len(scores) > 0 else np.zeros((0,), dtype=np.float32)
        self.labels = list(labels)
        if class_ids is not None and len(class_ids) > 0:
            self.class_ids = np.asarray(class_ids, dtype=np.int32)
        else:
            self.class_ids = np.zeros(len(self.labels), dtype=np.int32)
        self.orig_shape = orig_shape
        self.timings = timings or {}
        self.stats = stats or {}
        self.metadata = metadata or {}
        self._source_image = source_image

        # --- Post-Run Numeric Analysis (Computed as pure numerical variables) ---
        self.count: int = len(self.boxes)
        self.num_detections: int = self.count

        # Class counts
        counts: Dict[str, int] = {}
        for l in self.labels:
            counts[l] = counts.get(l, 0) + 1
        self.class_counts: Dict[str, int] = counts

        # Score statistics
        if self.count > 0:
            self.mean_confidence: float = round(float(np.mean(self.scores)), 4)
            self.std_confidence: float = round(float(np.std(self.scores)), 4)
            self.min_confidence: float = round(float(np.min(self.scores)), 4)
            self.max_confidence: float = round(float(np.max(self.scores)), 4)
        else:
            self.mean_confidence = 0.0
            self.std_confidence = 0.0
            self.min_confidence = 0.0
            self.max_confidence = 0.0

        # Bounding box scale & area statistics
        if self.count > 0:
            widths = np.maximum(0.0, self.boxes[:, 2] - self.boxes[:, 0])
            heights = np.maximum(0.0, self.boxes[:, 3] - self.boxes[:, 1])
            self.box_areas: np.ndarray = (widths * heights).astype(np.float32)
            self.mean_box_area: float = round(float(np.mean(self.box_areas)), 2)
            self.median_box_area: float = round(float(np.median(self.box_areas)), 2)
            self.min_box_area: float = round(float(np.min(self.box_areas)), 2)
            self.max_box_area: float = round(float(np.max(self.box_areas)), 2)

            # COCO scale brackets (<32² px = small, 32²-96² px = medium, >96² px = large)
            self.small_objects: int = int(np.sum(self.box_areas < 1024.0))
            self.medium_objects: int = int(np.sum((self.box_areas >= 1024.0) & (self.box_areas <= 9216.0)))
            self.large_objects: int = int(np.sum(self.box_areas > 9216.0))
            self.small_object_ratio: float = round(float(self.small_objects / max(self.count, 1)), 4)
        else:
            self.box_areas = np.zeros((0,), dtype=np.float32)
            self.mean_box_area = 0.0
            self.median_box_area = 0.0
            self.min_box_area = 0.0
            self.max_box_area = 0.0
            self.small_objects = 0
            self.medium_objects = 0
            self.large_objects = 0
            self.small_object_ratio = 0.0

        # Spatial density and coverage
        if self.orig_shape and len(self.orig_shape) >= 2:
            h, w = self.orig_shape[0], self.orig_shape[1]
            img_pixels = float(h * w)
            self.image_pixels: int = int(img_pixels)
            self.density_per_mp: float = round(float(self.count / (img_pixels / 1e6)), 2) if img_pixels > 0 else 0.0
            total_box_area = float(np.sum(self.box_areas)) if self.count > 0 else 0.0
            self.coverage_ratio: float = round(float(total_box_area / img_pixels), 4) if img_pixels > 0 else 0.0
        else:
            self.image_pixels = 0
            self.density_per_mp = 0.0
            self.coverage_ratio = 0.0

        # Latency & FPS
        self.latency_ms: float = round(float(self.timings.get("total_latency_ms", self.timings.get("total_time_ms", 0.0))), 2)
        self.fps: float = round(1000.0 / max(self.latency_ms, 1e-3), 2) if self.latency_ms > 0 else 0.0

        # Tiling & patch telemetry
        self.tiles_evaluated: int = int(self.stats.get("num_tiles", self.stats.get("tiles_evaluated", 0)))
        self.zoom_crops: int = int(self.stats.get("num_zoom_windows", self.stats.get("zoom_crops", 0)))
        default_patches = self.tiles_evaluated + self.zoom_crops + (1 if self.metadata.get("variant") != "s" else 0)
        self.total_patches: int = int(self.stats.get("total_patches", default_patches))
        self.pixels_processed: int = int(self.stats.get("total_pixels_processed", self.total_patches * 640 * 640))
        self.pixel_amplification: float = round(float(self.pixels_processed / max(self.image_pixels, 1)), 2) if self.image_pixels > 0 else 0.0

        # Exportable pure-numeric analytics dictionary
        self.analytics: Dict[str, Any] = {
            "count": self.count,
            "class_counts": self.class_counts,
            "mean_confidence": self.mean_confidence,
            "std_confidence": self.std_confidence,
            "min_confidence": self.min_confidence,
            "max_confidence": self.max_confidence,
            "mean_box_area": self.mean_box_area,
            "median_box_area": self.median_box_area,
            "min_box_area": self.min_box_area,
            "max_box_area": self.max_box_area,
            "small_objects": self.small_objects,
            "medium_objects": self.medium_objects,
            "large_objects": self.large_objects,
            "small_object_ratio": self.small_object_ratio,
            "density_per_mp": self.density_per_mp,
            "coverage_ratio": self.coverage_ratio,
            "latency_ms": self.latency_ms,
            "fps": self.fps,
            "tiles_evaluated": self.tiles_evaluated,
            "zoom_crops": self.zoom_crops,
            "total_patches": self.total_patches,
            "pixels_processed": self.pixels_processed,
            "pixel_amplification": self.pixel_amplification,
        }

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "box": self.boxes[idx].tolist(),
            "score": round(float(self.scores[idx]), 4),
            "label": self.labels[idx],
            "class_id": int(self.class_ids[idx]),
            "area": round(float(self.box_areas[idx]), 2) if idx < len(self.box_areas) else 0.0,
        }

    def __repr__(self) -> str:
        var = self.metadata.get("variant", "YOLF")
        return (
            f"<DetectionResult ({var}): {self.count} detections, "
            f"small: {self.small_objects} ({self.small_object_ratio*100:.1f}%), "
            f"latency: {self.latency_ms:.1f}ms, fps: {self.fps:.1f}>"
        )

    def to_dict(self) -> List[Dict[str, Any]]:
        """Return detections as list of dictionaries."""
        results = []
        for i in range(self.count):
            results.append({
                "box": [round(float(coord), 2) for coord in self.boxes[i]],
                "score": round(float(self.scores[i]), 4),
                "label": self.labels[i],
                "class_id": int(self.class_ids[i]),
                "area": round(float(self.box_areas[i]), 2) if i < len(self.box_areas) else 0.0,
            })
        return results

    def to_pandas(self):
        """Export detections to a pandas DataFrame."""
        try:
            import pandas as pd
            records = []
            for i in range(self.count):
                b = self.boxes[i]
                records.append({
                    "xmin": float(b[0]),
                    "ymin": float(b[1]),
                    "xmax": float(b[2]),
                    "ymax": float(b[3]),
                    "score": float(self.scores[i]),
                    "label": self.labels[i],
                    "class_id": int(self.class_ids[i]),
                    "area": float(self.box_areas[i]) if i < len(self.box_areas) else 0.0,
                })
            return pd.DataFrame(records)
        except ImportError:
            raise ImportError("pandas is required for to_pandas(). Run `pip install pandas`.")

    def to_coco(self) -> List[Dict[str, Any]]:
        """Export detections in COCO-compatible prediction format."""
        coco_preds = []
        for i in range(self.count):
            b = self.boxes[i]
            w = float(b[2] - b[0])
            h = float(b[3] - b[1])
            coco_preds.append({
                "bbox": [float(b[0]), float(b[1]), w, h],
                "score": float(self.scores[i]),
                "category_id": int(self.class_ids[i]),
                "category_name": self.labels[i],
                "area": float(w * h),
            })
        return coco_preds

    def summary(self) -> str:
        """Return a formatted string summarizing numeric telemetry and scale distribution."""
        img_info = f"{self.orig_shape} [{self.image_pixels / 1e6:.2f} MP]" if self.orig_shape else "Unknown"
        lines = [
            "=" * 60,
            f" YOLF Detection & Telemetry Summary [{self.metadata.get('variant', 'base').upper()}]",
            "=" * 60,
            f"  Image Shape:        {img_info}",
            f"  Detections Kept:    {self.count}",
            f"  Mean Confidence:    {self.mean_confidence:.4f} (std: {self.std_confidence:.4f}, min: {self.min_confidence:.4f}, max: {self.max_confidence:.4f})",
            f"  Scale Breakdown:    Small (<32px): {self.small_objects} ({self.small_object_ratio*100:.1f}%) | Med: {self.medium_objects} | Large: {self.large_objects}",
            f"  Mean Box Area:      {self.mean_box_area:.1f} px² (median: {self.median_box_area:.1f} px²)",
            f"  Density / MP:       {self.density_per_mp:.2f} objects/MP (coverage: {self.coverage_ratio*100:.2f}%)",
            f"  Device:             {self.metadata.get('device', 'cpu')}",
            f"  Total Latency:      {self.latency_ms:.2f} ms ({self.fps:.2f} FPS)",
            f"  Tiles Evaluated:    {self.tiles_evaluated}",
            f"  Zoom Crops:         {self.zoom_crops}",
            f"  Total Patches:      {self.total_patches}",
            f"  Pixel Amplification:{self.pixel_amplification:.2f}x",
            "=" * 60,
        ]
        return "\n".join(lines)

    def plot(self, image: Optional[np.ndarray] = None) -> np.ndarray:
        """Draw bounding boxes and labels onto the image (BGR)."""
        img = image if image is not None else self._source_image
        if img is None:
            raise ValueError("No image provided to plot onto.")
        annotated = img.copy()

        for i, (box, score, label) in enumerate(zip(self.boxes, self.scores, self.labels)):
            x1, y1, x2, y2 = map(int, box)
            color = (0, 255, 128)  # High-vis green
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            caption = f"{label} {score:.2f}"
            t_size, _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, y1 - t_size[1] - 4), (x1 + t_size[0], y1), color, -1)
            cv2.putText(annotated, caption, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        return annotated

    def save(self, output_path: Union[str, Path], image: Optional[np.ndarray] = None):
        """Save annotated detection image to disk."""
        annotated = self.plot(image)
        output_path = str(output_path)
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        cv2.imwrite(output_path, annotated)


class ModelDatasetBridge:
    """
    Bridge connecting any BaseDetectionModel adapter (Ultralytics YOLO, RT-DETR,
    Transformers, or Mock) into the Dataset interface expected by YOLF pipelines.
    """
    def __init__(self, model_adapter: BaseDetectionModel, device: str = "cpu"):
        self.model = model_adapter
        self.device = str(device)
        self.torch_device = torch.device("cpu")
        self.dname = "model"
        names_dict = getattr(model_adapter, "id2label", None) or getattr(model_adapter, "names", None) or {}
        if isinstance(names_dict, dict):
            self.names = [names_dict.get(i, str(i)) for i in range(max(len(names_dict), 80))]
        elif isinstance(names_dict, list):
            self.names = list(names_dict)
        else:
            self.names = [str(i) for i in range(80)]
        self._seen_labels = set(self.names)

    @property
    def include(self) -> List[str]:
        return list(self._seen_labels)

    def label(self, class_id: int) -> str:
        if 0 <= class_id < len(self.names):
            lbl = self.names[class_id]
        else:
            lbl = str(class_id)
        self._seen_labels.add(lbl)
        return lbl

    def predict(self, image: np.ndarray, conf: float = 0.25, iou: float = 0.45, patch_no: Any = None):
        dets_list, ratios, dwdhs = self.predict_batch([image], conf=conf, iou=iou)
        return dets_list, ratios[0], dwdhs[0]

    def predict_batch(self, images: List[np.ndarray], conf: float = 0.25, iou: float = 0.45):
        if not images:
            return [], [], []
        raw_batch = self.model.predict_batch(images, conf=conf, iou=iou)
        dets_list = []
        for det_records in raw_batch:
            if not det_records:
                dets_list.append(torch.empty((0, 6), dtype=torch.float32, device=self.torch_device))
            else:
                rows = []
                for d in det_records:
                    b = d["box"]
                    score = float(d.get("score", 0.0))
                    cls_id = float(d.get("class_id", 0))
                    lbl = d.get("label", str(int(cls_id)))
                    self._seen_labels.add(lbl)
                    rows.append([float(b[0]), float(b[1]), float(b[2]), float(b[3]), score, cls_id])
                dets_list.append(torch.tensor(rows, dtype=torch.float32, device=self.torch_device))
        ratios = [1.0] * len(images)
        dwdhs = [(0.0, 0.0)] * len(images)
        return dets_list, ratios, dwdhs


def _load_image_source(source: Any) -> Tuple[np.ndarray, Optional[str]]:
    """Convert source (filepath, Path, numpy array, PIL Image, URL, base64) into BGR numpy array."""
    path_str = str(source) if isinstance(source, (str, Path)) and os.path.exists(str(source)) else None
    bgr_img, _, _ = load_image(source)
    return bgr_img, path_str


class YOLF:
    """
    YOLF: You Look Only Focused
    ===========================
    High-level framework for adaptive small-object detection on high-resolution imagery.

    Supports:
      - variant='base': Standard balanced multi-scale compute allocation.
      - variant='a': Aggressive refinement-first compute allocation.
      - variant='s': Small-object domain variant with static-first tiling and Effective Radius routing.
      - Ultralytics YOLO (v5, v8, v9, v10, 11, World), RT-DETR Transformers, Hugging Face models.

    Args:
        model: Ultralytics model path/name, Hugging Face identifier, or model instance.
        variant: Pipeline variant ('base', 'a', or 's'). Default: 'base'.
        confidence: Minimum confidence threshold. Default: 0.25.
        iou_threshold: Centrality NMS IoU fusion threshold. Default: 0.4.
        grid_size: Coverage grid slice size in pixels. Default: 640.
        zoom_size: Zoom crop window size in pixels. Default: 320.
        enable_zoom: Whether to execute Layer 2 zoom refinement. Default: True.
        overlap_ratio: Overlap ratio between adjacent grid slices. Default: 0.2.
        alpha_c: Power weighting exponent for tile-local centrality scoring. Default: 1.0.
        centrality_mode: Centrality formula ('v4', 'original', 'pe_v4', 'co_v4'). Default: 'v4'.
        base_trust_px: Minimum bounding box side (px) to qualify as trusted base. Default: 160.
        fragment_contain: Suppression threshold for boxes inside trusted base. Default: 0.8.
        frs: Enable Foveated Redundancy Suppression. Default: True.
        frs_dynamic: Enable dynamic object-scale rho sizing for FRS. Default: True.
        routing: Enable tile-level Effective Radius routing (YOLF-S). Default: True.
        r_eff_threshold: Routing threshold for Tile Effective Radius. Default: 0.35.
        cluster_eps: DBSCAN spatial clustering distance (YOLF-A). Default: 120.
        cluster_min_samples: DBSCAN minimum cluster samples (YOLF-A). Default: 2.
        batch_size: Max slice batch size for forward passes. Default: None (auto).
        device: 'cuda', 'mps', 'xpu', 'intel:gpu', 'cpu', or None (auto-detect).
    """
    def __init__(
        self,
        model: Union[str, Any] = "yolov8x.pt",
        variant: str = "base",
        confidence: float = 0.25,
        iou_threshold: float = 0.4,
        grid_size: int = 640,
        zoom_size: int = 320,
        enable_zoom: bool = True,
        overlap_ratio: float = 0.2,
        alpha_c: float = 1.0,
        centrality_mode: str = "v4",
        base_trust_px: int = 160,
        fragment_contain: float = 0.8,
        frs: bool = True,
        frs_dynamic: bool = True,
        routing: bool = True,
        r_eff_threshold: float = 0.35,
        cluster_eps: float = 120,
        cluster_min_samples: int = 2,
        batch_size: Optional[int] = None,
        device: Optional[str] = None,
        **kwargs,
    ):
        # Validate hyperparameters with actionable remediation
        self.variant = variant.lower().strip()
        if self.variant not in ("base", "a", "s"):
            raise ConfigurationError(
                f"Unknown YOLF variant '{variant}'. Expected one of: 'base', 'a', 's'.",
                code="INVALID_VARIANT",
                details={"variant": variant},
                remediation="Choose 'base' (standard balanced), 'a' (aggressive refinement), or 's' (small-object aerial).",
            )
        if not (0.0 < confidence <= 1.0):
            raise ConfigurationError(
                f"Confidence threshold must be in range (0.0, 1.0], got {confidence}.",
                code="INVALID_CONFIDENCE",
                details={"confidence": confidence},
                remediation="Set confidence to a value between 0.0 and 1.0 (e.g. 0.25).",
            )
        if not (0.0 <= iou_threshold <= 1.0):
            raise ConfigurationError(
                f"IoU threshold must be in range [0.0, 1.0], got {iou_threshold}.",
                code="INVALID_IOU",
                details={"iou_threshold": iou_threshold},
                remediation="Set iou_threshold to a value between 0.0 and 1.0 (e.g. 0.4).",
            )
        if grid_size <= 0:
            raise ConfigurationError(
                f"grid_size must be a positive integer, got {grid_size}.",
                code="INVALID_GRID_SIZE",
                details={"grid_size": grid_size},
                remediation="Set grid_size to a positive integer (e.g. 640).",
            )
        if zoom_size <= 0:
            raise ConfigurationError(
                f"zoom_size must be a positive integer, got {zoom_size}.",
                code="INVALID_ZOOM_SIZE",
                details={"zoom_size": zoom_size},
                remediation="Set zoom_size to a positive integer (e.g. 320).",
            )

        self.raw_model = model
        self.device = select_device(device)
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.grid_size = grid_size
        self.zoom_size = zoom_size

        self.enable_zoom = enable_zoom
        self.overlap_ratio = overlap_ratio
        self.alpha_c = alpha_c
        self.centrality_mode = centrality_mode
        self.base_trust_px = base_trust_px
        self.fragment_contain = fragment_contain
        self.frs = frs
        self.frs_dynamic = frs_dynamic
        self.routing = routing
        self.r_eff_threshold = r_eff_threshold
        self.cluster_eps = cluster_eps
        self.cluster_min_samples = cluster_min_samples
        self.batch_size = batch_size
        self.extra_kwargs = kwargs

        # Load appropriate model adapter
        self.model_adapter = create_model_adapter(model, device=self.device)
        self._dataset_bridge = ModelDatasetBridge(self.model_adapter, device=self.device)

        # Post-run numeric tracking variables stored on detector object
        self.last_result: Optional[DetectionResult] = None
        self.last_run_stats: Optional[Dict[str, Any]] = None
        self.history: List[Dict[str, Any]] = []

    def get_config(self) -> Dict[str, Any]:
        """Return the dictionary of active framework hyperparameters."""
        cfg = {
            "variant": self.variant,
            "device": self.device,
            "confidence": self.confidence,
            "iou_threshold": self.iou_threshold,
            "grid_size": self.grid_size,
            "zoom_size": self.zoom_size,
            "enable_zoom": self.enable_zoom,
            "overlap_ratio": self.overlap_ratio,
            "alpha_c": self.alpha_c,
            "centrality_mode": self.centrality_mode,
            "base_trust_px": self.base_trust_px,
            "fragment_contain": self.fragment_contain,
            "frs": self.frs,
            "frs_dynamic": self.frs_dynamic,
            "routing": self.routing,
            "r_eff_threshold": self.r_eff_threshold,
            "cluster_eps": self.cluster_eps,
            "cluster_min_samples": self.cluster_min_samples,
        }
        cfg.update(self.extra_kwargs)
        return cfg

    def predict(self, source: Any, **overrides) -> DetectionResult:
        """
        Execute adaptive inference on the given image source.

        Args:
            source: Image filepath (str or Path), NumPy array (BGR), or PIL Image.
            **overrides: Optional per-call parameter overrides (confidence, enable_zoom, etc.).

        Returns:
            DetectionResult instance with detections, timings, and allocation stats.
        """
        start_time = time.perf_counter()
        img, path_str = _load_image_source(source)
        h, w = img.shape[:2]

        conf = overrides.get("confidence", self.confidence)
        iou_thresh = overrides.get("iou_threshold", self.iou_threshold)
        enable_zoom = overrides.get("enable_zoom", self.enable_zoom)
        dev = overrides.get("device", self.device)
        var = overrides.get("variant", self.variant).lower().strip()

        # Build payload for pipeline
        req_payload = {
            "image": img,
            "image_path": path_str,
            "confidence": conf,
            "threshold": iou_thresh,
            "iou_threshold": iou_thresh,
            "grid_size": overrides.get("grid_size", self.grid_size),
            "zoom_size": overrides.get("zoom_size", self.zoom_size),
            "enable_zoom": enable_zoom,
            "overlap_ratio": overrides.get("overlap_ratio", self.overlap_ratio),
            "alpha_c": overrides.get("alpha_c", self.alpha_c),
            "centrality_mode": overrides.get("centrality_mode", self.centrality_mode),
            "base_trust_px": overrides.get("base_trust_px", self.base_trust_px),
            "fragment_contain": overrides.get("fragment_contain", self.fragment_contain),
            "frs": overrides.get("frs", self.frs),
            "frs_dynamic": overrides.get("frs_dynamic", self.frs_dynamic),
            "routing": overrides.get("routing", self.routing),
            "device": dev,
        }
        req_payload.update(self.extra_kwargs)
        req_payload.update(overrides)

        # Route to appropriate framework execution
        if var in ("s", "yolf_s", "small"):
            try:
                from yolf_s.pipeline import run_pipeline
            except ImportError:
                from src.yolf_s.pipeline import run_pipeline
        elif var in ("a", "yolf_a", "aggressive"):
            try:
                from yolf_a.pipeline import run_pipeline
            except ImportError:
                from src.yolf_a.pipeline import run_pipeline
        else:
            try:
                from yolf.pipeline import run_pipeline
            except ImportError:
                from src.yolf.pipeline import run_pipeline

        try:
            raw_output = run_pipeline(
                json_data=req_payload,
                dataset="default",
                dataset_instance=self._dataset_bridge,
                server_config={"DEVICE": dev},
            )
        except YOLFError:
            raise
        except Exception as err:
            raise InferenceError(
                f"YOLF pipeline execution failed on image shape ({h}x{w}): {err}",
                code="PIPELINE_INFERENCE_FAILED",
                details={"image_shape": [h, w], "variant": var, "device": dev, "error": str(err)},
                remediation="If CUDA Out of Memory, reduce grid_size or run on CPU with device='cpu'.",
            ) from err

        total_time_ms = (time.perf_counter() - start_time) * 1000.0

        # Parse detections
        boxes, scores, labels, class_ids = [], [], [], []
        raw_dets = []
        if isinstance(raw_output, dict):
            raw_dets = raw_output.get("bounding_boxes", raw_output.get("detections", []))
            stage_metrics = raw_output.get("stage_metrics", {})
        elif isinstance(raw_output, list):
            raw_dets = raw_output
            stage_metrics = {}
        else:
            stage_metrics = {}

        for det in raw_dets:
            if isinstance(det, dict):
                # Standardize bounding box extraction
                b = det.get("box", det.get("bbox", [0, 0, 0, 0]))
                boxes.append(b)
                scores.append(det.get("score", det.get("confidence", 0.0)))
                labels.append(det.get("label", det.get("class_name", "object")))
                class_ids.append(det.get("class_id", det.get("class", 0)))

        # Format timings and stats
        timings = {
            "total_latency_ms": total_time_ms,
            "inference_latency_ms": stage_metrics.get("inference_time", stage_metrics.get("static_inference", 0.0)) * 1000.0,
            "fusion_latency_ms": stage_metrics.get("global_nms", 0.0) * 1000.0,
        }
        stats = {
            "num_tiles": stage_metrics.get("total_tiles", stage_metrics.get("static_tiles", 0)),
            "num_zoom_windows": stage_metrics.get("dynamic_crops", stage_metrics.get("zoom_windows", 0)),
            "total_pixels_processed": stage_metrics.get("crop_pixels", 0),
            "final_detections": len(boxes),
        }

        res = DetectionResult(
            boxes=boxes,
            scores=scores,
            labels=labels,
            class_ids=class_ids,
            orig_shape=(h, w),
            timings=timings,
            stats=stats,
            metadata={"variant": var, "device": dev, "model": str(self.raw_model)},
            source_image=img,
        )

        # Store post-run numeric telemetry on detector instance
        self.last_result = res
        self.last_run_stats = res.analytics
        self.history.append(res.analytics)

        return res

    def get_analytics(self) -> Dict[str, Any]:
        """
        Compute aggregate post-run statistics across all processed frames/images.
        Returns pure numeric variables (counts, averages, latencies, FPS).
        """
        if not self.history:
            return {
                "total_images": 0,
                "total_detections": 0,
                "total_small_objects": 0,
                "overall_small_object_ratio": 0.0,
                "average_latency_ms": 0.0,
                "average_fps": 0.0,
                "average_detections_per_image": 0.0,
            }

        total_runs = len(self.history)
        total_dets = sum(h.get("count", 0) for h in self.history)
        total_small = sum(h.get("small_objects", 0) for h in self.history)
        latencies = [h.get("latency_ms", 0.0) for h in self.history]
        avg_lat = round(float(np.mean(latencies)), 2) if latencies else 0.0
        avg_fps = round(1000.0 / max(avg_lat, 1e-3), 2) if avg_lat > 0 else 0.0

        return {
            "total_images": total_runs,
            "total_detections": total_dets,
            "total_small_objects": total_small,
            "overall_small_object_ratio": round(total_small / max(total_dets, 1), 4),
            "average_latency_ms": avg_lat,
            "average_fps": avg_fps,
            "average_detections_per_image": round(total_dets / total_runs, 2),
        }

    def reset_analytics(self):
        """Reset historical run telemetry buffer."""
        self.history.clear()
        self.last_result = None
        self.last_run_stats = None

    def __call__(self, source: Any, **overrides) -> DetectionResult:
        return self.predict(source, **overrides)


class YOLFA(YOLF):
    """
    YOLF-A: Aggressive Refinement Framework
    =======================================
    Prioritizes uncertainty and dense object clusters before residual coverage.
    """
    def __init__(self, model: Union[str, Any] = "yolov8x.pt", **kwargs):
        cfg = DEFAULT_A_CONFIG.copy()
        cfg.update(kwargs)
        cfg["variant"] = "a"
        super().__init__(model=model, **cfg)


class YOLFS(YOLF):
    """
    YOLF-S: Small-Object Domain Variant Framework
    =============================================
    Static-first adaptive inference that skips the initial base pass to prevent
    downsampling collapse on sub-16px objects, routing via Tile Effective Radius.

    Note: YOLF-S is a domain variant tailored for small-object imagery, NOT a successor to Base YOLF.
    """
    def __init__(self, model: Union[str, Any] = "yolov8x.pt", **kwargs):
        cfg = DEFAULT_S_CONFIG.copy()
        cfg.update(kwargs)
        cfg["variant"] = "s"
        super().__init__(model=model, **cfg)


def detect(
    source: Any,
    model: Union[str, Any] = "yolov8x.pt",
    variant: str = "base",
    device: Optional[str] = None,
    **kwargs,
) -> DetectionResult:
    """
    High-level functional interface to run detection with one line.

    Example:
        >>> result = yolf.detect("aerial.jpg", model="yolov8x.pt", variant="s")
    """
    detector = YOLF(model=model, variant=variant, device=device, **kwargs)
    return detector.predict(source)


predict = detect


__all__ = [

    "YOLF",
    "YOLFA",
    "YOLFS",
    "DetectionResult",
    "detect",
    "predict",
    "DEFAULT_BASE_CONFIG",
    "DEFAULT_A_CONFIG",
    "DEFAULT_S_CONFIG",
    "get_weights_dir",
    "resolve_model_weights",
    "download_model_weights",
    "load_image",
    "YOLFError",
    "InvalidImageError",
    "ConfigurationError",
    "ModelNotFoundError",
    "ModelLoadError",
    "InferenceError",
    "HardwareDeviceError",
]
