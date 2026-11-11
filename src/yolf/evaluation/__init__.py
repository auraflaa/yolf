from .ap import compute_ap, compute_map, evaluate_ap
from .iou import box_iou, box_iou_matrix
from .labels import canonical_label, canonicalize
from .matching import match_detections
from .pr_curve import compute_pr_curve
from .report import EvalReport
from .size_metrics import classify_size, compute_ap_by_size

__all__ = [
    "box_iou",
    "box_iou_matrix",
    "match_detections",
    "compute_ap",
    "evaluate_ap",
    "compute_map",
    "compute_pr_curve",
    "classify_size",
    "compute_ap_by_size",
    "EvalReport",
    "canonical_label",
    "canonicalize",
]
