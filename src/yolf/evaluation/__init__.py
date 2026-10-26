from .iou import box_iou, box_iou_matrix
from .matching import match_detections
from .ap import compute_ap, evaluate_ap, compute_map
from .pr_curve import compute_pr_curve
from .size_metrics import classify_size, compute_ap_by_size
from .report import EvalReport
from .labels import canonical_label, canonicalize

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
