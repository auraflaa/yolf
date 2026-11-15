import numpy as np

from .ap import compute_ap
from .matching import match_detections


def classify_size(bbox_xywh, image_size=None):
    """Classify a detection/ground-truth box by COCO area thresholds.

    Args:
        bbox_xywh: [x, y, width, height] in pixel coordinates
        image_size: unused, for API compatibility

    Returns:
        str: "small", "medium", or "large"
    """
    _, _, w, h = bbox_xywh
    area = w * h
    if area < 32 * 32:
        return "small"
    elif area < 96 * 96:
        return "medium"
    return "large"


def compute_ap_by_size(predictions_xywh, groundtruths_xywh, iou_threshold=0.5):
    """Compute AP stratified by object size (COCO small/medium/large).

    Uses the standard COCO approach: run matching once against all GTs,
    then filter TPs by the matched GT's size category. All FPs count
    across all size categories. Only GTs in the given size category
    contribute to num_gt.

    Args:
        predictions_xywh: dict in xywh format
        groundtruths_xywh: dict in xywh format
        iou_threshold: IoU threshold for matching

    Returns:
        dict: {"AP_small": float, "AP_medium": float, "AP_large": float}
    """
    preds_xyxy = {}
    for fname, pred_data in predictions_xywh.items():
        preds_xyxy[fname] = {"bounding_boxes": []}
        for box in pred_data.get("bounding_boxes", []):
            x, y, w, h = box["bbox"]
            preds_xyxy[fname]["bounding_boxes"].append({
                "label": box["label"],
                "bbox": [x, y, x + w, y + h],
                "score": box["score"],
            })

    gts_xyxy = {}
    for fname, gts in groundtruths_xywh.items():
        gts_xyxy[fname] = []
        for gt in gts:
            x, y, w, h = gt["bbox"]
            gts_xyxy[fname].append({
                "label": gt["label"],
                "bbox": [x, y, x + w, y + h],
            })

    full_result = match_detections(preds_xyxy, gts_xyxy, iou_threshold)

    size_gt_counts = {"small": 0, "medium": 0, "large": 0}
    for fname in groundtruths_xywh:
        for gt in groundtruths_xywh[fname]:
            size_gt_counts[classify_size(gt["bbox"])] += 1

    tp_arr = np.array(full_result["tp"], dtype=np.int32)
    fp_arr = np.array(full_result["fp"], dtype=np.int32)
    matched_bboxes = full_result.get(
        "matched_bboxes", [None] * len(tp_arr)
    )

    results = {}
    for size_name in ["small", "medium", "large"]:
        if size_gt_counts[size_name] == 0:
            results[f"AP_{size_name}"] = 0.0
            continue
        size_tp = []
        for is_tp, matched_bbox in zip(tp_arr, matched_bboxes):
            if is_tp and matched_bbox is not None:
                x1, y1, x2, y2 = matched_bbox
                bbox_xywh = [x1, y1, x2 - x1, y2 - y1]
                size_tp.append(
                    1 if classify_size(bbox_xywh) == size_name else 0
                )
            else:
                size_tp.append(0)
        ap = compute_ap(size_tp, fp_arr.tolist(), size_gt_counts[size_name])
        results[f"AP_{size_name}"] = ap

    return results
