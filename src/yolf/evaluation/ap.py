import numpy as np

from .matching import match_detections


def compute_ap(tp, fp, num_gt):
    """Compute 101-point interpolated Average Precision.

    Args:
        tp: list of 1/0 per prediction (sorted by score descending)
        fp: list of 0/1 per prediction (sorted by score descending)
        num_gt: total number of ground truth objects

    Returns:
        float: AP value
    """
    if num_gt == 0:
        return 0.0 if any(fp) else 1.0

    tp = np.array(tp, dtype=np.float64)
    fp = np.array(fp, dtype=np.float64)

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)

    recall = tp_cum / num_gt
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-10)

    precision_interp = np.zeros(101)
    for i, r_target in enumerate(np.linspace(0.0, 1.0, 101)):
        mask = recall >= r_target
        if np.any(mask):
            precision_interp[i] = np.max(precision[mask])

    return float(np.mean(precision_interp))


def _xywh_to_xyxy(bbox):
    x, y, w, h = bbox
    return [x, y, x + w, y + h]


def evaluate_ap(predictions, groundtruths, iou_threshold=0.5):
    """Evaluate Average Precision at a single IoU threshold.

    Args:
        predictions: dict[str, dict] with key "bounding_boxes"
            containing list of {"label": str, "bbox": [x,y,w,h], "score": float}
        groundtruths: dict[str, list]
            of {"label": str, "bbox": [x,y,w,h]}

    Returns:
        tuple: (ap, precision, recall, f1)
    """
    preds_xyxy = {}
    for fname, pred_data in predictions.items():
        preds_xyxy[fname] = {"bounding_boxes": []}
        for box in pred_data.get("bounding_boxes", []):
            preds_xyxy[fname]["bounding_boxes"].append({
                "label": box["label"],
                "bbox": _xywh_to_xyxy(box["bbox"]),
                "score": box["score"],
            })

    gts_xyxy = {}
    for fname, gts in groundtruths.items():
        gts_xyxy[fname] = []
        for gt in gts:
            gts_xyxy[fname].append({
                "label": gt["label"],
                "bbox": _xywh_to_xyxy(gt["bbox"]),
            })

    result = match_detections(preds_xyxy, gts_xyxy, iou_threshold)
    ap = compute_ap(result["tp"], result["fp"], result["num_gt"])

    tp_arr = np.array(result["tp"], dtype=np.float64)
    tp_total = np.sum(tp_arr)
    fp_total = np.sum(result["fp"])

    precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
    recall = tp_total / result["num_gt"] if result["num_gt"] > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return float(ap), float(precision), float(recall), float(f1)


def compute_map(predictions, groundtruths, iou_thresholds=None):
    """Compute COCO-style mAP across multiple IoU thresholds.

    Args:
        predictions: dict[str, dict] in xywh format (same as evaluate_ap)
        groundtruths: dict[str, list] in xywh format
        iou_thresholds: list of IoU thresholds (default: [0.5, 0.55, ..., 0.95])

    Returns:
        dict with keys: mAP, mAP50, mAP75, per_class
    """
    if iou_thresholds is None:
        iou_thresholds = [
            round(float(value), 2)
            for value in np.arange(0.50, 1.00, 0.05)
        ]

    preds_xyxy = {}
    for fname, pred_data in predictions.items():
        preds_xyxy[fname] = {"bounding_boxes": []}
        for box in pred_data.get("bounding_boxes", []):
            preds_xyxy[fname]["bounding_boxes"].append({
                "label": box["label"],
                "bbox": _xywh_to_xyxy(box["bbox"]),
                "score": box["score"],
            })

    gts_xyxy = {}
    for fname, gts in groundtruths.items():
        gts_xyxy[fname] = []
        for gt in gts:
            gts_xyxy[fname].append({
                "label": gt["label"],
                "bbox": _xywh_to_xyxy(gt["bbox"]),
            })

    all_classes = set()
    for fname in groundtruths:
        for gt in groundtruths[fname]:
            all_classes.add(gt["label"])
    for fname in predictions:
        for box in predictions[fname].get("bounding_boxes", []):
            all_classes.add(box["label"])

    ap75_index = min(
        range(len(iou_thresholds)),
        key=lambda index: abs(float(iou_thresholds[index]) - 0.75),
    )
    per_class = {}
    for cls in sorted(all_classes):
        cls_preds = {}
        cls_gts = {}
        for fname in preds_xyxy:
            cls_boxes = [b for b in preds_xyxy[fname]["bounding_boxes"] if b["label"] == cls]
            if cls_boxes:
                cls_preds[fname] = {"bounding_boxes": cls_boxes}
        for fname in gts_xyxy:
            cls_boxes = [b for b in gts_xyxy[fname] if b["label"] == cls]
            if cls_boxes:
                cls_gts[fname] = cls_boxes

        cls_aps = []
        for iou_thr in iou_thresholds:
            result = match_detections(cls_preds, cls_gts, iou_thr)
            ap = compute_ap(result["tp"], result["fp"], result["num_gt"])
            cls_aps.append(ap)
        per_class[cls] = {
            "AP": float(np.mean(cls_aps)),
            "AP50": cls_aps[0],
            "AP75": cls_aps[ap75_index] if cls_aps else 0.0,
        }

    all_aps = [per_class[c]["AP"] for c in per_class]
    mAP = float(np.mean(all_aps)) if all_aps else 0.0
    mAP50 = float(np.mean([per_class[c]["AP50"] for c in per_class])) if per_class else 0.0
    mAP75 = float(np.mean([per_class[c]["AP75"] for c in per_class])) if per_class else 0.0

    return {
        "mAP": mAP,
        "mAP50": mAP50,
        "mAP75": mAP75,
        "per_class": per_class,
    }
