import numpy as np

from .iou import box_iou_matrix


def match_detections(predictions, groundtruths, iou_threshold=0.5):
    """Greedy per-class matching of predictions to ground truths.

    Args:
        predictions: dict[str, dict] with key "bounding_boxes" containing
            list of {"label": str, "bbox": [x1,y1,x2,y2], "score": float}
        groundtruths: dict[str, list] of {"label": str, "bbox": [x1,y1,x2,y2]}

    Returns:
        dict with keys "tp", "fp", "fn", "scores", "num_gt"
        tp/fp: list of 1/0 per prediction (sorted by score descending)
        fn: int count of unmatched ground truths
        scores: list of float scores (same order as tp/fp)
        num_gt: total number of ground truth objects
    """
    all_scores = []
    all_matched_gt = []
    all_matched_bboxes = []

    total_gt_count = 0

    # Predictions on images without ground truth still count as false
    # positives; iterate the union rather than the GT keys alone.
    for image_name in sorted(set(groundtruths) | set(predictions)):
        gts = groundtruths.get(image_name, [])
        preds_data = predictions.get(image_name, {})
        pred_boxes = preds_data.get("bounding_boxes", []) if isinstance(preds_data, dict) else []

        classes = set()
        for gt in gts:
            classes.add(gt["label"])
        for pred in pred_boxes:
            classes.add(pred["label"])

        total_gt_count += len(gts)

        for cls in sorted(classes):
            cls_gts = [gt for gt in gts if gt["label"] == cls]
            cls_preds = [p for p in pred_boxes if p["label"] == cls]

            if not cls_preds:
                continue

            cls_preds_sorted = sorted(cls_preds, key=lambda p: p["score"], reverse=True)

            if not cls_gts:
                for p in cls_preds_sorted:
                    scores_entry = {
                        "score": p["score"],
                        "image": image_name,
                        "class": cls,
                    }
                    all_scores.append(scores_entry)
                    all_matched_gt.append(False)
                    all_matched_bboxes.append(None)
                continue

            gt_bboxes = np.array([gt["bbox"] for gt in cls_gts], dtype=np.float64)
            pred_bboxes = np.array([p["bbox"] for p in cls_preds_sorted], dtype=np.float64)

            ious = box_iou_matrix(pred_bboxes, gt_bboxes)

            gt_matched = [False] * len(cls_gts)

            for pred_idx, pred in enumerate(cls_preds_sorted):
                scores_entry = {
                    "score": pred["score"],
                    "image": image_name,
                    "class": cls,
                }
                all_scores.append(scores_entry)

                matched = False
                best_iou = iou_threshold
                best_gt_idx = -1

                for gt_idx in range(len(cls_gts)):
                    if not gt_matched[gt_idx] and ious[pred_idx, gt_idx] >= best_iou:
                        best_iou = ious[pred_idx, gt_idx]
                        best_gt_idx = gt_idx

                if best_gt_idx >= 0:
                    gt_matched[best_gt_idx] = True
                    matched = True

                all_matched_gt.append(matched)
                all_matched_bboxes.append(
                    cls_gts[best_gt_idx]["bbox"] if best_gt_idx >= 0 else None
                )

    # AP is computed from a global score ranking, not per-image/class order.
    order = sorted(
        range(len(all_scores)),
        key=lambda index: all_scores[index]["score"],
        reverse=True,
    )
    all_matched_gt = [all_matched_gt[index] for index in order]
    all_matched_bboxes = [all_matched_bboxes[index] for index in order]
    all_scores = [all_scores[index] for index in order]

    tp = [1 if m else 0 for m in all_matched_gt]
    fp = [0 if m else 1 for m in all_matched_gt]
    scores = [s["score"] for s in all_scores]

    return {
        "tp": tp,
        "fp": fp,
        "scores": scores,
        "num_gt": total_gt_count,
        "fn": total_gt_count - int(sum(tp)),
        "matched_bboxes": all_matched_bboxes,
    }
