import numpy as np


def compute_pr_curve(tp, fp, num_gt):
    """Compute precision-recall curve data from tp/fp counts.

    Args:
        tp: list of 1/0 per prediction (sorted by score descending)
        fp: list of 0/1 per prediction (sorted by score descending)
        num_gt: total number of ground truth objects

    Returns:
        dict with keys: precision, recall, thresholds (all np.ndarray)
    """
    if num_gt == 0:
        return {
            "precision": np.array([1.0]) if not any(fp) else np.array([0.0]),
            "recall": np.array([0.0]),
            "thresholds": np.array([]),
        }

    tp = np.array(tp, dtype=np.float64)
    fp = np.array(fp, dtype=np.float64)

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)

    recall = tp_cum / num_gt
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-10)

    return {
        "precision": precision,
        "recall": recall,
        "thresholds": np.arange(1, len(tp) + 1),
    }
