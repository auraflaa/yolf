# Copyright 2026 Priyangshu Mukherjee
#
# Licensed under the PolyForm Noncommercial License 1.0.0.
# See the LICENSE file for the full license text.
# Commercial use requires a separate license.

import math
import os
import time
from collections import defaultdict
from functools import reduce
from itertools import combinations as comb

import numpy as np

from yolf.common.centrality import canonical_centrality_mode
from yolf.common.logger import Logger
from yolf.common.spatial import target_window
from yolf.params import canonical_target_select, parse_optional_float


def _debug_enabled() -> bool:
    return str(os.getenv('DEBUG', 'False')).strip().lower() in ('1', 'true', 'yes', 'on')

"""
    Utility functions to merge the predictions of patches from Yolf
"""


def plot_boxes(image, boxes):
    try:
        import cv2
    except ImportError:
        Logger.warning("OpenCV (cv2) not installed; skipping plot_boxes")
        return
    for box in boxes:
        x1, y1, x2, y2, score = box
        x1, y1, x2, y2 = map(round, [x1, y1, x2, y2])
        image = cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), thickness=2)
        image = cv2.putText(image, f"{score:.4f}", (x1, y1 + 23), fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=1, color=(255, 255, 255), thickness=2)
    cv2.imwrite("stitched.jpg", image)


def nms(dets, thresh, sort_by_centrality=False):
    """
    Geometry-Aware Fusion: Resolves overlapping observations based on tile centrality to construct a highly reliable multi-view consensus.
    Returns (keep_indices, suppressed_centralities).
    """
    dets = np.asarray(dets, dtype=float)
    if dets.size == 0 or dets.ndim != 2:
        return [], []
    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]
    centrality = dets[:, 5]
    scores = dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    if sort_by_centrality:
        order = centrality.argsort()[::-1]
    else:
        order = scores.argsort()[::-1]

    keep = []
    suppressed_centralities = []
    while order.size > 0:
        i = order[0]

        # Calculate overlap of box i with all other remaining boxes
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)

        conflict_inds = np.where(ovr > thresh)[0]

        if conflict_inds.size > 0:
            group_indices = np.concatenate(([i], order[conflict_inds + 1]))
            winner = group_indices[np.argmax(centrality[group_indices])]
            keep.append(winner)
            losers = [idx for idx in group_indices if idx != winner]
            suppressed_centralities.extend(
                [round(float(centrality[idx]), 4) for idx in losers]
            )
            order = np.delete(order, np.concatenate(([0], conflict_inds + 1)))
        else:
            keep.append(i)
            order = order[1:]

    return keep, suppressed_centralities


def filter_other_objects(bounding_boxes, label):
    """
    Function to retain target object type and remove other objects
    """
    patches_data = defaultdict(list)
    for data in bounding_boxes:
        patch_num = data["frame_id"]
        patch_cord = data["frame_pos"]
        px1, py1, _, _ = patch_cord

        # Predicted bbox
        bboxes_data = data["bounding_boxes"]
        for bbox_data in bboxes_data:
            bbox = bbox_data["bbox"]
            x, y, w, h = bbox
            curr_label = bbox_data["label"]
            if curr_label != label:
                continue
            conf_score = bbox_data["score"]
            centrality = bbox_data.get("centrality", 0.0)

            # Bbox(x,y,w,h), Patch(px,py), Confidence score(score), Centrality
            patches_data[patch_num].append([x, y, x + w, y + h, conf_score, px1, py1, centrality])

    return patches_data


def eliminate_overlapping_pred_patches(dets, patch_no):
    """
    Identify overlapping predictions at patch level and return both overlapping and non overlapping predictions
    """
    overlapping_preds = set()
    rem_preds = set()
    num_of_bboxes = dets.shape[0]
    if num_of_bboxes == 1:
        for pred in dets:
            temp = pred
            b = temp[:4]
            width, height = temp[5], temp[6]
            conf_score = temp[4]
            centrality = temp[7]
            b_new = map_patch_pred_frame_pred(b, width, height)
            b_new.extend([conf_score, centrality])
            rem_preds.add(tuple(b_new))

    for c in comb(range(num_of_bboxes), 2):
        i, j = c
        bboxes = dets[[i, j]]
        iou = get_iou(bboxes[:, :5])

        # Bbox1
        temp1 = bboxes[0]
        b1 = temp1[:4]
        width, height = temp1[5], temp1[6]
        conf_score = temp1[4]
        centrality = temp1[7]
        b1_new = map_patch_pred_frame_pred(b1, width, height)
        b1_new.extend([conf_score, centrality])

        # Bboox2
        temp2 = bboxes[1]
        b2 = temp2[:4]
        width, height = temp2[5], temp2[6]
        conf_score = temp2[4]
        centrality = temp2[7]
        b2_new = map_patch_pred_frame_pred(b2, width, height)
        b2_new.extend([conf_score, centrality])

        if _debug_enabled():
            if iou > 0 and b1_new[2] < 1000:
                print(b1_new, b2_new, iou)

        if iou > 0:
            overlapping_preds.add(tuple(b1_new))
            overlapping_preds.add(tuple(b2_new))
        else:
            rem_preds.add(tuple(b1_new))
            rem_preds.add(tuple(b2_new))

    overlapping_preds_out = []
    for pred in overlapping_preds:
        overlapping_preds_out.append(list(pred))

    rem_preds_out = []
    for pred in rem_preds:
        rem_preds_out.append(list(pred))

    return overlapping_preds_out, rem_preds_out


def get_iou(bboxes):
    x1 = bboxes[:, 0]
    y1 = bboxes[:, 1]
    x2 = bboxes[:, 2]
    y2 = bboxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    xx1 = np.maximum(x1[0], x1[1])
    yy1 = np.maximum(y1[0], y1[1])
    xx2 = np.minimum(x2[0], x2[1])
    yy2 = np.minimum(y2[0], y2[1])

    w = np.maximum(0.0, xx2 - xx1 + 1)
    h = np.maximum(0.0, yy2 - yy1 + 1)
    inter = w * h
    ovr = inter / (areas[0] + areas[1] - inter)
    return ovr


def get_groupings(dets):
    threshold = 0.09
    groupings = []
    num_of_bboxes = dets.shape[0]
    for c in comb(range(num_of_bboxes), 2):
        i, j = c
        bboxes = dets[[i, j], :]
        iou = get_iou(bboxes)
        if iou > threshold:
            groupings.append(c)

    return groupings


def filter_groupings(groupings):
    combined_groups = defaultdict(set)
    group_idx = 0
    for pair in map(set, groupings):
        groups_with_common_elements = list(filter(lambda group_idx: combined_groups[group_idx] & pair, combined_groups))

        if len(groups_with_common_elements) == 1:
            curr_idx = groups_with_common_elements[0]
            combined_groups[curr_idx].update(pair)
        elif len(groups_with_common_elements) > 1:
            for group in groups_with_common_elements:
                combined_groups[group].update(pair)
            groups_to_be_merged = [combined_groups.pop(group) for group in groups_with_common_elements]
            merged_group = reduce(lambda x, y: x | y, groups_to_be_merged)
            group_idx += 1
            combined_groups[group_idx].update(merged_group)
        else:
            group_idx += 1
            combined_groups[group_idx].update(pair)

    return combined_groups


def filter_groupings_v1(groupings):
    data = defaultdict(set)
    group_idx = -1
    for i in groupings:
        status = [idx for idx in data for num in i if num in data[idx]]
        if len(status) == 0:
            group_idx += 1
            for num in i:
                data[group_idx].add(num)
        elif len(status) == 2:
            continue
        else:
            for num in i:
                data[group_idx].add(num)

    fixed_data = dict()
    new_group_idx = -1
    visited = []
    for g in data.keys():
        visited.append(g)
        groups_with_common_elements = list(filter(lambda group_idx: data[group_idx] & data[g] if (group_idx != g) and (group_idx not in visited) else False, data.keys()))

        new_group = reduce(lambda x, y: x | y, map(lambda idx: data[idx], [g, *groups_with_common_elements]))
        new_group_idx += 1
        fixed_data[new_group_idx] = new_group

    return fixed_data


def get_bbox_with_groupings(groupings_filtered):
    idxs = []
    for group in groupings_filtered:
        idxs.extend(groupings_filtered[group])
    return idxs


def select_bbox(bboxes):
    x1 = np.min(bboxes[:, 0])
    y1 = np.min(bboxes[:, 1])
    x2 = np.max(bboxes[:, 2])
    y2 = np.max(bboxes[:, 3])
    score = np.max(bboxes[:, 4])
    centrality = np.max(bboxes[:, 5])
    merged_bbox = [x1, y1, x2, y2, score, centrality]

    return merged_bbox


def select_bbox_v1(bboxes):
    scores = []

    # Min x1
    minx1_idx = np.argmin(bboxes[:, 0])
    minx1 = bboxes[minx1_idx, 0]
    scores.append(bboxes[minx1_idx, 4])

    # Min y1
    miny1_idx = np.argmin(bboxes[:, 1])
    miny1 = bboxes[miny1_idx, 1]
    scores.append(bboxes[miny1_idx, 4])

    # Max x2
    maxx2_idx = np.argmax(bboxes[:, 2])
    maxx2 = bboxes[maxx2_idx, 2]
    scores.append(bboxes[maxx2_idx, 4])

    # Max x2
    maxy2_idx = np.argmax(bboxes[:, 3])
    maxy2 = bboxes[maxy2_idx, 3]

    scores.append(bboxes[maxy2_idx, 4])
    score = max(scores)
    bbox = [minx1, miny1, maxx2, maxy2, score]

    return bbox


def map_patch_pred_frame_pred(bbox, width, height):
    x1, y1, x2, y2 = bbox
    x, y, w, h = x1, y1, x2-x1, y2-y1
    x_new = x + width
    y_new = y + height
    w_new = x_new + w
    h_new = y_new + h
    return list(map(int, [x_new, y_new, w_new, h_new]))


def merge_patch_predictions(bounding_boxes, label, image, global_nms_threshold=0.3, sort_by_centrality=False):
    """
    Function to merge patch predictions
    """
    object_data = filter_other_objects(bounding_boxes, label)
    if not object_data:
        return [], []

    overlapping_preds = []
    rem_preds = []
    final_bboxes_before_nms = []

    # Iterate through all patches, identify overlapping predictions
    start = time.time()
    for p_num in object_data:
        dets = np.array(object_data[p_num], dtype=float)
        overlapping_pred, rem_pred = eliminate_overlapping_pred_patches(dets, p_num)
        overlapping_preds.extend(overlapping_pred)
        rem_preds.extend(rem_pred)
    if _debug_enabled():
        print(f"Separated boxes into over, rem in {time.time() - start:.4f} seconds")

    sort_key = 5 if sort_by_centrality else 4
    overlapping_preds = sorted(overlapping_preds, key=lambda x: x[sort_key], reverse=True) # sort in descending order
    rem_preds = sorted(rem_preds, key=lambda x: x[sort_key], reverse=True)

    if _debug_enabled():
        print(*enumerate(overlapping_preds), sep='\n')
        print('\n')
        print(*enumerate(rem_preds), sep='\n')

    # Remove non-overlapping predictions from overlapping predictions
    remove_idxs = []
    idx = -1
    start = time.time()
    for pred in rem_preds:
        idx += 1
        if pred in overlapping_preds:
            remove_idxs.append(idx)
        else:
            continue
    rem_preds = np.array(rem_preds)
    rem_preds = np.delete(rem_preds, remove_idxs, axis=0)
    if _debug_enabled():
        print(f"Fixing rem_preds in {time.time() - start:.4f} seconds")

    # Remove redundant overlapping predictions
    all_suppressed_centralities = []
    if len(overlapping_preds):
        overlapping_preds = np.array(overlapping_preds)
        overlapping_preds_after_nms_idxs, suppressed_c1 = nms(overlapping_preds, global_nms_threshold, sort_by_centrality=sort_by_centrality)
        all_suppressed_centralities.extend(suppressed_c1)
        overlapping_preds_after_nms = overlapping_preds[overlapping_preds_after_nms_idxs]
        if _debug_enabled():
            plot_boxes(image=image, boxes=overlapping_preds_after_nms)
        final_bboxes_before_nms.extend(overlapping_preds_after_nms)

    """ Step 3 - Apply min-max for non overlapping predictions """
    groupings = get_groupings(rem_preds)
    groupings_filtered = filter_groupings(groupings)

    for g in groupings_filtered:
        group_idxs = list(groupings_filtered[g])
        bboxes = rem_preds[group_idxs, :]
        selected_bbox = select_bbox(bboxes)
        final_bboxes_before_nms.append(selected_bbox)

    bboxes_with_groupings = get_bbox_with_groupings(groupings_filtered)
    rem_bboxes_idx = set(list(range(rem_preds.shape[0]))) - set(bboxes_with_groupings)
    rem_bboxes_idx = list(rem_bboxes_idx)

    for bbox in rem_preds[rem_bboxes_idx]:
        final_bboxes_before_nms.append(bbox)

    """ Step 4 - Finally apply NMS to overlapping and non-overlapping predictions """
    final_bboxes_before_nms = np.asarray(
        final_bboxes_before_nms, dtype=float
    ).reshape(-1, 6)
    final_bboxes_after_nms_idxs, suppressed_c2 = nms(
        final_bboxes_before_nms,
        global_nms_threshold,
        sort_by_centrality=sort_by_centrality,
    )
    all_suppressed_centralities.extend(suppressed_c2)
    final_bboxes_after_nms = final_bboxes_before_nms[final_bboxes_after_nms_idxs]

    if _debug_enabled():
        print("\nfinal_bboxes_after_nms:")
        print(*final_bboxes_after_nms, sep='\n')

    tiny_box_mask = find_contained_boxes(final_bboxes_after_nms)
    if _debug_enabled():
        print(f"\n{tiny_box_mask=}")
    final_bboxes_after_nms = final_bboxes_after_nms[[not val for val in tiny_box_mask], :]

    # Convert np array to list
    final_bboxes_after_nms_list = []
    for final_bbox in [list(pred) for pred in final_bboxes_after_nms]:
        bbox_json = {
            'bbox': [int(final_bbox[0]),
                     int(final_bbox[1]),
                     int(final_bbox[2]) - int(final_bbox[0]),
                     int(final_bbox[3]) - int(final_bbox[1])],
            'label': label,
            'score': f'{final_bbox[4]}'
        }
        final_bboxes_after_nms_list.append(bbox_json)

    return final_bboxes_after_nms_list, all_suppressed_centralities


def is_smaller_box_contained(target_box, other_box):
    """
    target_box: box that is targeted to be eliminated for lying completely within another box
    """
    # Extract coordinates from xywh format
    larger_x1, larger_y1, larger_x2, larger_y2 = other_box[:4]
    smaller_x1, smaller_y1, smaller_x2, smaller_y2 = target_box[:4]
    pixel_diff_threshold = 2
    if _debug_enabled():
        print(f"\nLarger: {other_box}\nSmaller: {target_box}")
        print(f"{larger_x1 - smaller_x1=}")
        print(f"{smaller_x2 - larger_x2=}")
        print(f"{larger_y1 - smaller_y1=}")
        print(f"{smaller_y2 - larger_y2=}")

    return (
        (larger_x1 - smaller_x1) <= pixel_diff_threshold
        and (smaller_x2 - larger_x2) <= pixel_diff_threshold
        and (larger_y1 - smaller_y1) <= pixel_diff_threshold
        and (smaller_y2 - larger_y2) <= pixel_diff_threshold
    )


def is_box_contained_within_other_boxes(box, other_boxes):
    """
    Suppress a box if it is geometrically contained within any other box.
    Matches the original Yolf behaviour where CONTAINMENT_CONFIDENCE_THRESHOLD=None,
    meaning containment is checked unconditionally (no score guard).
    """
    for other_box in other_boxes:
        if is_smaller_box_contained(target_box=box, other_box=other_box):
            return True
    return False


def find_contained_boxes(boxes):
    boxes = np.asarray(boxes).tolist()
    mask = []

    for i, box in enumerate(boxes):
        # Iterate by index instead of rebuilding a list for every box.
        mask.append(
            any(
                is_smaller_box_contained(target_box=box, other_box=other)
                for j, other in enumerate(boxes)
                if j != i
            )
        )
    return mask


def _gaussian_box_mass(xmin, xmax, ymin, ymax, cx, cy, sigma_x, sigma_y):
    """
    Probability mass of the 2D Gaussian N([cx, cy], diag(sigma_x^2, sigma_y^2))
    contained in the axis-aligned box [xmin, xmax] x [ymin, ymax].

    Used by the ``gaussian`` centrality kernel: the analytic, smooth, 2D analog of the inscribed-ellipse
    "safe zone" of a tile.  Bounded in (0, 1) with strictly positive gradient,
    so no clamp and no plateau.
    """
    sqrt2 = math.sqrt(2.0)
    sx = sqrt2 * sigma_x
    sy = sqrt2 * sigma_y
    delta_x = math.erf((xmax - cx) / sx) - math.erf((xmin - cx) / sx)
    delta_y = math.erf((ymax - cy) / sy) - math.erf((ymin - cy) / sy)
    return 0.25 * delta_x * delta_y


def calculate_centrality(bbox, batch_win_pos, score, gnms_mode, json_data):
    """
    Calculates the centrality score based on the chosen kernel:

    - ``centrality``: plain normalized distance from the tile center (default)
    - ``projection``: scale-weighted projection-effective score
    - ``corridor``: ray-corridor occupancy at the far box edge
    - ``gaussian``: 2D Gaussian coverage integral


    bbox: [x1, y1, x2, y2] (local coordinates relative to the tile)
    batch_win_pos: [tx1, ty1, tx2, ty2] (tile coordinates relative to the image)
    score: float, model confidence score (used as fallback for PE if lambda < 0)
    """
    gnms_mode = canonical_centrality_mode(gnms_mode)
    tile_w = float(batch_win_pos[2] - batch_win_pos[0])
    tile_h = float(batch_win_pos[3] - batch_win_pos[1])
    t_cx, t_cy = tile_w / 2.0, tile_h / 2.0
    obj_cx = (bbox[0] + bbox[2]) / 2.0
    obj_cy = (bbox[1] + bbox[3]) / 2.0

    dist = np.sqrt((obj_cx - t_cx)**2 + (obj_cy - t_cy)**2)

    # --- GNMS v4: principled smooth centrality kernels ---------------------
    # No trig, no division by dist, no clamp.  Bounded in (0, 1) inherently,
    # and strictly monotonic in box size (no saturation plateau).
    if gnms_mode == 'gaussian':
        # 2D Gaussian coverage integral: probability mass of the soft tile
        # kernel that falls inside the object box (true 2D spatial overlap).
        sigma_scale = float(os.getenv("GNMS_SIGMA_SCALE", json_data.get("sigma_scale", 0.25)))
        sigma_x = sigma_scale * tile_w
        sigma_y = sigma_scale * tile_h
        return float(_gaussian_box_mass(
            bbox[0], bbox[2], bbox[1], bbox[3], t_cx, t_cy, sigma_x, sigma_y))
    # Calculate directional boundary limit R_dir
    if dist < 1e-6:
        R_dir = min(tile_w / 2.0, tile_h / 2.0)
        C = 1.0
        E = 0.0
        S = 0.05
    else:
        dx = obj_cx - t_cx
        dy = obj_cy - t_cy
        cos_theta = dx / dist
        sin_theta = dy / dist

        r_dir_x = (tile_w / 2.0) / abs(cos_theta) if cos_theta != 0 else float("inf")
        r_dir_y = (tile_h / 2.0) / abs(sin_theta) if sin_theta != 0 else float("inf")
        R_dir = min(r_dir_x, r_dir_y)
        C = max(0.0, 1.0 - (dist / R_dir))

        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        E = (w / 2.0) * abs(cos_theta) + (h / 2.0) * abs(sin_theta)

        if gnms_mode == "projection":
            beta = float(os.getenv("GNMS_BETA", json_data.get("beta", 0.5)))
            s_min = float(os.getenv("GNMS_S_MIN", json_data.get("s_min", 0.05)))
            S = max(s_min, ((w * h) / (tile_w * tile_h)) ** beta)
        else:
            S = 1.0

    if gnms_mode == 'centrality':
        return float(C)
    if gnms_mode == 'projection':
        lambda_pe = float(os.getenv("GNMS_LAMBDA", json_data.get("lambda_pe", 1.0)))
        if lambda_pe < 0:
            return float(score)
        return float(max(0.0, C * (1.0 - lambda_pe * S * (E / R_dir))))
    if gnms_mode == 'corridor':
        return float(max(0.0, 1.0 - (dist + E) / R_dir))
    # fallback to plain centrality
    return float(C)


def calculate_centrality_many(boxes, batch_win_pos, scores, gnms_mode, json_data):
    """Vectorised :func:`calculate_centrality` for one tile's detections.

    The scalar helper is retained for the FRS/targeting paths, where it is
    called once per candidate.  The tile post-processing loop calls it once per
    detection (hundreds of times per image); this batched form computes exactly
    the same projection/centrality kernels with NumPy and falls back to the
    scalar helper for the Gaussian kernel.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if boxes.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)
    mode = canonical_centrality_mode(gnms_mode)
    if mode == "gaussian":
        return np.asarray(
            [
                calculate_centrality(box, batch_win_pos, score, mode, json_data)
                for box, score in zip(boxes, scores)
            ],
            dtype=np.float64,
        )

    tile_w = float(batch_win_pos[2] - batch_win_pos[0])
    tile_h = float(batch_win_pos[3] - batch_win_pos[1])
    t_cx, t_cy = tile_w / 2.0, tile_h / 2.0
    obj_cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    obj_cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
    dx = obj_cx - t_cx
    dy = obj_cy - t_cy
    dist = np.hypot(dx, dy)
    centered = dist < 1e-6

    safe_dist = np.where(centered, 1.0, dist)
    cos_theta = np.divide(dx, safe_dist, out=np.zeros_like(dx), where=~centered)
    sin_theta = np.divide(dy, safe_dist, out=np.zeros_like(dy), where=~centered)
    abs_cos = np.abs(cos_theta)
    abs_sin = np.abs(sin_theta)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_dir_x = np.where(abs_cos > 0.0, (tile_w / 2.0) / abs_cos, np.inf)
        r_dir_y = np.where(abs_sin > 0.0, (tile_h / 2.0) / abs_sin, np.inf)
    r_dir = np.minimum(r_dir_x, r_dir_y)
    centrality = np.maximum(0.0, 1.0 - dist / r_dir)
    centrality[centered] = 1.0

    if mode == "centrality":
        return centrality

    width = boxes[:, 2] - boxes[:, 0]
    height = boxes[:, 3] - boxes[:, 1]
    extent = (width / 2.0) * abs_cos + (height / 2.0) * abs_sin
    if mode == "corridor":
        return np.maximum(0.0, 1.0 - (dist + extent) / r_dir)
    beta = float(os.getenv("GNMS_BETA", json_data.get("beta", 0.5)))
    s_min = float(os.getenv("GNMS_S_MIN", json_data.get("s_min", 0.05)))
    scale = np.maximum(
        s_min, ((width * height) / (tile_w * tile_h)) ** beta
    )
    lambda_pe = float(os.getenv("GNMS_LAMBDA", json_data.get("lambda_pe", 1.0)))
    if lambda_pe < 0:
        return np.asarray(scores, dtype=np.float64)
    values = np.maximum(
        0.0, centrality * (1.0 - lambda_pe * scale * (extent / r_dir))
    )
    values[centered] = 1.0
    return values


# ---------------------------------------------------------------------------
# Effective Radius & FRS Geometry
# ---------------------------------------------------------------------------
def centroid_in_foveal_zone(cx, cy, zone):
    """True if centroid (cx, cy) lies strictly inside the foveal zone."""
    ex1, ey1, ex2, ey2 = zone
    return ex1 <= cx <= ex2 and ey1 <= cy <= ey2


def effective_radius(obj_scales, alpha_c=1.0, manual_alpha=None, manual_radius=None):
    """Density-aware effective radius (alpha, radius) of a tile or population."""
    n = len(obj_scales)
    alpha_val = parse_optional_float(manual_alpha)
    if alpha_val is not None:
        alpha = alpha_val
    else:
        alpha = alpha_c * math.log10(10 + n)
    radius_val = parse_optional_float(manual_radius)
    if radius_val is not None:
        radius = radius_val
    elif n > 0:
        radius = max(0.1, 1.0 - alpha * (sum(obj_scales) / n))
    else:
        radius = 0.85
    return alpha, radius


def foveal_suppression_zone(x1, y1, x2, y2, half_central):
    """Axis-aligned foveal zone around a tile center."""
    return (x1 + (x2 - x1) * (0.5 - half_central),
            y1 + (y2 - y1) * (0.5 - half_central),
            x1 + (x2 - x1) * (0.5 + half_central),
            y1 + (y2 - y1) * (0.5 + half_central))


# ---------------------------------------------------------------------------
# Centrality-weighted NMS fusion
# ---------------------------------------------------------------------------
def _frames_to_rows(bounding_boxes, label):
    """Map every detection of label to image coordinates."""
    return frames_to_rows_by_label(bounding_boxes).get(
        label, np.zeros((0, 6), dtype=float)
    )


def frames_to_rows_by_label(bounding_boxes):
    """Map every detection to image coordinates, grouped by label.

    The fusion loop needs one row array per class.  Building all classes in a
    single pass avoids rescanning every frame once per label.
    """
    grouped = {}
    for frame in bounding_boxes:
        px, py = frame['frame_pos'][0], frame['frame_pos'][1]
        for b in frame['bounding_boxes']:
            label = b['label']
            x, y, w, h = b['bbox']
            grouped.setdefault(label, []).append(
                [x + px, y + py, x + px + w, y + py + h,
                 float(b['score']), float(b.get('centrality', 0.0))]
            )
    return {
        label: np.asarray(rows, dtype=float).reshape(-1, 6)
        for label, rows in grouped.items()
    }


def _iou_one_to_many(box, boxes):
    """Continuous IoU of one xyxy box against an (M, 4) array."""
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area + areas - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def centrality_nms(rows, iou_threshold=0.4, centrality_weight=0.5):
    """Greedy class-wise NMS ranked by a centrality-weighted score:
    rank = score * ((1 - w) + w * clip(centrality, 0, 1))
    Returns (kept_rows, suppressed_centralities).
    """
    if len(rows) == 0:
        return rows, []
    w = float(centrality_weight)
    # Clip trust at 1: the base-pass sentinel removes the penalty but does
    # not inflate the rank.
    rank = rows[:, 4] * ((1.0 - w) + w * np.clip(rows[:, 5], 0.0, 1.0))
    order = np.argsort(-rank, kind='mergesort')
    keep = []
    suppressed = []
    boxes = rows[:, :4]
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        ious = _iou_one_to_many(boxes[i], boxes[order[1:]])
        losers = order[1:][ious > iou_threshold]
        suppressed.extend([round(float(c), 4) for c in rows[losers, 5]])
        order = order[1:][ious <= iou_threshold]
    return rows[keep], suppressed


# ---------------------------------------------------------------------------
# Uncertainty-driven zoom targeting
# ---------------------------------------------------------------------------
def select_uncertain_windows(candidates, width, height, tile, budget, min_count=2):
    """Greedy max-coverage placement of zoom windows over uncertain priors."""
    if budget <= 0 or not len(candidates):
        return []
    pts = np.asarray(candidates, dtype=float).reshape(-1, 2)
    remaining = np.ones(len(pts), dtype=bool)
    half = tile / 2.0
    windows = []

    def clip_window(cx, cy):
        x1 = int(round(min(max(cx - half, 0), max(width - tile, 0))))
        y1 = int(round(min(max(cy - half, 0), max(height - tile, 0))))
        return x1, y1, min(width, x1 + int(tile)), min(height, y1 + int(tile))

    def covered(win):
        x1, y1, x2, y2 = win
        return remaining & (pts[:, 0] >= x1) & (pts[:, 0] < x2) & (pts[:, 1] >= y1) & (pts[:, 1] < y2)

    while len(windows) < budget and remaining.any():
        best, best_mask = None, None
        best_count = -1
        for i in np.flatnonzero(remaining):
            mask = covered(clip_window(pts[i, 0], pts[i, 1]))
            count = int(mask.sum())
            if count > best_count:
                best, best_mask, best_count = i, mask, count
        if best_mask is None or best_mask.sum() < max(1, int(min_count)):
            break
        win = clip_window(*pts[best_mask].mean(axis=0))
        mask = covered(win)
        if mask.sum() < best_mask.sum():
            win, mask = clip_window(pts[best, 0], pts[best, 1]), best_mask
        windows.append(win)
        remaining &= ~mask
    return windows


def windows_clear_of_large(windows, large_boxes):
    """Scale gate: drop zoom windows that intersect a large object."""
    if not large_boxes:
        return list(windows), 0
    kept = []
    for w in windows:
        wx1, wy1, wx2, wy2 = w
        if any(bx1 < wx2 and bx2 > wx1 and by1 < wy2 and by2 > wy1
               for bx1, by1, bx2, by2 in large_boxes):
            continue
        kept.append(w)
    return kept, len(windows) - len(kept)


def plan_zoom_windows(
    base_detections,
    target_queue,
    width,
    height,
    target_tile,
    budget,
    *,
    target_select='uncertain',
    ocl='image',
    alpha_c=1.0,
    manual_alpha=None,
    manual_radius=None,
    frs_enabled=True,
    frs_dynamic=True,
    uncertain_max_score=0.5,
    uncertain_max_size=64.0,
    target_min_count=2,
    zoom_skip_large=0.0,
    zoom_skip_score=0.25,
):
    """Plan Stage-3 zoom windows under uncertainty-guided or effective-radius policies.

    Supported ``target_select`` modes (via :func:`canonical_target_select`):
    - ``'uncertain'``: greedy max-coverage clustering over low-confidence, small priors.
    - ``'effective_radius'``: confidence-sorted placement that computes the foveal
      suppression zone on each *placed zoom tile* ``(wx1, wy1, wx2, wy2)`` and excludes
      queued priors whose centroids fall inside that zone (respecting constant ``radius``
      or adaptive ``effective_radius`` without being overwritten by ``frs_dynamic``).
    - ``'score'``: legacy score-sorted placement with placed-tile suppression (using
      per-object ratio scaling when ``frs_dynamic=True`` and ``manual_radius`` is unset).
    """
    mode = canonical_target_select(target_select)
    ocl_norm = str(ocl or 'image').strip().lower()
    global_alpha, global_radius = effective_radius(
        [obj['obj_scale'] for obj in target_queue],
        alpha_c,
        manual_alpha,
        manual_radius,
    )
    tile_alpha_list = []
    tile_radius_list = []
    if ocl_norm == 'image':
        tile_alpha_list.append(round(global_alpha, 4))
        tile_radius_list.append(round(global_radius, 4))

    info = {
        'target_select': mode,
        'tile_alpha_list': tile_alpha_list,
        'tile_radius_list': tile_radius_list,
    }
    if budget <= 0:
        return [], info

    if mode == 'uncertain':
        u_score = float(uncertain_max_score)
        u_size = float(uncertain_max_size)
        cands = [
            (
                (o['orig_bbox'][0] + o['orig_bbox'][2]) / 2.0,
                (o['orig_bbox'][1] + o['orig_bbox'][3]) / 2.0,
            )
            for o in base_detections
            if o['score'] < u_score
            and max(o['orig_bbox'][2] - o['orig_bbox'][0],
                    o['orig_bbox'][3] - o['orig_bbox'][1]) <= u_size
        ]
        info['uncertain_candidates'] = len(cands)
        wins = select_uncertain_windows(
            cands, width, height, target_tile, max(0, int(budget)), target_min_count
        )
        skip_large = float(zoom_skip_large or 0)
        info['zoom_skip_large'] = skip_large
        if skip_large > 0:
            skip_score = float(zoom_skip_score)
            large = [
                o['orig_bbox']
                for o in base_detections
                if o['score'] >= skip_score
                and max(o['orig_bbox'][2] - o['orig_bbox'][0],
                        o['orig_bbox'][3] - o['orig_bbox'][1]) >= skip_large
            ]
            wins, skipped = windows_clear_of_large(wins, large)
            info['windows_skipped_large'] = skipped
        return wins, info

    queue = list(target_queue)
    windows = []
    explicit_radius = parse_optional_float(manual_radius)
    while len(windows) < budget and queue:
        target = queue.pop(0)
        tx1, ty1, tx2, ty2 = target['orig_bbox']
        cx = (tx1 + tx2) / 2.0
        cy = (ty1 + ty2) / 2.0

        win = target_window(cx, cy, target_tile, width, height)
        windows.append(win)

        if ocl_norm == 'tile':
            tile_alpha, radius_used = effective_radius(
                [obj['obj_scale'] for obj in queue],
                alpha_c,
                manual_alpha,
                manual_radius,
            )
            tile_alpha_list.append(round(tile_alpha, 4))
            tile_radius_list.append(round(radius_used, 4))
        else:
            radius_used = global_radius

        if mode == 'score' and frs_dynamic and explicit_radius is None:
            obj_w = max(1.0, float(tx2 - tx1))
            obj_h = max(1.0, float(ty2 - ty1))
            ratio = max(obj_w, obj_h) / max(1.0, float(target_tile))
            radius_used = max(0.0, min(1.0, 1.0 - alpha_c * ratio))

        if frs_enabled:
            zone = foveal_suppression_zone(
                win[0], win[1], win[2], win[3], radius_used / 2.0
            )
            queue = [
                obj
                for obj in queue
                if not centroid_in_foveal_zone(
                    (obj['orig_bbox'][0] + obj['orig_bbox'][2]) / 2.0,
                    (obj['orig_bbox'][1] + obj['orig_bbox'][3]) / 2.0,
                    zone,
                )
            ]

    return windows, info


def keep_zoom_detection(bbox_xyxy, win, width, height, max_box, edge_px=2):
    """Scale-aware filter for detections from a zoom (targeted) window."""
    x1, y1, x2, y2 = bbox_xyxy
    if max(x2 - x1, y2 - y1) > max_box:
        return False
    return not touches_inner_edge(bbox_xyxy, win, width, height, edge_px)


def touches_inner_edge(bbox_xyxy, win, width, height, edge_px=2):
    """True if a window-relative box touches a window border that is not also
    an image border, i.e. the object may be cut by the window (EXP-015)."""
    x1, y1, x2, y2 = bbox_xyxy
    wx1, wy1, wx2, wy2 = win
    ww, wh = wx2 - wx1, wy2 - wy1
    if (x1 <= edge_px and wx1 > 0) or (y1 <= edge_px and wy1 > 0):
        return True
    return (x2 >= ww - edge_px and wx2 < width) or (y2 >= wh - edge_px and wy2 < height)


def fragment_origins(boxes, base_boxes, raw_src, min_side, min_frac=0.7, min_score=0.5):
    """EXP-015 mechanism check (payload ``trace_fragments``): among output
    boxes with score >= ``min_score`` lying >= ``min_frac`` inside a trusted
    base box (same definition as :func:`drop_fragments`), count where each came
    from. ``raw_src`` holds (label, image xywh, 'grid'|'zoom', touches inner
    edge) for every tile detection; a box not found there is from the base pass.
    Keys: grid_edge, grid_inner, zoom, base, unmatched (fusion changed coords)."""
    counts = {'grid_edge': 0, 'grid_inner': 0, 'zoom': 0, 'base': 0, 'unmatched': 0}
    kept, n = drop_fragments(boxes, base_boxes, min_frac, min_side, score_margin=float('inf'))
    if not n:
        return counts
    kept_ids = {id(b) for b in kept}
    for b in boxes:
        if id(b) in kept_ids or float(b['score']) < min_score:
            continue
        src = next(
            (
                s
                for s in raw_src
                if s[0] == b['label'] and _xywh_iou(s[1], b['bbox']) >= 0.7
            ),
            None,
        )
        if src is None:
            base = any(
                a['label'] == b['label'] and _xywh_iou(a['bbox'], b['bbox']) >= 0.7
                for a in base_boxes
            )
            counts['base' if base else 'unmatched'] += 1
        elif src[2] == 'zoom':
            counts['zoom'] += 1
        else:
            counts['grid_edge' if src[3] else 'grid_inner'] += 1
    return counts


def _xywh_iou(a, b):
    """Continuous IoU of two ``[x, y, w, h]`` boxes."""
    ax, ay, aw, ah = (float(v) for v in a)
    bx, by, bw, bh = (float(v) for v in b)
    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0


def drop_fragments(boxes, base_boxes, min_frac, min_side, score_margin=0.1):
    """EXP-015 fragment suppression, applied after fusion.

    ``boxes`` are fused outputs and ``base_boxes`` the base-pass keepers, both
    {'bbox': xywh image coords, 'label', 'score': str}. A trusted anchor is a
    base box with longer side >= ``min_side`` that survived fusion. A non-anchor
    box is dropped when >= ``min_frac`` of its area lies inside an anchor of
    the same label and its score does not exceed the anchor's by more than
    ``score_margin``. Returns (kept boxes, number removed).
    """
    def same(a, b):
        """Match a fused box to its base-pass anchor by overlap, not equality.

        Fusion can shift or clip a box by more than a pixel. A strict
        coordinate match silently disables fragment suppression whenever that
        happens, so use an IoU anchor match instead.
        """
        return a['label'] == b['label'] and _xywh_iou(a['bbox'], b['bbox']) >= 0.7

    anchors, anchor_ids = [], set()
    for a in base_boxes:
        if max(a['bbox'][2], a['bbox'][3]) < min_side:
            continue
        hit = next((i for i, b in enumerate(boxes) if same(a, b)), None)
        if hit is not None:
            anchors.append(boxes[hit])
            anchor_ids.add(hit)
    kept, removed = [], 0
    for i, b in enumerate(boxes):
        if i not in anchor_ids:
            x, y, w, h = b['bbox']
            area = max(abs(w * h), 1e-9)
            s = float(b['score'])
            frag = False
            for a in anchors:
                if a['label'] != b['label'] or s > float(a['score']) + score_margin:
                    continue
                ax, ay, aw, ah = a['bbox']
                iw = min(x + w, ax + aw) - max(x, ax)
                ih = min(y + h, ay + ah) - max(y, ay)
                if iw > 0 and ih > 0 and iw * ih / area >= min_frac:
                    frag = True
                    break
            if frag:
                removed += 1
                continue
        kept.append(b)
    return kept, removed



def fuse_centrality_nms_from_rows(rows, label, iou_threshold=0.4, centrality_weight=0.5):
    """Fuse one label's precomputed rows with centrality-weighted NMS."""
    kept, suppressed = centrality_nms(rows, iou_threshold, centrality_weight)
    out = []
    for r in kept:
        x1, y1, x2, y2 = int(r[0]), int(r[1]), int(r[2]), int(r[3])
        out.append({'bbox': [x1, y1, x2 - x1, y2 - y1], 'label': label,
                    'score': f'{r[4]}'})
    return out, suppressed


def fuse_centrality_nms(bounding_boxes, label, iou_threshold=0.4, centrality_weight=0.5):
    """Drop-in replacement for merge_patch_predictions using centrality_nms."""
    rows = _frames_to_rows(bounding_boxes, label)
    return fuse_centrality_nms_from_rows(
        rows, label, iou_threshold, centrality_weight
    )

