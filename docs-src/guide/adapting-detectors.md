---
title: "Adapting YOLF to a detector"
description: "Swap the detector and its local tile post-processing while keeping YOLF's coverage geometry, centrality, effective-radius routing, and global GNMS fusion."
---

# Adapting YOLF to a detector

YOLF is **model-agnostic at the orchestration level**: it decides *where* and *at
what resolution* a frozen detector runs. It does not change the detector's
weights or architecture.

The shipped adapters cover Ultralytics, ONNX Runtime, TensorRT, OpenVINO, RKNN,
Torchvision, Hugging Face, and custom PyTorch modules. However, **local
tile-level suppression is detector-specific**. A YOLO head, a DETR set
predictor, a segmentation model, and an open-vocabulary detector do not share
the same post-processing semantics. YOLF cannot guarantee that every detector +
local NMS/selection combination behaves identically without integration work.

If your detector is not covered, or if its local post-processing is unusual,
clone the repository and adapt the integration. This page describes what to
keep, what to replace, and where to validate.

!!! warning "Reference implementation, not a universal drop-in"
    Test coordinate mapping, class mapping, per-tile recall, and global fusion
    on your own model and data. A detector that runs is not automatically a
    detector that is integrated correctly.

## Keep these YOLF components

These pieces are detector-independent and should normally stay:

| Component | Where it lives | Why keep it |
|---|---|---|
| Stage orchestration | `src/yolf/pipeline.py`, `src/yolf_a/pipeline.py`, `src/yolf_s/pipeline.py` | Owns discovery, coverage, refinement, and fusion order. |
| Window geometry | `src/yolf/common/spatial.py`, `static_grid`, `select_uncertain_windows`, `dynamic_windows` | Prevents uncovered bands, duplicate residual tiles, and shrunken boundary crops. |
| Coordinate mapping | `map_patch_pred_frame_pred`, `_map_boxes`, `_letterbox` | Converts crop coordinates back to image coordinates. |
| Centrality kernels | `src/yolf/common/centrality.py` | `centrality`, `projection`, `corridor`, `gaussian`, `inner_edge_cdf`, and `super_gaussian` rank candidates consistently. |
| Effective radius / routing | `effective_radius`, `tile_radii`, `route`, `dynamic_windows` (YOLF-S) | Decides which tiles are direct, routed, or refined. |
| Global GNMS / Centrality NMS | `global_nms`, `centrality_nms`, `fuse_centrality_nms` | Suppresses duplicates across tiles using score + centrality, not model-specific NMS. |
| Boundary and scale filters | `keep_zoom_detection`, `touches_inner_edge`, `drop_fragments` | Removes cut fragments and sub-detections. |
| Diagnostics | `diagnostics=True`, `candidates`, `fusion` | Lets you inspect real per-tile candidates and suppression decisions. |
| Configuration / CLI / API | `params.py`, `api.py`, `config.yaml` | Keeps variants, presets, and aliases reproducible. |

## Replace or adapt these pieces

| Component | Where it lives | What to change |
|---|---|---|
| Model adapter | `src/yolf/common/models.py` | Add a `BaseDetectionModel` subclass, or replace `Predictor.dataset_instance` with your inference wrapper. |
| Local decode / NMS | `_decode_yolo_output`, `_class_aware_nms`, Ultralytics NMS handling in the adapter | Match your head: raw YOLO, end-to-end, DETR queries, masks, soft-NMS, Matrix NMS, etc. |
| Preprocessing | `_letterbox`, normalization, input dtype/layout | Match the export: NCHW/NHWC, RGB/BGR, uint8/float, fixed/dynamic batch. |
| Class mapping | dataset `include`, `label()` mapping, class-aware fusion | Keep label IDs consistent between local detection and global fusion. |
| Confidence semantics | adapter `predict_batch`, pipeline `confidence` / `base_pass_conf` | Ensure the detector threshold and YOLF's final threshold are not double-filtering unexpectedly. |
| Batch contract | adapter `predict_batch` | Return one detection list per input crop, in crop-local `xyxy` coordinates. |

## Detector adapter contract

The safest integration point is `BaseDetectionModel.predict_batch`:

```python
class MyDetector(BaseDetectionModel):
    def predict_batch(self, images, conf=0.25, **kwargs):
        # images: list of BGR numpy crops
        # return: list[list[{"box": [x1, y1, x2, y2],
        #                    "score": float,
        #                    "label": str,
        #                    "class_id": int}]]
        ...
```

Requirements:

- One detection list per input crop.
- Boxes in **crop-local pixel `xyxy`** coordinates.
- Scores as floats in `[0, 1]`.
- Labels and class IDs stable across tiles.
- Empty crops return `[]`, not `None`.
- If the export uses letterbox padding, invert the pad and scale before
  returning.

The pipeline maps crop-local boxes to the image using each window's origin.
If your adapter already returns image-global boxes, remove or adapt that
mapping step in the pipeline instead of applying it twice.

## Local suppression vs global GNMS

YOLF's global fusion assumes tile detections are already in a usable state.
There are two valid integration strategies:

1. **Keep local NMS in the adapter.** This is the usual YOLO path. Set
   `class_aware` to match the detector's local semantics, then let global
   Centrality NMS resolve cross-tile duplicates.
2. **Disable local NMS for end-to-end or set-prediction models.** Return top-k
   queries or mask-derived boxes and let global GNMS do the cross-tile
   suppression. Do not re-enable a second NMS without testing.

Avoid applying the same suppression twice with different thresholds. If you
keep local NMS, validate that global GNMS is not removing legitimate
neighbouring objects.

## Step-by-step adaptation

1. Clone the repository and branch from `dev`.
2. Pick the closest variant:
   - Base for general multi-scale scenes.
   - A for refinement-first dense scenes.
   - S for static-grid aerial/satellite scenes.
3. Add a detector adapter and make `predict_batch` satisfy the contract above.
4. Adapt local decode/NMS for your head. Remove model-specific assumptions that
   do not apply (for example, YOLO `4 + classes` channel layout).
5. Keep the crop-to-image mapping, or replace it with an equivalent tested
   transform.
6. Keep global GNMS. Tune `global_nms_threshold`,
   `fusion_centrality_weight`, and `gnms_mode`.
7. Keep effective radius/routing for YOLF-S, or disable routing and use direct
   candidates if your detector does not benefit from it.
8. Validate with diagnostics:

   ```bash
   yolf predict --model yolo26s.pt scene.jpg --variant s --diagnostics --json > capture.json
   ```

   Check `diagnostics.candidates` and `diagnostics.fusion`, then compare the
   final output with the expected count.
9. Add tests for mapping, classes, empty crops, boundary objects, and batch
   size 1 vs N.
10. Benchmark on the target hardware before adopting the adapter.

## Recipes by detector type

### YOLO-family heads

Keep the Ultralytics adapter. Adapt `_decode_yolo_output` only if the export
shape differs. Local NMS is class-aware by default; keep global GNMS class-aware
unless you deliberately want class-agnostic suppression.

### Custom ONNX / TensorRT heads

Replace the decode function and local NMS. Reuse `_letterbox`, inverse pad/scale,
and `_map_boxes` if the export is geometrically standard. Keep the global fusion
path unchanged.

### DETR / set-prediction models

Remove local NMS and return top-k queries. Keep global GNMS for cross-tile
duplicates. Tune `confidence` and `max_targets`; fixed-query models may need a
larger discovery pass or a different refinement budget.

### Segmentation models

Convert masks to boxes (or keep mask-aware suppression) in the adapter. Keep
global GNMS on the box representation unless you implement a mask-aware global
step.

### Soft-NMS / Matrix NMS / custom suppression

Implement it inside the adapter and disable YOLF's local NMS. Keep global GNMS,
or replace it only if you have a tested global alternative.

### Open-vocabulary detectors

Map prompts to stable class IDs before fusion. Keep `class_aware` consistent
with how prompts are grouped.

## What you can remove safely

- Unused variants (`yolf_a`, `yolf_s`, or base) if you only ship one pipeline.
- Unused backends and adapters.
- Legacy `legacy_gnms` fusion if you only use `centrality_nms`.
- Media scripts under `scripts/media` if you do not build documentation assets.
- Benchmark plugins and protocol files you do not use.

Do **not** remove coverage geometry, coordinate mapping, centrality scoring, or
global fusion unless you replace them with tested equivalents. Those are the
parts that make the result YOLF rather than a plain tiled detector.

## Validation checklist

- [ ] One known crop maps back to the original image correctly.
- [ ] Adjacent tiles produce one final object, not duplicates.
- [ ] Classes remain consistent across tiles and fusion.
- [ ] Boundary objects are not dropped incorrectly.
- [ ] Batch size 1 and batch size N produce the same detections.
- [ ] CPU and target-backend results agree within tolerance.
- [ ] `diagnostics.fusion.inputs` equals the number of candidates.
- [ ] Suppressed + kept counts match the stored fusion trace.
- [ ] Tests cover empty crops, no detections, and mixed classes.

## Where to start in the code

| Goal | File |
|---|---|
| Add a detector | `src/yolf/common/models.py` |
| Change ONNX decode | `src/yolf/common/onnx_backend.py` |
| Change stage order or budgets | `src/yolf/pipeline.py`, `src/yolf_a/pipeline.py`, `src/yolf_s/pipeline.py` |
| Change coverage/window geometry | `src/yolf/common/spatial.py` |
| Change centrality kernels | `src/yolf/common/centrality.py` |
| Change global fusion | `src/yolf/utils.py`, `src/yolf_a/utils.py`, `src/yolf_s/utils.py` |
| Change routing / effective radius | `src/yolf_s/utils.py` |
| Inspect per-tile candidates | `diagnostics=True` or `scripts/media/make_assets.py capture` |

If you build a reusable adapter, contribute it on `dev` with tests and a short
note describing the detector's local suppression semantics.
