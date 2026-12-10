---
title: "Custom models"
description: "How YOLF stays model-agnostic, which detector libraries own local post-processing, and how to add a supported NMS-based or end-to-end model."
---

# Custom models

YOLF is a tiling, zoom, and fusion layer — not a detector runtime. It wraps a
frozen detector and changes **where** and **at what resolution** that detector
runs. The detector library keeps ownership of its own preprocessing, decode,
and local post-processing.

That boundary is what keeps YOLF model-agnostic. The default supported path is
**NMS-based detection**. End-to-end or set-prediction models are supported only
when their library already handles the post-processing.

## What is supported by default

YOLF supports detectors that return boxes, scores, and labels through a library
adapter. The library handles the model-specific local decode and suppression;
YOLF handles tiling, coverage, and global fusion.

| Library | Typical models | Post-processing owner | Status |
|---|---|---|---|
| Ultralytics | YOLO family, YOLO-World, RT-DETR | Ultralytics decode, NMS, or end-to-end head | **Supported** |
| Torchvision | Faster R-CNN, RetinaNet, FCOS, SSD | Torchvision detection post-processing | **Supported** |
| Hugging Face Transformers | DETR, RT-DETR, and similar detection heads | Transformers `post_process_object_detection` | **Supported** |
| RF-DETR (`rfdetr`) | `RFDETRNano`–`RFDETRLarge` (`"rfdetr:base"`) | RF-DETR `predict()` + `supervision.Detections` | **Supported** |
| Roboflow Inference (`inference`) | Hosted/local Roboflow models (`"roboflow:<id>"`) | Roboflow `infer()` predictions | **Supported** |
| MMDetection (`mmdet`) | MMDet v2/v3 detectors (`"mmdet:<cfg>::<ckpt>"`) | MMDetection `inference_detector()` | **Supported** |
| Detectron2 (`detectron2`) | `DefaultPredictor` instances | Detectron2 `Instances` post-processing | **Supported** |
| ONNX Runtime | ONNX graphs with NMS or end-to-end outputs | The exported graph and the ONNX adapter | **Supported** for CPU/CUDA/TensorRT; other providers preview |
| TensorRT | Serialized engines with NMS or end-to-end outputs | The engine and the TensorRT adapter | **Supported** |
| OpenVINO | IR exports with post-processing | The IR export and the OpenVINO adapter | **Supported** for CPU/GPU |
| RKNN | Standard single-output YOLO exports | The RKNN adapter and the exported graph | Preview |

If your model uses a different library, use that library's detector and its
own post-processing inside an adapter. Do not reimplement its local NMS or
query selection in YOLF.

## What is not supported by default

- **Non-NMS or set-prediction models without library support.** If the library
  does not expose the model's post-processing, YOLF cannot safely fuse its
  outputs yet.
- **Mask-aware global fusion.** YOLF fuses boxes. Segmentation masks, keypoints,
  and other per-instance fields are passed through only when the adapter
  returns a box representation.
- **Custom suppression that conflicts with global fusion.** Keep local
  suppression local. Do not apply a second global pass inside the adapter.

RT-DETR, DETR, and similar models are supported through Ultralytics or Hugging
Face Transformers when those libraries perform the query selection and
post-processing. They are not supported by manually stripping NMS from a model
that expects it.

## Add a model

1. **Prefer a shipped adapter.** Check the [API adapters](../api.md#supported-model-backends-universal-adapters)
   first. Ultralytics, Torchvision, Hugging Face, ONNX Runtime, TensorRT, and
   OpenVINO cover most NMS-based detectors.
2. **Wrap, do not reimplement.** If the model is custom, wrap the library or
   module in an adapter that calls the library's inference and post-processing.
   Return normalized detections; keep the model's own decode and suppression
   inside the adapter.
3. **Keep YOLF's global layer.** YOLF owns coverage tiles, zoom windows,
   coordinate mapping, and the final cross-tile fusion. Do not duplicate those
   inside the adapter.
4. **Validate before scaling.** Run one image through the adapter and compare
   labels, counts, and boxes against the library running alone. Then run a
   representative sample of your imagery and check that global fusion is not
   removing legitimate detections.

## Adapter boundary

| YOLF owns | The detector library owns |
|---|---|
| Coverage grid and zoom placement | Input resize, letterbox, and normalization |
| Coordinate mapping between views | Local decode and class mapping |
| Cross-tile global fusion | Local NMS, query selection, or end-to-end head |
| Output schema and telemetry | Mask/keypoint fields, when present |

If local post-processing is NMS-based, keep it in the adapter. If it is
end-to-end, let the library produce final boxes and pass them through. In both
cases, YOLF only sees normalized detections.

## Validation checklist

- The adapter returns boxes, scores, labels, and class IDs for a batch of
  images.
- Running the library alone and running through YOLF produce comparable
  detections on a single image.
- Local NMS is applied at most once.
- The final global fusion is not suppressing a class that should remain
  separate.
- The same model works through the runtime you plan to deploy; see
  [Runtime support](backend-validation.md).

## Related

- [Supported model backends and adapters](../api.md#supported-model-backends-universal-adapters)
- [Choose a variant](../variants/index.md)
- [Runtime support](backend-validation.md)
- [Examples](../examples.md)
