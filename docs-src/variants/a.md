---
title: "YOLF-A"
description: "YOLF-A: refinement-first adaptive processing for crowded scenes and small targets, followed by residual coverage."
---

# YOLF-A

`YOLFA` is the aggressive, refinement-first variant. It spends the target queue
on crowded or uncertain regions first, then fills the remaining coverage. It
does **not** run DBSCAN clustering.

## Use it when

- Small targets are the priority and the scene is crowded.
- You want the first zoom budget spent on the strongest priors.
- Base YOLF's uniform coverage grid is spending too much time on background.
- You can compare recall and latency against Base on the same manifest.

## Pipeline

1. **Discovery** finds candidate objects at full-image scale.
2. **Target queue** sorts priors by score or spatial trust.
3. **Refinement** evaluates zoom crops over the target queue.
4. **Residual coverage** fills the parts of the image not covered by
   refinement.
5. **Fusion** runs global fusion over the combined detections.

## Key controls

| Parameter | Default | Effect |
|---|---|---|
| `confidence` | `0.25` | Final candidate threshold |
| `grid_size` | `640` | Coverage tile size |
| `target_tile_size` | `320` | Refinement crop size |
| `max_targets` | `6` | Refinement budget |
| `target_select` | `uncertain` | Queue policy (`uncertain`, `effective_radius`, or legacy `score`) |
| `overlap` | `0.0` | Residual coverage overlap |
| `fusion` | `centrality_nms` | Fusion pass |

Full aliases and presets: [Hyperparameters](../hyperparameters.md).

## Example

```python
from yolf import YOLFA

# "yolo26s.pt" is an example checkpoint; use any supported detector.
detector = YOLFA(model="yolo26s.pt", device="cpu")
result = detector.predict("crowded_scene.jpg")
print(result.count, result.small_object_ratio, result.latency_ms)
result.save("annotated.jpg")
```

```bash
yolf predict --model yolo26s.pt crowded_scene.jpg --variant a --device cpu
```

## Trade-offs

- Refinement-first behavior depends on the discovery priors. If the detector
  misses a region entirely, residual coverage is the fallback.
- It is not a clustering method and does not add DBSCAN. The gain comes from
  ordering and residual coverage.
- Compare against Base and S on the same images; crowded scenes often reward A,
  while mixed-scale scenes often favor Base.
