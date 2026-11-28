---
title: "YOLF Base"
description: "YOLF Base: balanced adaptive tiling with global discovery, a coverage grid, uncertainty-driven zoom, and global fusion."
---

# YOLF Base

`YOLF` is the balanced default. It runs a full-image discovery pass, evaluates a
native-resolution coverage grid, spends zoom crops on uncertain priors, and
fuses every source with global fusion.

## Use it when

- Object scales vary widely across the image.
- You want a general-purpose starting point rather than a domain preset.
- You need a predictable coverage guarantee plus targeted refinement.
- You are comparing variants on a new dataset.

## Pipeline

1. **Discovery** runs the detector over the full image at its native input
   size. Low-confidence priors are kept for routing but filtered from the final
   output.
2. **Coverage grid** tiles the image at `grid_size` with `overlap` so no region
   is skipped.
3. **Uncertainty zoom** selects small or ambiguous priors and evaluates
   `target_tile_size` crops.
4. **Fusion** runs global fusion over base, grid, and zoom detections, with
   grid-edge dropping and fragment containment.

## Key controls

| Parameter | Default | Effect |
|---|---|---|
| `confidence` | `0.25` | Final candidate threshold |
| `iou_threshold` | `0.4` | Per-patch detector NMS |
| `grid_size` | `640` | Coverage tile size |
| `target_tile_size` | `320` | Zoom crop size |
| `overlap` | `0.2` | Coverage tile overlap |
| `max_targets` | `6` | Zoom crop budget |
| `target_select` | `uncertain` | Zoom policy (`uncertain`, `effective_radius`, or legacy `score`) |
| `gnms_mode` | `centrality` | Fusion ranking mode |

Full aliases and presets: [Hyperparameters](../hyperparameters.md).

## Example

```python
from yolf import YOLF

# "yolo26s.pt" is an example checkpoint; use any supported detector.
detector = YOLF(model="yolo26s.pt", variant="base", device="cpu")
result = detector.predict("high_resolution_image.jpg")
print(result.count, result.latency_ms)
result.save("annotated.jpg")
```

```bash
yolf predict --model yolo26s.pt high_resolution_image.jpg --variant base --device cpu
```

## Trade-offs

- The coverage grid guarantees a first pass but costs more than discovery-only
  ablation. Use `--no-grid` only when you deliberately want that comparison.
- Uncertainty zoom favors small and ambiguous priors; for confidence-sorted
  placement with Effective Radius suppression set
  `target_select="effective_radius"` (or `preset="effective_radius"`), or use
  `target_select="score"` for the legacy score-first queue.
- For lower latency at matched accuracy, compare with [YOLF-A](a.md). For
  static-first aerial coverage with lower VRAM, compare with [YOLF-S](s.md).
  See [Benchmarks](../benchmarks.md) for side-by-side numbers.
