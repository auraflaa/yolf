---
title: "YOLF-S"
description: "YOLF-S: static-first small-object processing for aerial, satellite, and maritime imagery with tile routing and dynamic zoom."
---

# YOLF-S

`YOLFS` is the static-first preset for small-object domains such as aerial,
satellite, and maritime imagery. It evaluates a complete static grid, routes
each tile to direct output or refinement, then fuses static and dynamic
candidates with one shared global fusion pass.

## Use it when

- Objects are small and dense, and a coverage guarantee matters.
- You want a predictable static pass before targeted refinement.
- You are deploying on a CPU or OpenVINO CPU path and want a static-first
  schedule.
- You need routing provenance for diagnostics.

## Pipeline

1. **Static grid** covers the image with `tile_size` and `overlap`.
2. **Batched static inference** evaluates the grid.
3. **Tile-level routing** assigns each tile a direct or refinement route using
   tile density and `route_conf`.
4. **Dynamic zoom** evaluates `target_tile_size` crops for refinement
   candidates.
5. **Shared fusion** runs one global fusion pass over static and dynamic
   candidates, with scale-aware zoom filtering.

## Key controls

| Parameter | Default | Effect |
|---|---|---|
| `tile_size` / `grid_size` | `640` | Static tile size |
| `target_tile_size` | `320` | Dynamic crop size |
| `overlap` | `0.0` | Static grid overlap |
| `max_targets` | `6` | Dynamic crop budget |
| `routing` | `true` | Tile-level effective-radius routing |
| `route_conf` | `0.05` | Minimum confidence for routing |
| `dynamic` | `true` | Dynamic refinement pass |
| `dynamic_select` | `uncertain` | `uncertain`/`cover`/`density`, `effective_radius`, or `score`/`frs` |
| `class_aware` | `true` | Per-class NMS grouping |
| `diagnostics` | `false` | Routing provenance in results/JSON |

Full aliases and presets: [Hyperparameters](../hyperparameters.md).

## Example

```python
from yolf import YOLFS

# "yolo26s.pt" is an example checkpoint; use any supported detector.
detector = YOLFS(model="yolo26s.pt", device="intel:cpu")
result = detector.predict("aerial.tif")
print(result.count, result.tiles_evaluated, result.zoom_crops)
result.save("aerial_annotated.jpg")
```

```bash
yolf predict --model yolo26s.pt aerial.tif --variant s --device intel:cpu
yolf predict --model yolo26s.pt aerial.tif --variant s --diagnostics --json
```

## Trade-offs

- The complete static grid is the cost of the coverage guarantee.
- Routing and dynamic zoom add work; `max_targets=0` or `dynamic=false` can
  reduce it when the scene does not need refinement.
- It is optimized for small-object domains. For mixed-scale general imagery,
  compare with Base; for crowded refinement-first behavior, compare with A.
