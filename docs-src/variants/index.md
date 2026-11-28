---
title: "Choose a YOLF variant"
description: "Compare YOLF Base, YOLF-A, and YOLF-S by use case, operating strategy, compute profile, and first command."
---

# Choose a variant

YOLF has one orchestration core and three operating presets. They share the
same API, detector adapters, parameter names, and output schema. The difference
is **where the compute goes**.

| | YOLF Base | YOLF-A | YOLF-S |
|---|---|---|---|
| **Class** | `YOLF` | `YOLFA` | `YOLFS` |
| **Strategy** | Discovery + coverage grid + uncertainty-driven zoom | Refinement-first target queue, then residual coverage | Static grid + tile-level routing + dynamic zoom |
| **Best for** | General high-resolution imagery with mixed object scales | Crowded scenes where small targets are the priority | Aerial, satellite, and maritime small-object domains |
| **Compute profile** | Balanced | Spends first on refinement | Predictable static pass |
| **Coverage** | Native-resolution coverage grid | Residual coverage after refinement | Full static grid |
| **Fusion** | global fusion | global fusion | Shared global fusion |

## Which one should I start with?

- **Start with Base** for a new dataset or when object scales vary widely.
- **Try YOLF-A** when recall on small, crowded targets matters more than a
  uniform first pass. It refines first and fills the remaining coverage after.
- **Try YOLF-S** for aerial, satellite, or maritime scenes, or when you want a
  static-first pass with tile-level routing.
- **Use `--preset fast`** for interactive runs.

No variant is universally best — see [Benchmarks](../benchmarks.md) for
empirical accuracy, latency, and VRAM trade-offs (`YOLF-A` trims latency by
10–25% at identical AP; `YOLF-S` cuts peak VRAM by 23–42% on small-object
domains while trading foreground-heavy CCTV accuracy). Compare them on a
representative sample of your own imagery before choosing for production.

## Shared interface

```python
from yolf import YOLF, YOLFA, YOLFS

# "yolo26s.pt" is an example checkpoint; use any supported detector.
base = YOLF(model="yolo26s.pt", device="cpu")
aggressive = YOLFA(model="yolo26s.pt", device="cpu")
small_object = YOLFS(model="yolo26s.pt", device="cpu")
```

The same detector instance can be reused across images. A per-call
`variant="s"` switch starts from that variant's defaults and carries only
user-supplied values. See [Hyperparameters](../hyperparameters.md) for the full
parameter and preset reference.

## Working ideas

| Idea | Start with | First command |
|---|---|---|
| General high-resolution survey | Base | `yolf predict --model yolo26s.pt scene.jpg --variant base --device cpu` |
| Crowded scene, small targets first | A | `yolf predict --model yolo26s.pt crowd.jpg --variant a --device cpu` |
| Aerial or satellite tile survey | S | `yolf predict --model yolo26s.pt aerial.tif --variant s --device intel:cpu` |
| Interactive check | Base + `fast` | `yolf predict --model yolo26s.pt scene.jpg --preset fast --device cpu` |
| Reproducible comparison | Base/A/S | Run the same manifest through each variant |
| Routing inspection | S | `yolf predict --model yolo26s.pt aerial.tif --variant s --diagnostics --json` |

## Variant guides

- [YOLF Base](base.md) — balanced adaptive tiling for mixed scales.
- [YOLF-A](a.md) — refinement-first processing for crowded scenes.
- [YOLF-S](s.md) — static-first processing for aerial and satellite imagery.
