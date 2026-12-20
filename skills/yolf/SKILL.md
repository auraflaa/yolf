---
name: yolf
description: Use when running object detection on high-resolution imagery where small or distant objects are missed, choosing between tiled/adaptive inference and single-pass scaling, selecting a YOLF variant (base/A/S), tuning zoom or cross-tile fusion, hitting a latency/VRAM budget, or debugging empty detections, seam-split boxes, OOM, or OpenVINO/ONNX backend errors with YOLF.
license: Apache-2.0
compatibility: Python 3.9+ (3.11+ recommended); requires a user-supplied detector checkpoint. Trust installed `yolf <cmd> --help` and `yolf env --json` for flags and runtimes.
metadata:
  version: "1.0.7"
  package: "yolf"
  docs: "https://auraflaa.github.io/yolf/"
  repository: "https://github.com/auraflaa/yolf"
---

# YOLF (You Only Look Focused)

## Overview

Wrap a **frozen** detector with evidence-driven adaptive inference: global discovery → native coverage grid → targeted zoom crops → geometry-aware fusion.

**Core principle:** Do not tile blindly. Verify that fixed-resolution downscaling actually hurts the target scene and runtime before adding multi-pass overhead.

## When to Use vs. Plain Inference

| Scene / Runtime Condition | Use | Why |
|---|---|---|
| Long side `<= ~2×` detector input, objects clearly visible | Plain inference | Multi-pass overhead adds latency for no recall gain |
| Dynamic large square input allowed on compact thermal scenes (`FLIR Thermal`) | Single-pass `SP-1280` | Edges fixed `640 px` YOLF (`26.86` vs `26.32 AP`) |
| Foreground-heavy CCTV with dynamic input (`MOT17Det`) | Single-pass `SP-1536` | Leads fixed `640 px` YOLF (`35.73` vs `33.76 AP`) |
| Extremely tiny objects, latency unconstrained (`AI-TOD v2`) | Single-pass `SP-2560` | Leads (`3.40` vs `2.55 AP`) at `3.1×` YOLF's latency |
| Fixed `640 px` export (ONNX / OpenVINO / TensorRT) | **YOLF** | Cannot raise single-pass input resolution |
| Mixed foreground + tiny distant targets (`VisDrone-val`) | **YOLF** | Single-pass `640 → 2560` drops `AP_L` by `−6.54`; YOLF keeps `63.26 AP_L` (`26.00 AP`) |
| Uniform slicing (SAHI) bisects objects at tile seams | **YOLF** | Stage 4 boundary filtering + geometry-aware fusion prevent fragments |

## Quick Triage Workflow

1. **Inspect runtime first:** `yolf env --json`. Never assume CUDA/ROCm/XPU/OpenVINO is installed.
2. **Require an explicit checkpoint:** Never invent `--model`. If unspecified, ask the user.
3. **Run one baseline smoke test** (always `--json --quiet` so progress bars stay on stderr):
   ```bash
   yolf predict image.jpg --model checkpoint.pt --device cpu --json --quiet
   ```
4. **Read telemetry before tuning:** Check `total_detections`, `telemetry.small_object_ratio` (`<32² px`), `tiles_evaluated`, `zoom_crops`, and `latency_ms`.
5. **Choose variant:**
   - `base` (`YOLF`): mixed object scales (default).
   - `a` (`YOLFA`): crowded scenes prioritizing small targets; skips redundant residual grid cells covered by zooms (`~10.4%` lower T4 latency than `base` on `VisDrone-val` within `0.01 AP`).
   - `s` (`YOLFS`): dense aerial/satellite/maritime small-object domains; skips global discovery pass.

## Tuning Procedure (One Knob at a Time)

Re-measure on identical hardware, image, and settings after every change:

- **Hit a latency / VRAM budget:**
  1. Set `--max-targets 4` (captures `95.3%` of `K=8` zoom gains on `VisDrone-val`: `26.10` vs `26.23 AP`).
  2. Test `--no-zoom` (`K=0`): uses fewer passes than `SAHI-NMS` on `VisDrone-val` (`6.12` vs `6.19`) while still beating it (`23.46` vs `21.64 AP`).
  3. Switch to `--preset fast` for interactive CPU checks only (never for benchmarks).
  4. Export Ultralytics checkpoints to ONNX/OpenVINO for CPU; shrink `grid_size` or checkpoint size on CUDA OOM.
- **Fix bad detections:**

| Symptom | Root Cause | Action |
|---|---|---|
| `0` detections | Bad path, class mismatch, or high threshold | Verify model/image/classes and `confidence` before changing tiling |
| Tiny objects missed with zoom enabled | `base_pass_conf` too high; Stage 1 never seeded zoom priors | Check `zoom_crops > 0`; if `0`, lower `base_pass_conf` or try `a`/`s` |
| Bisected or duplicate foreground boxes | Cross-tile fusion issue (not per-patch NMS) | Adjust `global_nms_threshold`, `grid_edge_drop`, or `base_trust_px` — not `iou_threshold` |
| 500 noisy boxes flooding downstream UI | Benchmark preset used in production | Switch from `paper_campaign`/`benchmark` (`conf=0.01`, `max_det=500`) to `default` |
| Script fails to parse JSON stdout | Progress bars mixed with stdout | Pass `--json --quiet` |
| Accelerator failure | Missing runtime or unsupported adapter | Retry `--device cpu`; note OpenVINO is Ultralytics-only |

## Common Mistakes & Red Flags

- **Calling `detect(...)` in a loop** — reloads weights every image. Construct `YOLF`/`YOLFA`/`YOLFS` once and reuse `.predict(...)`.
- **Confusing `iou_threshold` and `global_nms_threshold`** — the former is per-patch detector NMS; the latter fuses boxes across tiles.
- **Treating `total_detections` as AP** — box count without ground-truth labels is not an accuracy metric.
- **Comparing mismatched runs** — never compare results with different `confidence`, `grid_size`, or `max_det`.
- **Passing `--api-key` on the CLI** — exposes secrets in process lists. Export `YOLF_SERVER_API_KEY` in the environment instead.
- **Silently running heavy/risky actions** — ask before installing CUDA/ROCm/XPU PyTorch, downloading multi-GB weights, binding `yolf serve` to `0.0.0.0`, or running `yolf update --yes`.

## Verification Checklist

Before declaring success, confirm:
- `yolf env --json` parses and the selected device is available.
- Inference exits `0`, stdout is a single valid JSON object, and any `--output` file exists and is non-empty.
- Final report states exact **checkpoint, variant, device/backend/provider, image, command, `total_detections`, `latency_ms`, `tiles_evaluated`, `zoom_crops`**, plus any CPU fallback or lack of labeled AP evaluation.

## References

- Docs & Benchmarks: https://auraflaa.github.io/yolf/ · https://auraflaa.github.io/yolf/benchmarks/
- YOLF vs. SAHI: https://auraflaa.github.io/yolf/guide/yolf-vs-sahi/
- Runtime Support & Errors: https://auraflaa.github.io/yolf/guide/backend-validation/ · https://auraflaa.github.io/yolf/errors/
- Preprint: https://arxiv.org/abs/2612.08125
