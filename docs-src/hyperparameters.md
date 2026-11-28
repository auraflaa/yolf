---
title: "Hyperparameters"
description: "Canonical YOLF parameter reference: thresholds, tiling, fusion, routing, and precedence for the base, A, and S variants."
---

# Hyperparameters

All parameters are resolved in this order:

1. Explicit API/CLI/HTTP value.
2. Named preset.
3. Variant defaults (`DEFAULT_BASE_CONFIG`, `DEFAULT_A_CONFIG`, `DEFAULT_S_CONFIG`).
4. Variant YAML (`src/yolf/config.yaml`, `src/yolf_a/config.yaml`, `src/yolf_s/config.yaml`).

Canonical names win when an alias and a canonical name are both supplied. The
CLI registers shared flags for both `predict` and `serve`.

## Thresholds and confidence

| Parameter | Aliases / CLI | Effective default | Meaning |
|---|---|---|---|
| `confidence` | `conf`; `--confidence`, `--conf`, `-c` | `0.25` | Final candidate confidence threshold |
| `base_pass_conf` | `base_pass_confidence`; `--base-pass-conf` | `0.05` | Discovery confidence. Low-score priors seed zoom tiles but are filtered from final output |
| `iou_threshold` | `threshold`, `iou`; `--iou-threshold`, `--iou`, `--threshold` | `0.4` | Per-patch detector NMS IoU |
| `base_pass_iou` | `base_pass_iou_threshold`; `--base-pass-iou` | `0.25` | Detector NMS IoU for the discovery pass |
| `global_nms_threshold` | `fusion_iou_threshold`, `gnms_iou_threshold`; `--global-nms-threshold`, `--fusion-iou-threshold` | `0.4` | Fusion/global NMS IoU |

## Tiling and refinement

| Parameter | Aliases / CLI | Base | A | S | Meaning |
|---|---|---|---|---|---|
| `grid_size` | `--grid-size`, `--tile-size` | `640` | `640` | `640` | Coverage/static tile size in pixels |
| `tile_size` | `--static-tile-size` | — | — | `640` | YOLF-S static tile size; `"cell"` uses grid-cell dimensions |
| `target_tile_size` | `zoom_size`, `zoom_tile_size`; `--zoom-size`, `--target-tile-size` | `320` | `320` | `320` | Zoom crop size |
| `grid` | `--grid`, `--no-grid` | `true` | `true` | ignored | Enable the native-resolution coverage grid |
| `grid_placement` | `--grid-placement` | `edge_clipped` | `edge_clipped` | `edge_clipped` | Coverage tile border policy: `edge_clipped` or `boundary_shifted` (shifts border tiles inward to preserve full magnification) |
| `enable_zoom` | `--enable-zoom`, `--no-zoom` | `true` | `true` | ignored | Enable Layer-2 zoom refinement |
| `overlap` | `overlap_ratio`, `static_overlap`; `--overlap-ratio`, `--overlap`, `--static-overlap` | `0.2` | `0.0` | `0.0` | Fractional overlap between adjacent tiles |
| `max_targets` | `--max-targets` | `6` | `6` | `6` | Maximum targeted/zoom crop budget; `0` disables |
| `max_det` | `--max-det` | `300` | `300` | `300` | Detector cap per crop; use `500` to match the paper/baseline protocol |
| `max_patch` | `max_patches`, `patches`; `--max-patch` | `null` | `null` | ignored | Total patch ceiling; `"grid"` means coverage-grid only |
| `target_select` | `--target-select` | `uncertain` | `uncertain` | — | Base/A zoom policy: `uncertain`, `effective_radius`, or legacy `score` |
| `target_min_count` | `--target-min-count` | `2` | `2` | — | Minimum priors required to anchor a window |
| `uncertain_max_score` | `--uncertain-max-score` | `0.5` | `0.5` | — | Upper confidence bound for uncertain priors |
| `uncertain_max_size` | `--uncertain-max-size` | `64` | `64` | — | Upper box side (px) for uncertain priors |
| `zoom_skip_large` | `--zoom-skip-large` | `0` | `0` | — | Skip zoom windows over confident large objects; `0` = off |
| `zoom_skip_score` | `--zoom-skip-score` | `0.25` | `0.25` | — | Confidence threshold for `zoom_skip_large` |
| `zoom_filter` | `--zoom-filter`, `--no-zoom-filter` | `true` | `true` | `true` | Reject truncated/oversized zoom boxes |
| `zoom_max_box` | `--zoom-max-box` | `160` | `160` | `160` | Maximum kept box side from zoom crops |
| `edge_px` | `--edge-px` | `2` | `2` | `2` | Border margin for detecting truncated boxes |

## Fusion and suppression

| Parameter | CLI | Base | A | S | Meaning |
|---|---|---|---|---|---|
| `fusion` | `--fusion` | `centrality_nms` | `centrality_nms` | always centrality | `centrality_nms` or `legacy_gnms` |
| `fusion_centrality_weight` | `--fusion-centrality-weight` | `0.5` | `0.5` | `0.5` | How strongly spatial trust influences fusion ranking; higher values favor centrally located detections |
| `gnms_mode` | `--centrality-mode`, `--gnms-mode` | `centrality` | `centrality` | `centrality` | GNMS kernel: `centrality`, `projection`, `corridor`, `gaussian`, `inner_edge_cdf`, or `super_gaussian` (paper default) |
| `tau_sg` | `--tau-sg` | `0.85` | `0.85` | `0.85` | Flat-top gate scale for `super_gaussian` |
| `tau_scale` | `--tau-scale` | `0.3333` | `0.3333` | `0.3333` | Sigmoid temperature scale for `inner_edge_cdf` |
| `base_trust_px` | `--base-trust-px` | `160` | `160` | — | Base detections above this side receive elevated spatial trust (`0` disables) |
| `grid_edge_drop` | `--grid-edge-drop`, `--no-grid-edge-drop` | `true` | `false` | `false` | Drop grid/static boxes cut by inner tile seams |
| `fragment_contain` | `--fragment-contain` | `0.8` | ignored | ignored | Drop fused boxes contained in trusted base boxes; `0` disables |
| `frs` | `--frs`, `--no-frs` | `true` | `true` | `true` | Avoid redundant refinement windows in already-covered areas |
| `frs_dynamic` | `--frs-dynamic`, `--no-frs-dynamic` | `true` | `true` | `true` | Adapt that suppression to object scale |

!!! note "Kernel aliases"
    `co_v1` is the only retained legacy alias; it maps to `corridor`. Older
    research spellings (`pe`, `pe_v2`, `co`, `co_v4`, `distance`, and
    `projection_*`) now fail with `INVALID_GNMS_MODE`; use the canonical kernel
    name in new configurations.

!!! note "FRS is selection-dependent"
    With the default `target_select="uncertain"` (base/A) or
    `dynamic_select="uncertain"` (S), FRS is bypassed. It becomes active with
    `target_select="effective_radius"` or `"score"` (base/A), or
    `dynamic_select="effective_radius"` / `"score"` / `"frs"` (S).

## Radius, routing, and YOLF-S controls

| Parameter | CLI | Base | A | S | Meaning |
|---|---|---|---|---|---|
| `routing` | `--routing`, `--no-routing` | ignored | ignored | `true` | YOLF-S tile-level routing |
| `route_conf` | `--route-conf` | — | — | `0.05` | Minimum confidence considered for routing |
| `dynamic` | `--dynamic`, `--no-dynamic` | ignored | ignored | `true` | YOLF-S dynamic refinement pass |
| `dynamic_select` | `--dynamic-select` | — | — | `uncertain` | `uncertain`/`cover`/`density`, `effective_radius`, or `score`/`frs` |
| `class_aware` | `--class-aware`, `--class-agnostic` | per-class | per-class | `true` | YOLF-S NMS grouping |
| `diagnostics` | `--diagnostics` | ignored | ignored | `false` | Add YOLF-S routing provenance to results/JSON/API metadata |

## Named presets

| Preset | Values | Purpose |
|---|---|---|
| `default` | `{}` | Variant defaults |
| `fast` | `max_targets=2`, `target_select=score` | Smaller/faster interactive run |
| `effective_radius` | `target_select=effective_radius`, `dynamic_select=effective_radius` | Confidence-sorted zoom placement with Effective Radius placed-tile suppression |
| `paper_campaign` | `gnms_mode=super_gaussian`, `grid_placement=boundary_shifted`, `grid_edge_drop=true`, `fragment_contain=0.0`, `max_targets=8`, `confidence=0.01`, `iou_threshold=0.65`, `max_det=500` | Locked paper benchmark protocol; low-confidence AP@500 scoring (not for everyday inference) |
| `paper` | Alias of `paper_campaign` | Paper benchmark reproduction |
| `campaign_v3` | `confidence=0.01`, `iou_threshold=0.65`, `base_pass_iou=0.25`, `gnms_mode=projection` | Legacy v3 campaign reproduction; not an everyday default |
| `campaign` | Alias of `campaign_v3` | Paper/campaign reproduction |
| `benchmark` | Alias of `campaign_v3` | Paper/campaign reproduction |
| `reproduce_v3` | Alias of `campaign_v3` | Paper/campaign reproduction |

The campaign presets reproduce the low-confidence v3 operating point. They intentionally produce many boxes and are not recommended for
normal inference.

CLI: `yolf predict image.jpg --model yolo26s.pt --preset fast`. Explicit values override the
preset.

## Parameter precedence details

- `YOLF.get_config()` returns the API-level resolved configuration, including
  defaults such as `max_targets`, `target_select`, `fusion`, and `zoom_max_box`.
  Raw pipeline YAML may still add internal-only keys that are not part of this
  public view.
- A per-call variant switch (`detector.predict(image, variant="s")`) starts from
  the target variant's defaults and carries only user-supplied instance values
  and presets. It no longer inherits unrelated base defaults.
- The raw pipelines load `config.yaml` first, then server configuration, then
  request payload values.
