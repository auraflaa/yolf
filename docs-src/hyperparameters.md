---
title: "Hyperparameters"
description: "Canonical YOLF parameter reference: thresholds, tiling, fusion, centrality kernels, routing, and precedence for the base, A, and S variants."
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
| `enable_zoom` | `--enable-zoom`, `--no-zoom` | `true` | `true` | ignored | Enable Layer-2 zoom refinement |
| `overlap` | `overlap_ratio`, `static_overlap`; `--overlap-ratio`, `--overlap`, `--static-overlap` | `0.2` | `0.0` | `0.0` | Fractional overlap between adjacent tiles |
| `max_targets` | `--max-targets` | `6` | `6` | `6` | Maximum targeted/zoom crop budget; `0` disables |
| `max_patch` | `max_patches`, `patches`; `--max-patch` | `null` | `null` | ignored | Total patch ceiling; `"grid"` means coverage-grid only |
| `target_select` | `--target-select` | `uncertain` | `uncertain` | — | Base/A zoom policy: `uncertain` or `score` |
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
| `fusion_centrality_weight` | `--fusion-centrality-weight` | `0.5` | `0.5` | `0.5` | Rank weight: `score * ((1-w) + w*clip(centrality, 0, 1.5))` |
| `gnms_mode` | `--centrality-mode`, `--gnms-mode` | `centrality` | `centrality` | `centrality` | Centrality kernel |
| `base_trust_px` | `--base-trust-px` | `160` | `160` | — | Base detections above this side get centrality `1.1` |
| `base_centrality_scale` | `--base-centrality-scale` | `0.5` | `0.5` | — | Centrality multiplier for smaller base boxes |
| `grid_edge_drop` | `--grid-edge-drop`, `--no-grid-edge-drop` | `true` | ignored | ignored | Drop grid boxes cut by inner seams |
| `fragment_contain` | `--fragment-contain` | `0.8` | ignored | ignored | Drop fused boxes contained in trusted base boxes; `0` disables |
| `frs` | `--frs`, `--no-frs` | `true` | `true` | `true` | Foveated Redundancy Suppression |
| `frs_dynamic` | `--frs-dynamic`, `--no-frs-dynamic` | `true` | `true` | `true` | Dynamic FRS radius from object scale |

!!! note "FRS is selection-dependent"
    With the default `target_select="uncertain"` (base/A) or
    `dynamic_select="uncertain"` (S), the FRS radius branch is bypassed. FRS
    becomes active when you choose `target_select="score"` (base/A) or
    `dynamic_select="score"` / `"frs"` (S).

## Centrality kernels

| Parameter | CLI | Default | Used by |
|---|---|---|---|
| `sigma_scale` | `--sigma-scale` | `0.25` | Gaussian kernel scale |
| `beta` | `--beta` | `0.5` | `projection` scale exponent |
| `s_min` | `--s-min` | `0.05` | `projection` scale floor |
| `lambda_pe` | `--lambda-pe` | `1.0` | `projection` penalty; negative returns score |

Valid kernels: `centrality` (default), `projection`, and `gaussian`. Legacy
spellings (`distance`, `co*`, `corridor*`, `pe*`, `projection_raw`,
`projection_soft`) remain accepted; corridor aliases resolve to `projection`.

## Radius, routing, and YOLF-S controls

| Parameter | CLI | Base | A | S | Meaning |
|---|---|---|---|---|---|
| `alpha_c` | `--alpha-c` | `1.0` | `1.0` | `1.0` | Density coefficient: `alpha = alpha_c * log10(10 + N)` |
| `alpha` | `--alpha` | `null` | `null` | `null` | Manual density-alpha override |
| `radius` | `--radius` | `null` | `null` | `null` | Manual foveal/routing radius |
| `ocl` | `--ocl`, `--route-ocl` | `image` | `image` | `tile` | Operation calculation level: `image` or `tile` |
| `routing` | `--routing`, `--no-routing` | ignored | ignored | `true` | YOLF-S tile-level Effective Radius routing |
| `route_conf` | `--route-conf` | — | — | `0.05` | Minimum confidence considered for routing |
| `dynamic` | `--dynamic`, `--no-dynamic` | ignored | ignored | `true` | YOLF-S dynamic refinement pass |
| `dynamic_select` | `--dynamic-select` | — | — | `uncertain` | `uncertain`/`cover` or `score`/`frs` |
| `class_aware` | `--class-aware`, `--class-agnostic` | per-class | per-class | `true` | YOLF-S NMS grouping |
| `sort_by_centrality` | `--sort-by-centrality` | `false` | `false` | — | Legacy GNMS candidate sorting |
| `diagnostics` | `--diagnostics` | ignored | ignored | `false` | Add YOLF-S routing provenance to results/JSON/API metadata |

## Named presets

| Preset | Values | Purpose |
|---|---|---|
| `default` | `{}` | Variant defaults |
| `campaign_v3`, `campaign`, `paper`, `reproduce_v3` | `confidence=0.01`, `threshold=0.65` (mapped to `iou_threshold`), `base_pass_iou=0.25`, `gnms_mode=projection` | v3 benchmark operating point |
| `fast` | `max_targets=2`, `target_select=score` | Smaller/faster interactive run |

```python
detector = YOLF(preset="campaign_v3")
detector = YOLF(preset="fast", max_targets=4)   # explicit values win
```

CLI: `yolf predict image.jpg --preset campaign_v3`.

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
