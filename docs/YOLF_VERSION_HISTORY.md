# YOLF Version History & Parameter Accounting

This document details the architectural iterations, algorithmic evolution, and side-by-side parameter comparisons across all YOLF implementations.

---

## 1. Algorithmic Milestones

| Generation | Key Architectural Innovations | Core Motivation & Impact |
|:---:|---|---|
| **YOLF-v1** | Uncertainty-based greedy window clustering (320 px, $\le 6$ crops) replacing prior score queues; scale-aware zoom boundary filter (`zoom_filter: true`). | Bypassed brute-force targeting; improved small-object recall with 36% fewer passes. |
| **YOLF-v2** | Consensus fusion IoU tightened to 0.4; base trust gating (`base_trust_px: 160`) assigning full trust ($C=1.1$) to large base detections. | Resolved MOT17 false-positive fragmentation where tile boundary fragments out-ranked whole objects. |
| **YOLF-v3** | Grid inner-edge rejection (`grid_edge_drop: true`); post-fusion containment filter (`fragment_contain: 0.8`) suppressing boxes $\ge 80\%$ inside trusted base detections. | Eliminated 71% of false-positive fragments generated along interior grid boundaries. |

---

## 2. Comprehensive Parameter Accounting Matrix

| Category | Parameter Key | Base YOLF (`yolf`) | YOLF-A (`yolf_a`) | YOLF-S (`yolf_s`) | Architectural Role |
|---|---|:---:|:---:|:---:|---|
| **Inference Strategy** | Paradigm | Global-first + Grid + Zoom | Refinement-first + Grid | Static-first + ER Zoom | YOLF-S omits base pass to prevent downsampling distortion |
| **Model** | `model` | `yolov8x.pt` | `yolov8x.pt` | `yolov8x.pt` | Frozen detector backbone |
| **Base Pass** | Initial Pass | Yes (`conf: 0.05`, `iou: 0.25`) | Yes (`conf: 0.05`, `iou: 0.25`) | **None** | Avoids feature collapse on tiny objects |
| | `base_trust_px` | `160` | `160` | N/A | Detections $\ge 160\text{ px}$ receive full trust ($C=1.1$) |
| | `base_centrality_scale` | `0.5` | `0.5` | N/A | Centrality multiplier for base detections $< 160\text{ px}$ |
| **Layer 1 Grid** | `grid` / `tile_size` | `grid: true`, 640 px | `grid: true`, 640 px | `tile_size: 640` | Initial native-resolution tiling |
| | `overlap` | `0.0` | `0.0` | `0.0` (configurable) | Inter-tile spatial stride overlap |
| **Effective Radius** | `routing` | `false` | `false` | `true` | Routes static detections via tile Effective Radius |
| | `ocl` | `image` | `image` | `tile` | Calculation level (tile-level vs global image-level) |
| | `route_conf` | N/A | N/A | `0.05` | Confidence threshold for radius candidates |
| | `alpha_c` | `1.0` | `1.0` | `1.0` | Effective radius density scaling factor |
| **Layer 2 Zoom** | `target_select` | `uncertain` | `uncertain` | `uncertain` | Prior selection policy |
| | `target_tile_size` | `320` | `320` | `320` | Dynamic zoom crop dimension (2x magnification) |
| | `max_targets` | `6` | `6` | `6` | Upper limit on targeted zoom crop count |
| | `target_min_count` | `2` | `2` | N/A | Minimum uncertain priors to anchor a zoom window |
| | `uncertain_max_score` | `0.5` | `0.5` | N/A | Confidence ceiling for candidate priors |
| | `uncertain_max_size` | `64` px | `64` px | N/A | Bounding dimension ceiling for candidate priors |
| **Rejection Filters** | `zoom_filter` | `true` | `true` | `true` | Discards border-cut and oversized zoom boxes |
| | `zoom_max_box` | `160` px | `160` px | `160` px | Size threshold for detections kept from zoom crops |
| | `edge_px` | `2` px | `2` px | `2` px | Margin for rejecting border-touching detections |
| | `grid_edge_drop` | `true` (v3) | `false` | `false` | Discards boxes cut by inner grid tile borders |
| | `fragment_contain` | `0.8` (v3) | `0.0` | `0.0` | Suppresses boxes $\ge 80\%$ inside trusted base boxes |
| **Fusion & NMS** | `fusion` | `centrality_nms` | `centrality_nms` | `centrality_nms` | Multi-view consensus fusion |
| | `global_nms_threshold` | `0.4` | `0.4` | `0.4` | Multi-view IoU suppression threshold |
| | `fusion_centrality_weight` | `0.5` | `0.5` | `0.5` | Rank score centrality weight $w$ |
| | `gnms_mode` | `co_v4` / `pe_v2` | `co_v4` | `co_v4` | Centrality kernel formulation |

---

## 3. Architectural Variant Designation: YOLF-S

**YOLF-S is an opt-in domain variant, NOT a successor to Base YOLF.**

In comprehensive 22-dataset benchmarks, YOLF-S demonstrated exceptional sensitivity on pure small-object domains (aerial drones, satellite surveillance, maritime vessels) by eliminating base-pass downsampling. However, on heterogeneous datasets containing medium-to-large objects, omitting the full-image base pass reduces global contextual awareness. Consequently:
- **Base YOLF (`yolf`)** remains the default balanced general-purpose pipeline.
- **YOLF-A (`yolf_a`)** serves high-density crowd scenarios.
- **YOLF-S (`yolf_s`)** serves pure tiny-object aerial/satellite imaging.
