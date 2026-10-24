# YOLF Architecture Specification

This document details the architectural design, algorithmic components, and mathematical formulations of **YOLF (You Look Only Focused)**.

---

## 1. Core Philosophy & Architectural Paradigms

Object detectors trained at standard inputs (e.g. 640 px) suffer severe performance degradation when applied to multi-megapixel imagery containing small objects ($< 32\text{ px}$). Conventional tiling frameworks (such as uniform sliding windows) execute brute-force inference uniformly across all image tiles, creating massive computational overhead and false positives over empty backgrounds.

YOLF introduces a **training-free, evidence-driven adaptive inference framework** wrapping any frozen, off-the-shelf object detector (such as YOLOv8).

The framework implements three distinct inference paradigms:

### The Three YOLF Paradigms

```mermaid
graph TD
    subgraph Base_YOLF["1. Base YOLF (src/yolf)  -  Balanced Global-First"]
        B1["Full-Image Base Pass (640px)"] --> B2["Coverage Grid (640px Tiles)"]
        B1 --> B3["Uncertainty Clustering (conf < 0.5, size <= 64px)"]
        B3 --> B4["Dynamic 320px Zoom Windows (2x Mag)"]
        B2 & B4 --> B5["Edge-Fragment & Scale Filters"]
        B5 --> B6["Centrality-Weighted NMS (Fusion IoU 0.4)"]
        B6 --> B7["Fragment Containment Filter (0.8)"]
    end

    subgraph YOLF_A["2. YOLF-A (src/yolf_a)  -  Aggressive Refinement-First"]
        A1["Full-Image Base Pass (640px)"] --> A2["Density x Uncertainty Ranking"]
        A2 --> A3["Prioritized Targeted Zoom Crops"]
        A3 --> A4["Residual Coverage Grid Fill"]
        A4 --> A5["Scale-Aware Rejection & Centrality Fusion"]
    end

    subgraph YOLF_S["3. YOLF-S (src/yolf_s)  -  Small-Object Variant (Static-First)"]
        S1["Uniform Static Grid (640px Tiles)"] --> S2["Tile-Level Effective Radius Routing"]
        S2 --> S3["Dynamic Sub-Region Refinement (320px)"]
        S3 --> S4["Scale-Aware Filter & Centrality NMS"]
    end
```

1. **Base YOLF (`yolf`):** The primary, balanced pipeline. Combines full-image global discovery with uniform coverage tiling, targeted uncertainty zoom windows, edge-fragment rejection, centrality-weighted greedy NMS, and post-fusion containment filtering.
2. **YOLF-A (`yolf_a`):** An aggressive, refinement-first variant. Prioritizes high-utility / high-density regions with targeted zoom crops before allocating residual background coverage. Tuned for maximum recall in dense, crowded scenes.
3. **YOLF-S (`yolf_s`):** A specialized **small-object domain variant (NOT a successor)**. Eliminates the initial full-image base pass to prevent downsampling distortion on tiny objects ($< 16\text{ px}$), routing detections via tile-level Effective Radius ($R_{\text{eff}}$).

---

## 2. End-to-End Pipeline (Base YOLF)

### Stage 1: Global Discovery (Base Pass)
The full image is passed to the detector at standard input size ($640\times 640$).
- Large objects are detected with full semantic context.
- Low-confidence detections ($0.01 \le \text{score} < 0.5$) with small bounding dimensions (longer side $\le 64\text{ px}$) are collected as **uncertainty candidate priors**.
- Base detections with longer side $\ge 160\text{ px}$ (`base_trust_px`) are designated as **trusted anchor detections**.

### Stage 2: Coverage Grid (Layer 1)
A uniform grid of $640\text{ px}$ native-resolution tiles covers the entire image:
$$\text{grid} = \left\lceil \frac{W}{640} \right\rceil \times \left\lceil \frac{H}{640} \right\rceil$$
Each tile is cropped at native resolution and batched for parallel inference.

### Stage 3: Uncertainty Zoom Windows (Layer 2)
Using greedy max-coverage clustering, up to six $320\text{ px}$ windows are placed over uncertain candidate clusters requiring at least 2 candidate priors (`target_min_count: 2`). Each $320\text{ px}$ window is letterboxed to the detector's $640\text{ px}$ input, achieving an effective **$2\times$ optical magnification**.

### Stage 4: Rejection & Edge Filters
1. **Zoom Scale Filter:** Detections from zoom windows are discarded if their longer dimension in image space exceeds $160\text{ px}$ (`zoom_max_box`).
2. **Zoom Edge Filter:** Zoom detections touching within 2 px of an inner window edge are dropped to prevent partial box artifacts.
3. **Grid Edge Drop (`grid_edge_drop: true`):** Grid tile detections touching within 2 px of an inner tile border are dropped, while detections on the true outer image boundary are preserved.

### Stage 5: Tile-Local Centrality Weighting
For every surviving detection box $b$ within tile $T$, a geometric centrality score $C(b) \in [0, 1]$ is calculated using a continuous Gaussian kernel (`gnms_mode: co_v4`):
$$C(b) = \exp\left( -\frac{(x_c - X_c)^2}{2\sigma_x^2} - \frac{(y_c - Y_c)^2}{2\sigma_y^2} \right)$$
where $(x_c, y_c)$ is the box center, $(X_c, Y_c)$ is the tile center, and $\sigma = 0.25 \cdot \text{dim}_T$.

### Stage 6: Consensus Fusion & Fragment Containment
1. **Centrality NMS:** Multi-view detections from the base pass, grid tiles, and zoom windows are fused per class using greedy NMS ranked by:
   $$\text{Rank}(b) = \text{Score}(b) \cdot \left( (1 - w) + w \cdot C(b) \right), \quad w = 0.5$$
   Suppressing overlapping boxes with $\text{IoU} > 0.4$ (`global_nms_threshold`). Trusted base boxes ($\ge 160\text{ px}$) receive full trust ($C = 1.1$).
2. **Fragment Containment (`fragment_contain: 0.8`):** Post-fusion, any non-anchor detection is suppressed if $\ge 80\%$ of its area is contained within a trusted base box of the same class.

---

## 3. Configuration & Runtime Precedence

Parameters are merged across three layers with strict precedence:
$$\text{config.yaml defaults} \longrightarrow \text{CLI arguments} \longrightarrow \text{Per-request JSON payload}$$

| Parameter | Default | Scope | Description |
|---|---|---|---|
| `model` | `yolov8x.pt` | All | Model weights file or Ultralytics model tag |
| `confidence` | `0.25` | All | Minimum detection confidence threshold |
| `threshold` | `0.45` | All | Internal detector NMS IoU threshold |
| `grid` | `true` | Base, A | Enable Layer 1 uniform coverage grid |
| `target_tile_size` | `320` | All | Zoom crop dimension in pixels (2x zoom) |
| `max_targets` | `6` | All | Maximum dynamic zoom crop budget |
| `uncertain_max_score` | `0.5` | Base, A | Score ceiling for uncertainty priors |
| `uncertain_max_size` | `64` | Base, A | Size ceiling (px) for uncertainty priors |
| `zoom_filter` | `true` | All | Drop oversized & border-cut boxes from zoom crops |
| `grid_edge_drop` | `true` | Base | Drop boxes cut by inner grid tile borders |
| `fragment_contain` | `0.8` | Base | Containment ratio threshold for suppressing sub-fragments |
| `base_trust_px` | `160` | Base, A | Size threshold for granting full trust to base detections |
| `global_nms_threshold` | `0.4` | All | Consensus fusion IoU threshold |
| `fusion_centrality_weight` | `0.5` | All | Centrality weight $w$ in ranking formulation |
| `routing` | `true` | S | Enable tile-level Effective Radius routing in YOLF-S |
