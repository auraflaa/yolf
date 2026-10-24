# YOLF-S: Static-First Adaptive Small-Object Variant

## 1. Objective & Domain Scope

**YOLF-S** is a specialized architectural variant of YOLF tailored for high-density, small-object detection tasks where objects routinely occupy fewer than 16 pixels (e.g. VisDrone, DOTA, AI-TOD, SeaDronesSee).

In such environments, passing a multi-megapixel image through an initial full-image base pass downsamples small objects below the detector's feature receptive field, inducing catastrophic feature loss. YOLF-S completely eliminates the base pass, operating in a **static-first, radius-routed hierarchy**.

> **Note on Variant Classification:** YOLF-S is an active domain **variant**, not a successor or replacement for Base YOLF. Base YOLF remains the primary balanced framework for general multi-scale visual analysis.

---

## 2. Pipeline Execution Sequence

$$\text{Input Image} \longrightarrow \text{Static Grid} \longrightarrow \text{Static Inference} \longrightarrow \text{Effective Radius Routing} \longrightarrow \text{Dynamic Refinement} \longrightarrow \text{Centrality NMS}$$

### Stage 1: Static Grid Generation
Divides the input image into an $n \times m$ grid of non-overlapping $640\text{ px}$ tiles (`tile_size: 640`, `overlap: 0.0`). Edge tiles are aligned to preserve aspect ratio.

### Stage 2: Batched Static Inference
All static tiles are evaluated in batched forward passes through the frozen detector. Detections are mapped back into global coordinate space.

### Stage 3: Tile-Level Effective Radius Routing
For each tile $T$ containing $N$ detections with confidence $\ge 0.05$ (`route_conf`), an Effective Radius $R_{\text{eff}}$ is computed:
$$R_{\text{eff}} = \alpha \cdot \sqrt{\frac{w_T^2 + h_T^2}{2}}, \quad \alpha = \alpha_c \cdot \log_{10}(10 + N)$$
- Detections located within $R_{\text{eff}}$ of the tile center are trusted directly.
- Detections falling outside the effective radius of all relevant tiles are flagged as **routing triggers** for dynamic refinement.

### Stage 4: Dynamic Sub-Region Refinement
Flagged routing triggers are clustered to generate up to six $320\text{ px}$ dynamic zoom crops (`target_tile_size: 320`, `max_targets: 6`), magnifying dense out-of-radius regions by $2\times$.

### Stage 5: Scale-Aware Zoom Filtering
- Discards boxes originating from zoom crops if their longer dimension exceeds $160\text{ px}$ (`zoom_max_box`).
- Discards boxes touching within 2 px (`edge_px`) of dynamic crop boundaries.

### Stage 6: Centrality NMS Fusion
All static tile detections and surviving dynamic zoom detections are fused using geometry-aware Centrality NMS (`global_nms_threshold: 0.4`, `gnms_mode: co_v4`).
