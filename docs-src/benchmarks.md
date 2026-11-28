---
title: "Benchmarks"
description: "Comprehensive YOLF evaluation: five-domain accuracy and single-pass scaling, Tesla T4 latency and VRAM, cross-architecture 95% CIs, domain-trained aerial and COCO val2017 control, 13-rule controlled reconciliation, and kernel/zoom ablations."
---

# Benchmarks

YOLF is a **training-free adaptive inference framework**: every table below evaluates frozen detector weights (`FP32`, `640 px` nominal detector input) under one locked configuration (`conf = 0.01`, `overlap = 0.20`, `K ≤ 8` zoom crops, `D_max = 500` per crop) with **zero retraining and zero per-dataset tuning**.

Scalar defaults were chosen once on a disjoint 500-image `VisDrone-dev` subset under frozen COCO `YOLOv8x` and held fixed across all five domains, all five architectures, domain-trained `visdrone-yolov8m`, and `COCO val2017`.

!!! info "Operating regimes at a glance"
    These tables report **both** where YOLF leads and where simpler policies stay stronger. Under fixed `640 px` tiled inputs, `YOLF-A` leads all 5 domains (`YOLF` leads 4 and ties `GOIS` on `AI-TOD v2`) and `YOLF` leads all 5 detector architectures (`P = 1.000` vs. every comparator). Where a deployment runtime supports **dynamic high-resolution single-pass shapes** without severe large-object collapse, `SP-1280` edges past `640 px` YOLF on compact `FLIR Thermal` (`26.86` vs. `26.32`), `SP-1536` leads predominantly foreground `MOT17Det` (`35.73` vs. `33.76`), and `SP-2560` leads tiny `AI-TOD v2` (`3.40` vs. `2.55` at `3.1×` YOLF's latency).

<style>
/* Benchmarks-only wide layout with floating hover-to-expand Navigation & TOC.
   Scoped inside benchmarks.md so every other page keeps standard Material sidebars. */
.md-grid { max-width: 84rem; }

@media screen and (min-width: 60em) {
  .md-sidebar--secondary {
    position: fixed;
    top: 3.35rem;
    right: 0.85rem;
    width: auto;
    height: auto !important;
    padding: 0;
    z-index: 30;
    pointer-events: auto;
  }
  .md-sidebar--secondary::before {
    content: "Table of Contents";
    display: inline-flex;
    align-items: center;
    padding: 0.38rem 0.78rem;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    color: var(--md-default-fg-color--light);
    background: var(--md-default-bg-color);
    border: 1px solid var(--md-default-fg-color--lightest);
    border-radius: 999px;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.12);
    cursor: pointer;
    transition: border-color 150ms ease, color 150ms ease;
  }
  .md-sidebar--secondary:hover::before,
  .md-sidebar--secondary:focus-within::before {
    color: var(--md-default-fg-color);
    border-color: var(--md-default-fg-color--lighter);
  }
  .md-sidebar--secondary .md-sidebar__scrollwrap {
    position: absolute;
    top: calc(100% + 0.35rem);
    right: 0;
    width: 15.5rem;
    max-height: calc(100vh - 6.5rem);
    margin: 0;
    padding: 0.65rem 0.75rem;
    overflow-y: auto;
    background: var(--md-default-bg-color);
    border: 1px solid var(--md-default-fg-color--lightest);
    border-radius: 0.5rem;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.22);
    opacity: 0;
    visibility: hidden;
    transform: translateY(-4px);
    pointer-events: none;
    transition: opacity 160ms ease, transform 160ms ease, visibility 160ms ease;
  }
  .md-sidebar--secondary::after {
    content: "";
    position: absolute;
    top: 100%;
    right: 0;
    width: 15.5rem;
    height: 0.55rem;
    display: none;
  }
  .md-sidebar--secondary:hover::after,
  .md-sidebar--secondary:focus-within::after { display: block; }
  .md-sidebar--secondary:hover .md-sidebar__scrollwrap,
  .md-sidebar--secondary:focus-within .md-sidebar__scrollwrap {
    opacity: 1;
    visibility: visible;
    transform: translateY(0);
    pointer-events: auto;
  }
  .md-sidebar--secondary .md-nav__title { display: none; }
}

@media screen and (min-width: 76.25em) {
  .md-main__inner { display: block; }
  .md-content {
    margin: 0 auto;
    max-width: 78rem;
    padding-top: 1.5rem;
  }
  .md-sidebar--primary {
    position: fixed;
    top: 3.35rem;
    left: 0.85rem;
    width: auto;
    height: auto !important;
    padding: 0;
    z-index: 30;
    pointer-events: auto;
  }
  .md-sidebar--primary::before {
    content: "Navigation";
    display: inline-flex;
    align-items: center;
    padding: 0.38rem 0.78rem;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    color: var(--md-default-fg-color--light);
    background: var(--md-default-bg-color);
    border: 1px solid var(--md-default-fg-color--lightest);
    border-radius: 999px;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.12);
    cursor: pointer;
    transition: border-color 150ms ease, color 150ms ease;
  }
  .md-sidebar--primary:hover::before,
  .md-sidebar--primary:focus-within::before {
    color: var(--md-default-fg-color);
    border-color: var(--md-default-fg-color--lighter);
  }
  .md-sidebar--primary .md-sidebar__scrollwrap {
    position: absolute;
    top: calc(100% + 0.35rem);
    left: 0;
    width: 15.5rem;
    max-height: calc(100vh - 6.5rem);
    margin: 0;
    padding: 0.65rem 0.75rem;
    overflow-y: auto;
    background: var(--md-default-bg-color);
    border: 1px solid var(--md-default-fg-color--lightest);
    border-radius: 0.5rem;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.22);
    opacity: 0;
    visibility: hidden;
    transform: translateY(-4px);
    pointer-events: none;
    transition: opacity 160ms ease, transform 160ms ease, visibility 160ms ease;
  }
  .md-sidebar--primary::after {
    content: "";
    position: absolute;
    top: 100%;
    left: 0;
    width: 15.5rem;
    height: 0.55rem;
    display: none;
  }
  .md-sidebar--primary:hover::after,
  .md-sidebar--primary:focus-within::after { display: block; }
  .md-sidebar--primary:hover .md-sidebar__scrollwrap,
  .md-sidebar--primary:focus-within .md-sidebar__scrollwrap {
    opacity: 1;
    visibility: visible;
    transform: translateY(0);
    pointer-events: auto;
  }
}

/* Benchmarks-only wide layout with floating hover-to-expand Navigation & TOC.
   Scoped inside benchmarks.md so every other page keeps standard Material sidebars. */
.md-grid { max-width: 84rem; }

@media screen and (min-width: 60em) {
  .md-sidebar--secondary {
    position: fixed;
    top: 3.35rem;
    right: 0.85rem;
    width: auto;
    height: auto !important;
    padding: 0;
    z-index: 30;
    pointer-events: auto;
  }
  .md-sidebar--secondary::before {
    content: "Table of Contents";
    display: inline-flex;
    align-items: center;
    padding: 0.38rem 0.78rem;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    color: var(--md-default-fg-color--light);
    background: var(--md-default-bg-color);
    border: 1px solid var(--md-default-fg-color--lightest);
    border-radius: 999px;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.12);
    cursor: pointer;
    transition: border-color 150ms ease, color 150ms ease;
  }
  .md-sidebar--secondary:hover::before,
  .md-sidebar--secondary:focus-within::before {
    color: var(--md-default-fg-color);
    border-color: var(--md-default-fg-color--lighter);
  }
  .md-sidebar--secondary .md-sidebar__scrollwrap {
    position: absolute;
    top: calc(100% + 0.35rem);
    right: 0;
    width: 15.5rem;
    max-height: calc(100vh - 6.5rem);
    margin: 0;
    padding: 0.65rem 0.75rem;
    overflow-y: auto;
    background: var(--md-default-bg-color);
    border: 1px solid var(--md-default-fg-color--lightest);
    border-radius: 0.5rem;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.22);
    opacity: 0;
    visibility: hidden;
    transform: translateY(-4px);
    pointer-events: none;
    transition: opacity 160ms ease, transform 160ms ease, visibility 160ms ease;
  }
  .md-sidebar--secondary::after {
    content: "";
    position: absolute;
    top: 100%;
    right: 0;
    width: 15.5rem;
    height: 0.55rem;
    display: none;
  }
  .md-sidebar--secondary:hover::after,
  .md-sidebar--secondary:focus-within::after { display: block; }
  .md-sidebar--secondary:hover .md-sidebar__scrollwrap,
  .md-sidebar--secondary:focus-within .md-sidebar__scrollwrap {
    opacity: 1;
    visibility: visible;
    transform: translateY(0);
    pointer-events: auto;
  }
  .md-sidebar--secondary .md-nav__title { display: none; }
}

@media screen and (min-width: 76.25em) {
  .md-main__inner { display: block; }
  .md-content {
    margin: 0 auto;
    max-width: 78rem;
    padding-top: 1.5rem;
  }
  .md-sidebar--primary {
    position: fixed;
    top: 3.35rem;
    left: 0.85rem;
    width: auto;
    height: auto !important;
    padding: 0;
    z-index: 30;
    pointer-events: auto;
  }
  .md-sidebar--primary::before {
    content: "Navigation";
    display: inline-flex;
    align-items: center;
    padding: 0.38rem 0.78rem;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    color: var(--md-default-fg-color--light);
    background: var(--md-default-bg-color);
    border: 1px solid var(--md-default-fg-color--lightest);
    border-radius: 999px;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.12);
    cursor: pointer;
    transition: border-color 150ms ease, color 150ms ease;
  }
  .md-sidebar--primary:hover::before,
  .md-sidebar--primary:focus-within::before {
    color: var(--md-default-fg-color);
    border-color: var(--md-default-fg-color--lighter);
  }
  .md-sidebar--primary .md-sidebar__scrollwrap {
    position: absolute;
    top: calc(100% + 0.35rem);
    left: 0;
    width: 15.5rem;
    max-height: calc(100vh - 6.5rem);
    margin: 0;
    padding: 0.65rem 0.75rem;
    overflow-y: auto;
    background: var(--md-default-bg-color);
    border: 1px solid var(--md-default-fg-color--lightest);
    border-radius: 0.5rem;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.22);
    opacity: 0;
    visibility: hidden;
    transform: translateY(-4px);
    pointer-events: none;
    transition: opacity 160ms ease, transform 160ms ease, visibility 160ms ease;
  }
  .md-sidebar--primary::after {
    content: "";
    position: absolute;
    top: 100%;
    left: 0;
    width: 15.5rem;
    height: 0.55rem;
    display: none;
  }
  .md-sidebar--primary:hover::after,
  .md-sidebar--primary:focus-within::after { display: block; }
  .md-sidebar--primary:hover .md-sidebar__scrollwrap,
  .md-sidebar--primary:focus-within .md-sidebar__scrollwrap {
    opacity: 1;
    visibility: visible;
    transform: translateY(0);
    pointer-events: auto;
  }
}

/* ============ Paper-Grade Benchmark Tables (Material light/dark synced) ============ */
.yolf-tbl-wrap {
  --bt-fg: #141518;
  --bt-muted: #525760;
  --bt-rule: #d4d2cb;
  --bt-rule-soft: #e6e5e0;
  --bt-yolf-bg: rgba(66, 94, 194, 0.11);
  --bt-yolf-win: rgba(66, 94, 194, 0.22);
  --bt-yolf-edge: #3b5bcc;
  --bt-other-win: #e5e7ec;
  --bt-sp-win: rgba(15, 118, 110, 0.13);
  --bt-group-bg: rgba(0, 0, 0, 0.025);
  font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
  color: var(--bt-fg);
  margin: 1rem 0 2.25rem;
}
[data-md-color-scheme="slate"] .yolf-tbl-wrap {
  --bt-fg: #f4f3ef;
  --bt-muted: #a6a8b1;
  --bt-rule: #343640;
  --bt-rule-soft: #252730;
  --bt-yolf-bg: rgba(127, 152, 224, 0.13);
  --bt-yolf-win: rgba(127, 152, 224, 0.26);
  --bt-yolf-edge: #7f98e0;
  --bt-other-win: #2f323c;
  --bt-sp-win: rgba(45, 212, 191, 0.14);
  --bt-group-bg: rgba(255, 255, 255, 0.03);
}
.yolf-tbl-scroll { overflow-x: auto; -webkit-overflow-scrolling: touch; }
.yolf-tbl {
  width: 100%;
  border-collapse: separate !important;
  border-spacing: 0 !important;
  font-size: 0.70rem;
  line-height: 1.28;
  border: none !important;
  margin: 0 !important;
  table-layout: auto;
}
.yolf-tbl th, .yolf-tbl td {
  padding: 0.34rem 0.30rem !important;
  border-top: 1px solid var(--bt-rule-soft) !important;
  border-left: none !important;
  border-right: none !important;
  border-bottom: none !important;
  background: transparent;
  color: var(--bt-fg);
  font-variant-numeric: tabular-nums;
  letter-spacing: -0.01em;
  white-space: nowrap;
}
.yolf-tbl thead th {
  border-top: none !important;
  border-bottom: 1.5px solid var(--bt-rule) !important;
  font-weight: 600;
  color: var(--bt-fg);
  text-align: right;
  vertical-align: bottom;
  white-space: normal;
}
.yolf-tbl thead th.is-left,
.yolf-tbl tbody td.is-left,
.yolf-tbl tbody th.is-left {
  text-align: left !important;
  white-space: normal;
}
.yolf-tbl thead th.is-center,
.yolf-tbl tbody td.is-center {
  text-align: center !important;
}
.yolf-tbl tbody td { text-align: right; }
.yolf-tbl tbody th.row-name {
  text-align: left !important;
  font-weight: 500;
  white-space: normal;
}
.yolf-tbl tbody tr.is-section td {
  background: var(--bt-group-bg) !important;
  color: var(--bt-muted) !important;
  font-weight: 600;
  font-size: 0.74rem;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  text-align: left !important;
  border-top: 1.5px solid var(--bt-rule) !important;
  padding: 0.42rem 0.62rem !important;
}
.yolf-tbl tbody tr.is-yolf th,
.yolf-tbl tbody tr.is-yolf td {
  background: var(--bt-yolf-bg) !important;
}
.yolf-tbl tbody tr.is-yolf th.row-name {
  border-left: 3px solid var(--bt-yolf-edge) !important;
  font-weight: 700;
}
.yolf-tbl td.win-yolf {
  background: var(--bt-yolf-win) !important;
  font-weight: 700;
}
.yolf-tbl td.win-other {
  background: var(--bt-other-win) !important;
  font-weight: 700;
}
.yolf-tbl td.win-sp {
  background: var(--bt-sp-win) !important;
  font-weight: 600;
}
.yolf-tbl .subnote {
  display: block;
  font-size: 0.72rem;
  font-weight: 400;
  color: var(--bt-muted);
}
.yolf-tbl .muted { color: var(--bt-muted); }
.yolf-tbl .b { font-weight: 700; }
.yolf-tbl .u { text-decoration: underline; text-underline-offset: 2px; }
.yolf-tbl-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem 1.25rem;
  font-size: 0.75rem;
  color: var(--bt-muted);
  margin: 0.55rem 0 0;
}
.yolf-tbl-legend span { display: inline-flex; align-items: center; gap: 0.4rem; }
.yolf-swatch {
  display: inline-block;
  width: 0.85rem;
  height: 0.85rem;
  border-radius: 2px;
  border: 1px solid var(--bt-rule);
}
.yolf-swatch.yolf { background: var(--bt-yolf-win); border-color: var(--bt-yolf-edge); }
.yolf-swatch.other { background: var(--bt-other-win); }
.yolf-swatch.sp { background: var(--bt-sp-win); }
.yolf-tbl-foot {
  color: var(--bt-muted);
  font-size: 0.76rem;
  line-height: 1.5;
  margin: 0.55rem 0 0;
}
.yolf-tbl sub { font-size: 0.72em; line-height: 0; vertical-align: -0.22em; }
</style>

---

## Headline Bar Summary: Domains, Backbones & Seam Reliability

Evaluated under fixed `640 px` inputs with zero retraining or per-dataset tuning (`AP@500` %, plus Seam Fragmentation Suppression Rate on frozen SAHI pools):

![YOLF bar benchmarks across VisDrone-val, MOT17Det, KITTI, RF-DETR-Large, YOLO26x, VisDrone-testdev, and Seam FSR light](assets/yolf-benchmarks.png#only-light)
![YOLF bar benchmarks across VisDrone-val, MOT17Det, KITTI, RF-DETR-Large, YOLO26x, VisDrone-testdev, and Seam FSR dark](assets/yolf-benchmarks-dark.png#only-dark)

---

## At-a-Glance Summary: Cross-Architecture, Domain-Trained & COCO Control

Complementing the multi-domain fixed-640 bar summary in the README (with **zero overlapping rows**), the comparison table below highlights YOLF across four additional detector architectures, 10-class domain-trained aerial weights (`visdrone-yolov8m`), and the 5,000-image `COCO val2017` standard-scale control — including honest close-trade-off rows (grey tint) where a specialized baseline edges ahead on a sub-metric.

![YOLF cross-architecture, domain-trained, and COCO comparison table light](assets/yolf-comparison.png#only-light)
![YOLF cross-architecture, domain-trained, and COCO comparison table dark](assets/yolf-comparison-dark.png#only-dark)

---

## 1. Five-Domain Accuracy & Dynamic Single-Pass Scaling

Frozen COCO `YOLOv8x` (`FP32`, `640 px` tiled inputs vs. single-pass scaling from `640` to `2560 px`) evaluated across five imaging domains: oblique aerial (`VisDrone-val`, 548 images), thermal driving (`FLIR Thermal`, 1,144 images), tiny-object satellite (`AI-TOD v2`, 2,804 images), autonomous driving (`KITTI`, 7,481 frames), and foreground-heavy CCTV (`MOT17Det`, 5,316 frames).

Each cell reports **`AP@500 / AP<sub>S</sub> / AP<sub>L</sub>` (%)**. Best **tiled / dense-fusion** score per metric is **bold**; best **dynamic single-pass scaling** score is <u>underlined</u> where it exceeds all tiled methods.

<div class="yolf-tbl-wrap" id="tbl-domains-acc"></div>

**Key takeaways:**

- **Mixed-scale high-resolution scenes (`VisDrone-val`, `KITTI`):** Scaling a single pass from `640` to `2560 px` collapses large-object `AP<sub>L</sub>` by **−6.54 points** on `VisDrone-val` (`64.78 → 58.24`) and peaks at `25.32 AP` (`SP-2048`). `YOLF` reaches **`26.00 AP`** (`16.85 AP<sub>S</sub>`, `63.26 AP<sub>L</sub>`), beating `SP-640` (`+9.92`), `SAHI-NMS` (`+4.36`), `SCAHI` (`+3.05`), and `SP-2048` (`+0.68`). `YOLF` also leads every tiled and single-pass method on `KITTI` (`30.38` vs. `30.31 SP-1280`).
- **Foreground-heavy CCTV (`MOT17Det`):** Every conventional slicer drops below plain `SP-640` (`32.05 AP`) because tile borders slice foreground pedestrians (`SAHI-NMS` `22.10`, `Ultralytics-Tile` `24.60`, `SCAHI` `31.82`). `YOLF` is the **only tiled framework to beat `SP-640`** (`33.76 AP`, `+1.71 AP`, `P = 0.989`; `+11.66 AP` over `SAHI-NMS`). When dynamic input shapes are available, `SP-1536` (`35.73 AP`) remains stronger and faster on this predominantly foreground video regime.
- **Compact thermal & tiny-object satellite (`FLIR Thermal`, `AI-TOD v2`):** Under fixed `640 px` inputs, `YOLF-A` leads both (`26.32` and `2.56`), and `YOLF` matches `GOIS` on `AI-TOD v2` (`2.55`) at less than half the latency and VRAM. When dynamic shapes are supported, `SP-1280` leads `FLIR` (`26.86`, before `SP-2560` drops `AP<sub>L</sub>` from `56.60` to `30.27`) and `SP-2560` reaches `3.40` on `AI-TOD v2` at `3.1×` YOLF's latency.

---

## 2. Isolated Tesla T4 Latency & Peak GPU VRAM

Measured on an isolated NVIDIA Tesla T4 (`FP32`): **mean latency (`ms/img`) / peak GPU VRAM (`MB`)**.

<div class="yolf-tbl-wrap" id="tbl-domains-eff"></div>

**Variant trade-offs:**

- **`YOLF-A`** matches `YOLF` within **`0.01 AP`** on every domain while skipping redundant residual grid cells covered by targeted zooms — trimming isolated T4 latency by **10.4%** on `VisDrone-val` (`541.6` vs. `604.6 ms`) and **25.5%** on `AI-TOD v2` (`503.0` vs. `674.8 ms`; `1442` vs. `1696 MB`).
- **`YOLF-S`** skips global discovery, cutting peak VRAM by **23–42%** across `VisDrone`, `FLIR`, `AI-TOD`, and `KITTI` (`757–1415 MB`) and beating `SAHI-NMS` on all four — while its drop on `MOT17Det` (`18.82 AP`) shows why global discovery and Base Trust matter when foreground objects dominate.
- **Compute knob (`K`):** `YOLF` runs `0 ≤ k ≤ K` adaptive zoom crops (capped at `1 + R·C + K` passes). On `VisDrone-val`, Stage 2 alone (`K = 0`) uses **fewer passes than `SAHI-NMS`** (`6.12` vs. `6.19`) while already beating it (`23.46` vs. `21.64 AP`); `K = 4` (`9.52` passes/img) captures **95.3%** of full `K = 8` zoom gains (`26.10` vs. `26.23 AP`). On `MOT17Det`, `YOLF` averages just `1.30` zoom crops and runs **faster than both `SAHI-NMS` and `SCAHI`** (`773.3` vs. `829.5` and `969.3 ms`).

---

## 3. Cross-Architecture Generalization (5 Backbones, 95% CIs)

`VisDrone-val` (548 images), reporting **`AP@500 / AP<sub>S</sub> / AP<sub>L</sub>` (%)** and 1,000-draw paired bootstrap 95% confidence intervals. YOLF interacts exclusively with decoded boxes across all five paradigms; `SCAHI` uses native pre-NMS dense heads (`†`) on YOLO models and falls back to its post-NMS black-box mode (`‡`) on transformers and Faster R-CNN.

<div class="yolf-tbl-wrap" id="tbl-arch"></div>

YOLF ranks first on **all five architectures** with **`P(YOLF > baseline) = 1.000`** against every comparator (`+2.73` to `+5.13 AP` over `SAHI-NMS`; `+3.05` to `+3.06 AP` over native dense-head `SCAHI` on YOLO; `+3.98` to `+5.18 AP` over `SCAHI` on one-to-one transformers). On `YOLOv8x` and `YOLO26x`, dense-head `SCAHI` slightly leads large-object `AP<sub>L</sub>` (`64.88` vs. `63.26` and `66.44` vs. `65.60`) while trailing overall AP by over 3 points.

---

## 4. Domain-Trained Aerial Transfer & COCO val2017 Control

### 4a. Domain-Trained 10-Class Aerial (`visdrone-yolov8m`)

Public domain-trained checkpoint (`dronefreak/visdrone-yolov8m`) evaluated on both `VisDrone-val` (548 images) and `VisDrone-testdev` (1,610 images), reporting COCO-style `AP@500` (no ignore-region filtering), official VisDrone `AP / AP<sub>50</sub>` (with ignore-region exclusion), mean latency (`ms/img`), and peak allocated GPU VRAM (`MB`).

<div class="yolf-tbl-wrap" id="tbl-visdrone-sota"></div>

On this lighter domain-trained backbone, batched crop execution makes `YOLF` **1.81×–1.95× faster** than sequential `SAHI-NMS` (`340.1` vs. `617.3 ms` on val; `370.0` vs. `721.1 ms` on test-dev) while achieving top overall AP (`36.42` / `31.92` official AP) and preserving **+8.52 to +12.02 higher `AP<sub>L</sub>`**. On `VisDrone-val`, `SAHI-NMS` edges `AP<sub>S</sub>` by `0.04` (`27.45` vs. `27.41`) and `SCAHI` edges `AP<sub>L</sub>` (`62.11` vs. `60.82`); on `VisDrone-testdev`, `YOLF` leads every accuracy sub-metric (`AP`, `AP<sub>S</sub>`, `AP<sub>L</sub>`, Official `AP`, Official `AP<sub>50</sub>`).

### 4b. Standard-Resolution Control (`COCO val2017`, 5,000 Images)

Frozen COCO `YOLOv8x` across all 5,000 validation images to test whether tiling regresses standard-scale imagery where objects already fill much of the frame.

<div class="yolf-tbl-wrap" id="tbl-coco"></div>

Uniform slicing (`SAHI-NMS`) drops **−0.77 AP** below `SP-640`, and high-resolution `SP-1280` collapses **−5.79 AP** (`−13.94 AP<sub>L</sub>`) despite leading `AP<sub>S</sub>` (`29.77`). `YOLF` avoids both regressions, gaining **`+0.31 AP`** (`+3.47 AP<sub>S</sub>`) over `SP-640` and beating `SP-1280` by **`+6.10 AP`** (`+12.26 AP<sub>L</sub>`) at matched latency (`192.5` vs. `191.7 ms`), trading extra latency and a `−1.68` `AP<sub>L</sub>` gap relative to plain `SP-640` (`64.74` vs. `66.42`).

---

## 5. Controlled Geometry-Aware Reconciliation (Identical Frozen SAHI Pools)

To isolate geometric reconciliation from crop scheduling, all 13 post-decode merging rules below consume the **exact same frozen external SAHI raw candidate pool** (`YOLOv8x`, raw slice proposals exported up to `D_max = 500` per tile). Reports `AP@500 / AP<sub>S</sub> / AP<sub>L</sub>`, **Fragment Survival Rate (`FSR`, ↓)**, **TIDE Duplicate Error (`Dupe`, ↓)**, and **TIDE Miss Error (`Miss`, ↓)** in %.

<div class="yolf-tbl-wrap" id="tbl-fusion"></div>

**What this controlled test separates:**

- Replacing `SAHI-NMS` with Full YOLF Reconciliation on **unchanged SAHI crops** adds **`+1.94 AP`** on `VisDrone-val` (`P = 1.000`) and **`+11.41 AP`** on `MOT17Det` (`P = 1.000`), cutting `FSR` **2.6×** on `VisDrone-val` (`24.2% → 9.3%`) and driving `TIDE Dupe` to **`0.02%` / `0.01%`**.
- Pairing `FSR` with `TIDE` exposes each baseline's trade-off: `SAHI-GreedyNMM` gets the lowest `FSR` (`3.2%` / `25.8%`) only by over-merging neighboring objects (`Miss` jumps to `27.91%` / `30.95%`, dropping VisDrone AP to `17.97`), while `Soft-NMS` gets lowest `Miss` by leaving severed duplicates active (`1.08%` / `1.46%` `Dupe`).
- `Ultralytics-Cut` reaches `23.33` / `33.44 AP` here **only because external SAHI supplies a full-frame pass** (standalone `Ultralytics-Tile` in Table 1 drops to `24.60` on `MOT17Det`), and edges `Full YOLF Reconciliation` on `MOT17Det` (`33.44` vs. `32.71`) through its looser `IoU = 0.50` global NMS cutoff (`21.88%` vs. `23.94%` `Miss`), whereas Full YOLF halves surviving near-seam tile fragments within `32 px` (`5.8%` / `7.1%` vs. `11.8%` / `13.6%`).

---

## 6. Component Ablations: GNMS Kernels & Targeted Zoom Budget

Evaluated under an unfiltered ablation baseline (edge-clipped grid, Stage 4 off, Base Trust off) across all six splits (`YOLOv8x`, `AP@500` in %).

### 6a. Six Geometric Reliability Kernels vs. Unweighted NMS (`ω = 0`)

![YOLF geometric reliability GNMS kernels light](assets/yolf-kernels.png#only-light)
![YOLF geometric reliability GNMS kernels dark](assets/yolf-kernels-dark.png#only-dark)

<div class="yolf-tbl-wrap" id="tbl-kernels"></div>

Every directional kernel (`Centrality`, `Super-Gaussian`, `Projection`, `Corridor`) beats unweighted NMS (`P ≥ 0.997` across `VisDrone-dev`, `VisDrone-val`, `FLIR`, `KITTI`, `MOT17Det`). `Super-Gaussian` was locked on the disjoint `VisDrone-dev` tuning split (`9.50`, rank 1) to prevent benchmark leakage and also ranks first on `VisDrone-val` (`24.36`) and `AI-TOD v2` (`2.45`). When Stage 4 and Base Trust are disabled, extent-aware `Corridor` (`19.36` mean, `26.88` on `MOT17Det`) and `Projection` (`19.04` mean) lead foreground-heavy scenes; once Stage 4 and Base Trust are active (Table 5), center-only `Super-Gaussian` reverses that order and beats `Projection` on both `VisDrone-val` (`23.26` vs. `23.08`) and `MOT17Det` (`32.71` vs. `32.02`).

### 6b. Targeted Zoom Budget (`K = 8` vs. `K = 0`) & Pipeline Coupling

<div class="yolf-tbl-wrap" id="tbl-zoom"></div>

Enabling `K = 8` zoom crops delivers large small-target gains on `VisDrone-val` (`+1.86 AP / +2.67 AP<sub>S</sub>`), `FLIR Thermal` (`+2.29 AP<sub>S</sub>`), and `AI-TOD v2` (`+0.32 AP`). Without Stage 4 or Base Trust, zoom crops **hurt** foreground-heavy `KITTI` (`−1.88`) and `MOT17Det` (`−0.97`) because truncated foreground slices survive merging; enabling full YOLF reconciliation reverses both drops (`+2.42 AP` to `30.38` on `KITTI`, `+10.00 AP` to `33.76` on `MOT17Det`).

---

## 7. Practical Guidance & Honest Limitations

- **Use `YOLF` (base) or `YOLF-A`** when deploying frozen detectors at a fixed nominal input shape (`640 px`) on high-resolution mixed-scale scenes (`VisDrone`, `KITTI`, surveillance, maritime, or mixed `COCO`-like streams). Prefer **`YOLF-A`** when you want **10–25% lower latency** at identical AP.
- **Use `YOLF-S`** on dedicated small-object aerial/satellite/thermal workloads where peak GPU memory is tight (`23–42%` lower VRAM) and foreground-scale objects rarely span tile seams.
- **Use single-pass scaling (`SP-1280` / `SP-1536`)** instead of tiling when your runtime supports dynamic input resolutions AND your scenes are compact (`FLIR`-like) or predominantly foreground-scale (`MOT17`-like) without severe large-object collapse.
- **Tune zoom budget `K` (`--max-targets`)** to trade recall for speed: `K = 4` keeps **95.3%** of `K = 8` zoom gains on `VisDrone-val`, and `K = 0` (`--no-zoom`) matches or undercuts `SAHI-NMS` patch count while still beating it.

<script>
(function () {
  const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  // Safe inline markup helper: renders AP_S / AP_L / AP_50 subscripts, bold (**...**), underline (__...__), and muted (~...~)
  function fmt(s) {
    return esc(s)
      .replace(/AP_([A-Za-z0-9]+)/g, "AP<sub>$1</sub>")
      .replace(/D_max/g, "D<sub>max</sub>")
      .replace(/\*\*([^*]+)\*\*/g, '<span class="b">$1</span>')
      .replace(/__([^_]+)__/g, '<span class="u">$1</span>')
      .replace(/~([^~]+)~/g, '<span class="muted">$1</span>');
  }

  function buildTable(cfg, root) {
    if (!root) return;
    const thead = "<thead><tr>" + cfg.headers.map((h, i) => {
      const cls = i === 0 ? "is-left" : (h.align ? "is-" + h.align : "");
      const sub = h.sub ? `<span class="subnote">${fmt(h.sub)}</span>` : "";
      return `<th class="${cls}">${fmt(h.label)}${sub}</th>`;
    }).join("") + "</tr></thead>";

    let tbody = "<tbody>";
    const colCount = cfg.headers.length;
    cfg.rows.forEach(r => {
      if (r.section) {
        tbody += `<tr class="is-section"><td colspan="${colCount}">${fmt(r.section)}</td></tr>`;
        return;
      }
      const trCls = r.yolf ? "is-yolf" : "";
      const cells = r.cells.map((c, idx) => {
        const val = typeof c === "object" && c !== null ? c.v : c;
        const win = typeof c === "object" && c !== null ? c.win : "";
        const align = cfg.headers[idx + 1]?.align ? "is-" + cfg.headers[idx + 1].align : "";
        const cls = [align, win ? "win-" + win : ""].filter(Boolean).join(" ");
        return `<td class="${cls}">${fmt(val)}</td>`;
      }).join("");
      tbody += `<tr class="${trCls}"><th class="row-name" scope="row">${fmt(r.name)}</th>${cells}</tr>`;
    });
    tbody += "</tbody>";

    let legendHtml = "";
    if (cfg.legend && cfg.legend.length) {
      legendHtml = `<div class="yolf-tbl-legend">` +
        cfg.legend.map(([sw, txt]) => `<span><i class="yolf-swatch ${sw}"></i>${fmt(txt)}</span>`).join("") +
        `</div>`;
    }
    const footHtml = cfg.footnote ? `<p class="yolf-tbl-foot">${fmt(cfg.footnote)}</p>` : "";
    root.innerHTML = `<div class="yolf-tbl-scroll"><table class="yolf-tbl">${thead}${tbody}</table></div>${legendHtml}${footHtml}`;
  }

  /* ---- Table 1: Five-Domain Accuracy & Single-Pass Scaling (Paper Table 3a) ---- */
  const TBL_DOMAINS_ACC = {
    headers: [
      { label: "Method" },
      { label: "VisDrone-val (548)", sub: "AP / AP_S / AP_L" },
      { label: "FLIR Thermal (1,144)", sub: "AP / AP_S / AP_L" },
      { label: "AI-TOD v2 (2,804)", sub: "AP / AP_S" },
      { label: "KITTI (7,481)", sub: "AP / AP_S / AP_L" },
      { label: "MOT17Det (5,316)", sub: "AP / AP_S / AP_L" }
    ],
    rows: [
      { section: "Single-Pass Scaling (Dynamic Input Shapes)" },
      { name: "SP-640", cells: [
        "16.08 / 6.10 / 64.78",
        { v: "25.10 / 12.36 / __56.60__", win: "sp" },
        "1.53 / 1.75",
        "27.76 / 15.43 / 38.15",
        "32.05 / 4.29 / 47.50"
      ]},
      { name: "SP-1280", cells: [
        "23.94 / 13.65 / 63.04",
        { v: "__26.86__ / __15.87__ / 55.02", win: "sp" },
        "2.73 / 2.84",
        "30.31 / 16.82 / 38.97",
        "35.21 / __8.31__ / 50.06"
      ]},
      { name: "SP-1536", cells: [
        "25.06 / 15.01 / 60.86",
        "25.66 / 15.37 / 50.46",
        "2.88 / 2.88",
        "29.81 / 16.35 / 38.54",
        { v: "__35.73__ / 7.53 / __50.39__", win: "sp" }
      ]},
      { name: "SP-2048", cells: [
        "25.32 / 16.54 / 59.35",
        "21.92 / 13.81 / 48.10",
        "3.28 / __3.07__",
        "29.40 / 15.89 / 37.81",
        "35.16 / 6.75 / 49.67"
      ]},
      { name: "SP-2560", cells: [
        "24.76 / 16.35 / 58.24",
        "17.71 / 12.30 / 30.27",
        { v: "__3.40__ / 2.89", win: "sp" },
        "28.53 / 15.58 / 36.26",
        "33.87 / 5.86 / 47.54"
      ]},
      { section: "External Slicers & Dense Fusion (Fixed 640 px Inputs)" },
      { name: "GOIS", cells: [
        "18.43 / 12.15 / 38.85",
        "22.83 / 14.13 / 41.16",
        { v: "2.55 / **2.78**", win: "other" },
        "16.89 / 12.88 / 19.99",
        "9.22 / 2.47 / 11.72"
      ]},
      { name: "UC", cells: [
        "21.03 / 11.89 / 56.15",
        "19.83 / 12.29 / 42.09",
        "2.26 / 2.63",
        "17.62 / 5.33 / 28.04",
        "15.76 / 2.35 / 21.77"
      ]},
      { name: "SAHI-NMS", cells: [
        "21.64 / 11.78 / 57.65",
        { v: "24.66 / 12.29 / **54.00**", win: "other" },
        "1.86 / 2.04",
        "27.93 / 14.20 / 35.91",
        "22.10 / 4.74 / 29.52"
      ]},
      { name: "Ultralytics-Tile", cells: [
        "23.78 / 13.49 / 61.34",
        "24.74 / 12.40 / 53.92",
        "2.00 / 2.21",
        "29.20 / 15.89 / 37.17",
        "24.60 / 6.90 / 30.46"
      ]},
      { name: "SCAHI (dense)", cells: [
        { v: "22.95 / 13.39 / **64.88**", win: "other" },
        "25.25 / 12.13 / 52.29",
        "1.98 / 2.19",
        "29.17 / 17.79 / 37.76",
        { v: "31.82 / **7.54** / 44.39", win: "other" }
      ]},
      { section: "YOLF Family (Fixed 640 px Inputs)" },
      { name: "YOLF-S", yolf: true, cells: [
        "23.81 / 14.19 / 59.96",
        "25.35 / 13.67 / 52.04",
        "2.38 / 2.62",
        "29.19 / 16.90 / 37.17",
        "18.82 / 5.26 / 22.55"
      ]},
      { name: "YOLF-A", yolf: true, cells: [
        { v: "**26.00** / **16.85** / 63.26", win: "yolf" },
        { v: "**26.32** / **15.09** / 53.74", win: "yolf" },
        { v: "**2.56** / 2.75", win: "yolf" },
        { v: "**30.38** / **18.23** / **39.12**", win: "yolf" },
        { v: "**33.76** / 7.22 / **47.86**", win: "yolf" }
      ]},
      { name: "YOLF", yolf: true, cells: [
        { v: "**26.00** / **16.85** / 63.26", win: "yolf" },
        { v: "**26.32** / 15.08 / 53.74", win: "yolf" },
        "2.55 / 2.74",
        { v: "**30.38** / **18.23** / **39.12**", win: "yolf" },
        { v: "**33.76** / 7.22 / **47.86**", win: "yolf" }
      ]}
    ],
    legend: [
      ["yolf", "Best fixed-640 tiled AP (YOLF / YOLF-A)"],
      ["other", "External tiled baseline leads a sub-metric (AP_S or AP_L)"],
      ["sp", "Dynamic single-pass scaling exceeds all 640 px tiled methods"]
    ],
    footnote: "Frozen COCO YOLOv8x, FP32, AP@500 (%). AI-TOD v2 has AP_L = 0.0 by dataset scale, and frozen COCO YOLOv8x has an 11.47% candidate-pool recall ceiling on its tiny 800×800 frames."
  };

  /* ---- Table 2: Isolated Tesla T4 Latency & VRAM (Paper Table 3b) ---- */
  const TBL_DOMAINS_EFF = {
    headers: [
      { label: "Method" },
      { label: "VisDrone-val", sub: "ms / MB" },
      { label: "FLIR Thermal", sub: "ms / MB" },
      { label: "AI-TOD v2", sub: "ms / MB" },
      { label: "KITTI", sub: "ms / MB" },
      { label: "MOT17Det", sub: "ms / MB" }
    ],
    rows: [
      { section: "Single-Pass Scaling" },
      { name: "SP-640", cells: ["50.7 / 1391", "59.6 / 1415", "140.4 / 1439", "47.0 / 1363", "58.8 / 1391"] },
      { name: "SP-1280 / SP-1536†", cells: ["147.6 / 791 ~(1280)~", "203.6 / 977 ~(1280)~", "523.2 / 1085 ~(1280)~", "123.1 / 710 ~(1280)~", "428.1 / 1023 ~(1536)~"] },
      { name: "SP-2560†", cells: ["613.4 / 1558", "794.6 / 2307", "2075.3 / 2358", "398.8 / 1226", "1158.8 / 1900"] },
      { section: "External Slicers & Dense Fusion" },
      { name: "Ultralytics-Tile", cells: ["311.8 / 2313", "60.8 / 1415", "526.5 / 1781", "158.5 / 1527", "767.0 / 2237"] },
      { name: "SAHI-NMS", cells: ["363.6 / 1705", "71.6 / 1682", "687.4 / 1705", "227.2 / 1658", "829.5 / 1705"] },
      { name: "UC", cells: ["375.3 / 1894", "343.4 / 1894", "649.5 / 1896", "414.5 / 1894", "424.4 / 1894"] },
      { name: "SCAHI (dense)", cells: ["435.1 / 2362", "132.2 / 1427", "678.0 / 1845", "225.8 / 1555", "969.3 / 2362"] },
      { name: "GOIS", cells: ["3396.7 / 3340", "811.6 / 2920", "1443.5 / 3593", "1354.7 / 2919", "6112.6 / 3340"] },
      { section: "YOLF Family" },
      { name: "YOLF-S", yolf: true, cells: ["458.1 / **1415**", "107.7 / **757**", "**368.2** / **986**", "190.9 / **871**", "1033.0 / **1448**"] },
      { name: "YOLF-A", yolf: true, cells: ["541.6 / 2127", "218.9 / 986", "503.0 / 1442", "358.5 / 1224", "807.4 / 1669"] },
      { name: "YOLF", yolf: true, cells: ["604.6 / 2127", "219.5 / 987", "674.8 / 1696", "361.5 / 1223", "**773.3** / 1669"] }
    ],
    footnote: "Isolated Tesla T4 timing (200-image subset inside the shared multi-framework harness for SP-640 and all tiled frameworks; standalone full-split sweep after post-load counter reset for SP-1280/1536/2560† — standalone SP-640 peak allocated memory is 597.1 MB, explaining why standalone SP-1280 reads lower than harness SP-640)."
  };

  /* ---- Table 3: Cross-Architecture Generalization (Paper Table 5) ---- */
  const TBL_ARCH = {
    headers: [
      { label: "Detector Backbone" },
      { label: "Paradigm", align: "left" },
      { label: "SP-640", sub: "AP / AP_S / AP_L" },
      { label: "SAHI-NMS", sub: "AP / AP_S / AP_L" },
      { label: "SCAHI", sub: "AP / AP_S / AP_L" },
      { label: "YOLF", sub: "AP / AP_S / AP_L" },
      { label: "Δ vs. SAHI (95% CI)" },
      { label: "Δ vs. SCAHI (95% CI)" }
    ],
    rows: [
      { name: "YOLOv8x", cells: [
        "Anchor-free CNN",
        "16.08 / 6.10 / 64.78",
        "21.64 / 11.78 / 57.65",
        { v: "22.95† / 13.39 / **64.88**", win: "other" },
        { v: "**26.00** / **16.85** / 63.26", win: "yolf" },
        "**+4.36** ~[+3.72, +5.04]~",
        "**+3.05** ~[+2.59, +3.55]~"
      ]},
      { name: "YOLO26x", cells: [
        "End-to-end CNN",
        "19.14 / 8.41 / 63.36",
        "25.00 / 15.10 / 57.68",
        { v: "26.90† / 17.07 / **66.44**", win: "other" },
        { v: "**29.96** / **19.88** / 65.60", win: "yolf" },
        "**+4.96** ~[+4.17, +5.64]~",
        "**+3.06** ~[+2.56, +3.65]~"
      ]},
      { name: "RT-DETR-L", cells: [
        "Real-time DETR",
        "15.73 / 7.40 / 59.49",
        "20.60 / 11.96 / 55.59",
        "20.06‡ / 11.15 / 59.04",
        { v: "**24.04** / **15.11** / **63.37**", win: "yolf" },
        "**+3.44** ~[+2.85, +4.00]~",
        "**+3.98** ~[+3.45, +4.50]~"
      ]},
      { name: "RF-DETR-Large", cells: [
        "DINOv2 DETR",
        "21.50 / 10.62 / 67.03",
        "26.93 / 17.09 / 63.19",
        "26.88‡ / 15.81 / 67.50",
        { v: "**32.06** / **22.36** / **69.82**", win: "yolf" },
        "**+5.13** ~[+4.28, +5.89]~",
        "**+5.18** ~[+4.62, +5.84]~"
      ]},
      { name: "Faster R-CNN", cells: [
        "Two-stage R-CNN",
        "11.86 / 5.49 / 45.81",
        "13.40 / 7.16 / 45.28",
        "13.80‡ / 7.30 / 42.53",
        { v: "**16.13** / **10.32** / **46.75**", win: "yolf" },
        "**+2.73** ~[+2.06, +3.27]~",
        "**+2.33** ~[+1.75, +2.80]~"
      ]}
    ],
    footnote: "VisDrone-val (548 images), AP@500 (%). SCAHI uses native pre-NMS dense heads (†) on YOLO models and post-NMS black-box fallback (‡) on transformers and Faster R-CNN; YOLF uses the identical decoded-box interface on all five. Every 1,000-draw paired bootstrap CI yields P(YOLF > baseline) = 1.000."
  };

  /* ---- Table 4a: Domain-Trained VisDrone (Paper Table 6a) ---- */
  const TBL_VISDRONE_SOTA = {
    headers: [
      { label: "Method" },
      { label: "Val AP@500", sub: "AP / AP_S / AP_L" },
      { label: "Val Official", sub: "AP / AP_50" },
      { label: "Val Lat / VRAM", sub: "ms / MB" },
      { label: "Test-dev AP@500", sub: "AP / AP_S / AP_L" },
      { label: "Test-dev Official", sub: "AP / AP_50" },
      { label: "Test-dev Lat / VRAM", sub: "ms / MB" }
    ],
    rows: [
      { name: "SP-640", cells: ["21.76 / 11.32 / 60.28", "22.19 / 38.66", "38.7 / 241", "15.95 / 5.84 / 44.55", "19.42 / 33.47", "39.6 / 249"] },
      { name: "SP-1280", cells: ["33.63 / 24.58 / 53.08", "34.71 / 57.56", "101.4 / 345", "25.26 / 15.30 / 47.43", "29.92 / 49.89", "106.3 / 385"] },
      { name: "SP-1920", cells: ["34.58 / 26.83 / 44.45", "35.78 / 59.28", "212.4 / 514", "25.76 / 16.85 / 37.81", "30.67 / 51.51", "226.8 / 615"] },
      { name: "Ultralytics-Tile", cells: ["32.90 / 24.11 / 50.69", "34.06 / 56.94", "159.8 / 793", "25.13 / 15.65 / 41.80", "29.93 / 50.34", "188.4 / 793"] },
      { name: "SCAHI", cells: [{ v: "33.19 / 23.70 / **62.11**", win: "other" }, "33.89 / 56.47", "313.4 / 765", "26.10 / 15.60 / 49.54", "30.78 / 51.21", "338.5 / 765"] },
      { name: "SAHI-NMS", cells: [{ v: "34.51 / **27.45** / 48.80", win: "other" }, "35.58 / 59.91", "617.3 / 751", "25.87 / 17.38 / 41.35", "30.85 / 52.03", "721.1 / 751"] },
      { name: "YOLF-S", yolf: true, cells: ["34.07 / 26.01 / 50.44", "35.36 / 58.63", "241.7 / 770", "25.35 / 16.65 / 37.63", "30.26 / 50.84", "243.3 / 770"] },
      { name: "YOLF-A", yolf: true, cells: ["35.42 / 27.40 / 60.82", "36.40 / 60.49", "278.3 / 1359", "27.10 / 17.52 / 49.78", "31.91 / 53.28", "363.6 / 1359"] },
      { name: "YOLF", yolf: true, cells: [
        { v: "**35.44** / 27.41 / 60.82", win: "yolf" },
        { v: "**36.42** / **60.52**", win: "yolf" },
        "340.1 / 1260",
        { v: "**27.14** / **17.54** / **49.87**", win: "yolf" },
        { v: "**31.92** / **53.32**", win: "yolf" },
        "370.0 / 1260"
      ]}
    ],
    footnote: "Public 10-class dronefreak/visdrone-yolov8m checkpoint. Official VisDrone AP excludes ignore regions per benchmark protocol. YOLF runs 1.81×–1.95× faster than sequential SAHI-NMS on this lighter backbone via batched crop inference."
  };

  /* ---- Table 4b: COCO val2017 Control (Paper Table 6b) ---- */
  const TBL_COCO = {
    headers: [
      { label: "Method" },
      { label: "COCO AP@500", sub: "AP / AP_S / AP_L" },
      { label: "Official COCO AP@100", sub: "AP / AP_50 / AP_S / AP_L" },
      { label: "Latency (ms)", sub: "mean ± std / P95" },
      { label: "Peak VRAM", sub: "MB" }
    ],
    rows: [
      { name: "SP-640", cells: [
        { v: "50.30 / 25.54 / **66.42**", win: "other" },
        { v: "50.26 / 66.55 / 25.37 / **66.41**", win: "other" },
        { v: "**60.1 ± 6.1** / 73.0", win: "other" },
        { v: "**664.0**", win: "other" }
      ]},
      { name: "SP-1280", cells: [
        { v: "44.51 / **29.77** / 52.48", win: "sp" },
        "~unavailable~",
        "191.7 ± 21.4 / 242.4",
        "1041.5"
      ]},
      { name: "SAHI-NMS", cells: [
        "49.53 / 25.41 / 65.33",
        "49.51 / 66.31 / 25.25 / 65.33",
        "69.9 ± 9.4 / 86.0",
        "1174.9"
      ]},
      { name: "YOLF", yolf: true, cells: [
        { v: "**50.61** / 29.01 / 64.74", win: "yolf" },
        { v: "**50.57** / **67.52** / **28.73** / 64.73", win: "yolf" },
        "192.5 ± 73.2 / 326.7",
        "1857.4"
      ]}
    ],
    footnote: "All 5,000 images of COCO val2017 under frozen YOLOv8x. Per-image predictions were not archived for the SP-1280 scaling run, so AP@100 is unavailable for SP-1280."
  };

  /* ---- Table 5: Controlled Fusion on Identical SAHI Pools (Paper Table 4) ---- */
  const TBL_FUSION = {
    headers: [
      { label: "Fusion Rule" },
      { label: "VisDrone-val", sub: "AP / AP_S / AP_L" },
      { label: "VisDrone Diag.", sub: "FSR ↓ / Dupe / Miss" },
      { label: "MOT17Det", sub: "AP / AP_S / AP_L" },
      { label: "MOT17 Diag.", sub: "FSR ↓ / Dupe / Miss" },
      { label: "Mechanism / Trade-off", align: "left" }
    ],
    rows: [
      { section: "External Post-Decode Merging Rules" },
      { name: "SAHI-GreedyNMM (IoS=0.50)", cells: [
        "17.97 / 9.89 / 56.44",
        { v: "**3.2** / 0.14 / 27.91", win: "other" },
        { v: "23.69 / **5.68** / 33.93", win: "other" },
        { v: "**25.8** / 1.21 / 30.95", win: "other" },
        "Over-merges neighbors (↑ Miss)"
      ]},
      { name: "WBF (IoU=0.55)", cells: ["20.50 / 11.36 / 56.90", "24.6 / 0.27 / 21.29", "22.82 / 3.73 / 32.76", "69.3 / 1.92 / 15.74", "Averages truncated boxes"] },
      { name: "Cluster-DIoU", cells: ["21.28 / 11.17 / 57.34", "24.2 / 0.18 / 23.03", "21.32 / 3.60 / 29.22", "66.1 / 2.28 / 16.29", "Score-ranked overlap only"] },
      { name: "SAHI-NMS (IoU=0.50)", cells: ["21.32 / 11.16 / 57.37", "24.2 / 0.13 / 23.32", "21.30 / 3.60 / 29.08", "66.4 / 2.03 / 16.74", "Baseline post-decode NMS"] },
      { name: "CAR (λ=0.25)", cells: ["21.45 / 11.53 / 59.59", "19.1 / 0.02 / 24.83", "26.54 / 5.63 / 38.38", "61.6 / 0.48 / 22.37", "Cross-view agreement rescore"] },
      { name: "Standard NMS (IoU=0.40)", cells: ["21.58 / 11.26 / 58.11", "21.2 / 0.02 / 25.21", "21.46 / 3.60 / 29.35", "65.2 / 1.42 / 20.20", "Tighter IoU threshold only"] },
      { name: "DAHI CMA-NMS (IoU=0.50)", cells: ["22.04 / 12.13 / 58.58", "12.2 / 0.07 / 24.67", "22.28 / 5.11 / 28.62", "56.1 / 1.33 / 22.59", "10 px margin + IoS > 0.90"] },
      { name: "Soft-NMS", cells: [
        "22.07 / 11.60 / 60.90",
        { v: "22.2 / 1.08 / **21.18**", win: "other" },
        "25.38 / 3.85 / 36.31",
        { v: "62.4 / 1.46 / **11.96**", win: "other" },
        "Score decay (↑ Dupe)"
      ]},
      { name: "PASI", cells: ["22.33 / 12.35 / 59.38", "22.1 / 0.13 / 22.82", "24.70 / 5.07 / 34.68", "67.2 / 0.12 / 15.95", "Border-aware post-processing"] },
      { name: "Ultralytics-Cut", cells: [
        { v: "23.33 / 12.83 / **64.23**", win: "other" },
        "10.2 / 0.09 / 24.85",
        { v: "**33.44** / 5.32 / **48.16**", win: "other" },
        "48.2 / 0.04 / 21.88",
        "Edge cut (needs global pass)"
      ]},
      { section: "YOLF Three-Part Global Suppression (Additive)" },
      { name: "Stage 4 + NMS", yolf: true, cells: ["23.18 / 12.77 / 63.92", "9.4 / **0.02** / 26.18", "33.03 / 5.30 / 47.60", "48.0 / **0.01** / 24.11", "Removes direct seam cuts"] },
      { name: "Stage 4 + Base Trust", yolf: true, cells: [
        { v: "**23.36** / **12.99** / 63.75", win: "yolf" },
        "9.4 / **0.02** / 26.12",
        "33.05 / 5.30 / 47.61",
        "48.1 / **0.01** / 24.08",
        "Adds global scale anchor"
      ]},
      { name: "Full YOLF Reconciliation", yolf: true, cells: [
        "23.26 / 12.92 / 63.19",
        { v: "**9.3** / **0.02** / 26.09", win: "yolf" },
        "32.71 / 5.27 / 47.38",
        { v: "48.1 / **0.01** / 23.94", win: "yolf" },
        "Adds continuous SG seam decay"
      ]}
    ],
    footnote: "All 13 rows consume the exact same frozen SAHI raw slice candidate pool per dataset (YOLOv8x, D_max = 500 per tile, integer-rounded coordinates), which is why SAHI-NMS here (21.32 / 21.30) differs slightly from live Table 1 (21.64 / 22.10)."
  };

  /* ---- Table 6a: GNMS Kernel Ablation (Paper Table 7a) ---- */
  const TBL_KERNELS = {
    headers: [
      { label: "GNMS Kernel (K=8 Rank)" },
      { label: "VisDrone-dev", sub: "tuning split" },
      { label: "VisDrone-val" },
      { label: "FLIR Thermal" },
      { label: "AI-TOD v2" },
      { label: "KITTI" },
      { label: "MOT17Det" },
      { label: "6-Split Mean", sub: "K=8 / K=0" },
      { label: "Δ vs. ω=0" }
    ],
    rows: [
      { name: "Unweighted (ω = 0)", cells: ["9.08", "23.70", "24.78", "2.42", "26.35", "22.51", "18.14 / 18.41", "—"] },
      { name: "Gaussian Mass (6)", cells: ["9.19", "23.75", "24.55", "2.42", "26.92", "22.75", "18.26 / 18.66", "+0.12"] },
      { name: "Inner-Edge CDF (5)", cells: ["9.39", "24.20", "25.04", "2.44", "27.51", "23.29", "18.64 / 18.70", "+0.50"] },
      { name: "Centrality (4)", cells: ["9.47", "24.12", "25.24", "2.43", "27.86", "23.94", "18.84 / 18.80", "+0.70"] },
      { name: "Super-Gaussian (Selected, 3)", yolf: true, cells: [
        { v: "**9.50**", win: "yolf" },
        { v: "**24.36**", win: "yolf" },
        "25.26",
        { v: "**2.45**", win: "yolf" },
        "27.96",
        "23.76",
        "18.88 / 18.81",
        "+0.74"
      ]},
      { name: "Projection (2)", cells: [
        "9.48",
        "24.29",
        "25.33",
        "2.43",
        { v: "**28.22**", win: "other" },
        "24.48",
        "19.04 / 18.83",
        "+0.90"
      ]},
      { name: "Corridor (1)", cells: [
        "9.46",
        "24.02",
        { v: "**25.35**", win: "other" },
        "2.43",
        "28.01",
        { v: "**26.88**", win: "other" },
        { v: "**19.36** / **19.15**", win: "other" },
        { v: "**+1.22**", win: "other" }
      ]}
    ],
    footnote: "Unfiltered ablation baseline (YOLOv8x, edge-clipped grid, Stage 4 off, Base Trust off). All rows evaluate the identical K = 8 candidate pool per split. Once Stage 4 + Base Trust are enabled (Table 5), center-only Super-Gaussian outperforms Projection on both VisDrone-val and MOT17Det."
  };

  /* ---- Table 6b: Targeted Zoom Budget Ablation (Paper Table 7b) ---- */
  const TBL_ZOOM = {
    headers: [
      { label: "Split" },
      { label: "K = 8 (Unfiltered)", sub: "AP / AP_S (Patches, ms)" },
      { label: "K = 0 (Unfiltered)", sub: "AP / AP_S (Patches, ms)" },
      { label: "ΔAP / ΔAP_S", sub: "K=8 vs. K=0" },
      { label: "Full YOLF (Table 1)", sub: "Stage 4 + Base Trust" }
    ],
    rows: [
      { name: "VisDrone-dev", cells: [
        { v: "**9.50** / **5.73** ~(11.87, 779.9 ms)~", win: "yolf" },
        "9.08 / 5.15 ~(7.46, 488.4 ms)~",
        "+0.42 / +0.58",
        "~— (tuning split)~"
      ]},
      { name: "VisDrone-val", cells: [
        { v: "**24.36** / **14.79** ~(10.56, 730.4 ms)~", win: "yolf" },
        "22.50 / 12.12 ~(6.08, 422.5 ms)~",
        "**+1.86** / **+2.67**",
        { v: "**26.00** ~(+1.64 over unfiltered)~", win: "yolf" }
      ]},
      { name: "FLIR Thermal", cells: [
        { v: "**25.26** / **14.68** ~(3.46, 314.4 ms)~", win: "yolf" },
        "24.59 / 12.39 ~(2.00, 182.3 ms)~",
        "+0.67 / **+2.29**",
        { v: "**26.32** ~(+1.06 over unfiltered)~", win: "yolf" }
      ]},
      { name: "AI-TOD v2", cells: [
        { v: "**2.45** / **2.79** ~(5.73, 349.0 ms)~", win: "yolf" },
        "2.13 / 2.44 ~(4.76, 289.9 ms)~",
        "+0.32 / +0.35",
        { v: "**2.55** ~(+0.10 over unfiltered)~", win: "yolf" }
      ]},
      { name: "KITTI", cells: [
        "27.96 / 16.80 ~(4.63, 290.0 ms)~",
        { v: "**29.84** / **17.45** ~(3.00, 187.8 ms)~", win: "other" },
        "−1.88 / −0.65",
        { v: "**30.38** ~(+2.42 over unfiltered)~", win: "yolf" }
      ]},
      { name: "MOT17Det", cells: [
        "23.76 / **6.54** ~(7.52, 604.2 ms)~",
        { v: "**24.73** / 6.23 ~(6.21, 498.1 ms)~", win: "other" },
        "−0.97 / +0.31",
        { v: "**33.76** ~(+10.00 over unfiltered)~", win: "yolf" }
      ]}
    ],
    footnote: "Super-Gaussian GNMS under the unfiltered ablation baseline (Stage 4 off, Base Trust off). Shows how Stage 3 zoom crops must pair with Stage 4 border filtering and Base Trust on foreground-heavy KITTI and MOT17Det."
  };

  function initAll() {
    buildTable(TBL_DOMAINS_ACC, document.getElementById("tbl-domains-acc"));
    buildTable(TBL_DOMAINS_EFF, document.getElementById("tbl-domains-eff"));
    buildTable(TBL_ARCH, document.getElementById("tbl-arch"));
    buildTable(TBL_VISDRONE_SOTA, document.getElementById("tbl-visdrone-sota"));
    buildTable(TBL_COCO, document.getElementById("tbl-coco"));
    buildTable(TBL_FUSION, document.getElementById("tbl-fusion"));
    buildTable(TBL_KERNELS, document.getElementById("tbl-kernels"));
    buildTable(TBL_ZOOM, document.getElementById("tbl-zoom"));
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initAll);
  } else {
    initAll();
  }
  if (typeof document$ !== "undefined") {
    document$.subscribe(initAll);
  }
})();
</script>
