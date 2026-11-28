# YOLF Media Generator

Tools in this directory rebuild the repository visual assets under
`docs-src/assets/`:

- [`make_assets.py`](make_assets.py) — builds the repository banner
  (`docs-src/assets/yolf-banner.jpg`) and literal pipeline demo GIF
  (`docs-src/assets/yolf-demo.gif`) from real Base YOLF (`YOLO26s`) inference.
- [`make_benchmarks.py`](make_benchmarks.py) — renders the 3× HiDPI light and
  dark non-overlapping benchmark visuals (`yolf-benchmarks[-dark].png` 3×2 bar
  summary and `yolf-comparison[-dark].png` cross-architecture/domain-trained/COCO
  table) via headless Edge/Chrome.
- [`make_visuals.py`](make_visuals.py) — renders the 1200×630 social preview
  card (`docs-src/assets/social-card.png`) from `yolf-banner.jpg` and the
  light/dark GNMS kernel visuals (`docs-src/assets/yolf-kernels.png` and
  `docs-src/assets/yolf-kernels-dark.png`) directly from
  `yolf.utils.calculate_centrality_many`.

These are maintainer utilities. They are not installed with the `yolf` wheel.

## Requirements

- `yolf[detect]` (for live `make_assets.py` inference; not needed when
  rendering from a saved `--detections` JSON)
- Pillow (`PIL`) and NumPy (installed with `yolf[detect]`)
- Microsoft Edge or Google Chrome (for `make_benchmarks.py` headless PNG export)

## Rebuilding the banner and demo GIF

The banner and demo GIF intentionally use **two distinct VisDrone scenes** so
readers see both a dense wide intersection banner and a multi-stage aerial
highway trace:

1. **Banner (`docs-src/assets/yolf-banner.jpg`):** wide intersection crop
   (`3000 × 771`, `crop-y=10`) with Base YOLF (`YOLO26s`) final green boxes.
2. **Demo GIF (`docs-src/assets/yolf-demo.gif`):** literal Base YOLF
   (`YOLO26s`) execution trace (`960 × 540`, 20 FPS) showing:
   - **Stage 1 — Global discovery:** blue temporary detections from the full-frame pass.
   - **Stage 2 — Coverage grid:** sliding 640 px static coverage tiles with blue candidates.
   - **Stage 3 — Targeted zoom:** sliding 320 px amber zoom crops recovering small distant objects.
   - **Stage 4 — Geometry-aware fusion:** dashed red suppressed duplicates and fragments fading out as the final green boxes converge.

### Live capture + render

```bash
# Capture a literal Base YOLF execution trace (discovery, grid, zooms, suppressed, final)
python scripts/media/make_assets.py capture \
  --image path/to/visdrone_highway.jpg \
  --model yolo26s.pt \
  --variant base \
  --conf 0.26 \
  --output build/trace.json

# Render the demo GIF from the saved trace (no GPU required)
python scripts/media/make_assets.py gif \
  --image path/to/visdrone_highway.jpg \
  --detections build/trace.json \
  --output docs-src/assets/yolf-demo.gif

# Render the banner on a separate wide scene
python scripts/media/make_assets.py banner \
  --image path/to/visdrone_intersection.jpg \
  --model yolo26s.pt \
  --variant base \
  --conf 0.26 \
  --crop-y 10 \
  --width 3000 --height 771 \
  --output docs-src/assets/yolf-banner.jpg
```

You can also run `python scripts/media/make_assets.py both --image ... --model yolo26s.pt`
when prototyping both assets on a single scene, or pass `--detections` to
`banner` and `gif` to re-render styling without re-running inference.

## Rebuilding the README benchmark visuals

```bash
python scripts/media/make_benchmarks.py
```

This writes `docs-src/assets/yolf-benchmarks[-dark].png` (3×2 multi-domain &
Seam FSR bars) and `docs-src/assets/yolf-comparison[-dark].png` (cross-architecture,
domain-trained VisDrone, and COCO val2017 comparison table) at 3× device scale
factor with zero overlapping rows between the two visuals. Full single-pass
scaling, Tesla T4 latency/VRAM, 13-rule reconciliation, and ablation tables live
in [`docs-src/benchmarks.md`](../../docs-src/benchmarks.md).

## Attribution and licensing

Source image provenance and dataset licensing notes are tracked in
[`docs-src/assets/ATTRIBUTION.txt`](../../docs-src/assets/ATTRIBUTION.txt).
Verify the source image license before replacing either asset.
