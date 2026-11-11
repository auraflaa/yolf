# Media generation

One script builds the repository banner and demo GIF from a single image. The
demo uses the real YOLF-S pipeline: the coverage tiles and dynamic refinement
crops come from `result.metadata["diagnostics"]`, not from synthetic animation
geometry.

This is developer tooling; it is not installed in the `yolf` wheel.

## Requirements

```bash
pip install -e ".[detect]"
```

Pillow is required for drawing. If you pass `--detections` with a precomputed
YOLF JSON file, the detection stack is not needed.

## Build both

```bash
python scripts/media/make_assets.py both \
  --image path/to/scene.jpg \
  --output docs/assets
```

This runs YOLF-S once and writes:

- `docs/assets/yolf-banner.jpg` at `3000x771`
- `docs/assets/yolf-demo.gif` at `900x506`

The banner automatically selects the horizontal strip with the highest
detection coverage. The GIF walks through the actual YOLF-S dynamic refinement
crops, the static coverage tiles, and the final fused detections. Tiles appear
only when they become active, and their detections are revealed one beat at a
time. No counts or metric text is drawn in the overlay.

Defaults:

- model: `yolov8x.pt`
- variant: `s`
- device: automatic
- confidence: `0.25`
- GIF: 20 fps, 192-colour palette

Override with `--model`, `--device`, `--confidence`, `--variant`, `--labels`,
`--min-score`, or `--thickness`.

## Build one output

```bash
# Banner only
python scripts/media/make_assets.py banner \
  --image path/to/scene.jpg \
  --output docs/assets/yolf-banner.jpg

# Demo GIF only
python scripts/media/make_assets.py gif \
  --image path/to/scene.jpg \
  --output docs/assets/yolf-demo.gif
```

Banner-specific controls:

- `--width`, `--height`
- `--crop-y`, `--crop-height` to force a slice instead of the automatic one
- `--quality`

GIF-specific controls:

- `--width`, `--height`
- `--fps`
- `--box-color`, `--static-color`
- `--dynamic-count` is only used as a fallback when diagnostics are absent.

## Detection and diagnostics files

`--detections` accepts:

- a YOLF CLI `--json` envelope (`detections`),
- a benchmark-style object with `dets`, `bounding_boxes`, or `boxes`,
- a plain list of detections.

Each detection needs `label`, `score`, and either:

- `box`: `[x1, y1, x2, y2]`, or
- `bbox`: `[x, y, width, height]`.

To keep the real GIF geometry when using a precomputed file, include the YOLF
`diagnostics` object in the same JSON, or pass `--diagnostics` separately.
Diagnostics are produced by running YOLF with `diagnostics=True`; the generated
GIF reads `diagnostics.tiles` and `diagnostics.dynamic_crops`.

If diagnostics are unavailable, the banner still works and the GIF falls back
to a labelled overview with an explicit warning.

Generate a standalone detection file with:

```bash
yolf predict path/to/image.jpg --json > predictions.json
```

## Current assets

The tracked outputs are:

- `docs/assets/yolf-banner.jpg`
- `docs/assets/yolf-demo.gif`

Media attribution lives in `docs/assets/ATTRIBUTION.txt`.
