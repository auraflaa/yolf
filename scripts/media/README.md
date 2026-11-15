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
  --output docs-src/assets
```

This runs YOLF-S once and writes:

- `docs-src/assets/yolf-banner.jpg` at `3000x771`
- `docs-src/assets/yolf-demo.gif` at `900x506`

The banner automatically selects the horizontal strip with the highest
detection coverage. The GIF walks through dynamic refinement crops, static
coverage tiles, and the final fusion. Dynamic crops appear first for
readability; this is an illustration, not a literal replay of one inference
run. Only the active tile is outlined. When the active tile changes, the
outline slides to the next tile before that tile's detections are revealed.
No counts or metric text is drawn in the GIF overlay.

Defaults:

- model: `yolo26s.pt`
- variant: `s`
- device: automatic
- confidence: `0.25`
- box colour: automatic high-contrast palette selection
- GIF: 20 fps, 192-colour palette

Override with `--model`, `--device`, `--confidence`, `--variant`, `--labels`,
`--min-score`, `--box-color #RRGGBB`, or `--thickness`.

## Build one output

```bash
# Banner only
python scripts/media/make_assets.py banner \
  --image path/to/scene.jpg \
  --output docs-src/assets/yolf-banner.jpg

# Demo GIF only
python scripts/media/make_assets.py gif \
  --image path/to/scene.jpg \
  --output docs-src/assets/yolf-demo.gif
```

Banner-specific controls:

- `--width`, `--height`
- `--crop-y`, `--crop-height` to force a slice instead of the automatic one
- `--quality`

GIF-specific controls:

- `--width`, `--height`
- `--fps`
- `--box-color`, `--dynamic-color`, `--static-color`
- `--slide-frames` controls how many frames the active window takes to move
  between tiles; set it to `0` to switch instantly.
- `--dynamic-count` is only used as a fallback when diagnostics are absent.

The tracked VisDrone assets use the cyan palette from the reference cut:

```bash
python scripts/media/make_assets.py banner \
  --image data/visdrone/test/images/0000320_00900_d_0000008.jpg \
  --output docs-src/assets/yolf-banner.jpg \
  --variant s --model yolo26s.pt --device cpu \
  --box-color "#00E5FF" --width 3000 --height 771

python scripts/media/make_assets.py gif \
  --image data/visdrone/test/images/0000337_01000_d_0000038.jpg \
  --output docs-src/assets/yolf-demo.gif \
  --variant s --model yolo26s.pt --device cpu \
  --box-color "#00E5FF" --slide-frames 5
```

## Detection and diagnostics files

`--detections` accepts:

- a YOLF CLI `--json` envelope (`detections`),
- a benchmark-style object with `dets`, `bounding_boxes`, or `boxes`,
- a plain list of detections.

Each detection needs `label`, `score`, and either:

- `box`: `[x1, y1, x2, y2]`, or
- `bbox`: `[x, y, width, height]`.

To keep the real GIF geometry and fusion behaviour when using a precomputed
file, include the YOLF `diagnostics` object in the same JSON, or pass
`--diagnostics` separately. Diagnostics are produced by running YOLF with
`diagnostics=True`; the GIF reads `diagnostics.tiles`,
`diagnostics.dynamic_crops`, and the candidate/fusion trace
(`diagnostics.candidates` plus `diagnostics.fusion`). The fusion stage colours
the actual NMS/GNMS losers orange, using the real IoU and centrality
thresholds. The animation is an illustration of the method, not a literal
inference replay; tiles show only their own detections, and the fusion stage
shows the saved candidate/suppression trace.

Capture the intermediate result once and reuse it without re-running inference:

```bash
python scripts/media/make_assets.py capture \
  --image data/visdrone/test/images/0000337_01000_d_0000038.jpg \
  --output build/visdrone-0000337.json \
  --variant s --model yolo26s.pt --device cpu

python scripts/media/make_assets.py gif \
  --image data/visdrone/test/images/0000337_01000_d_0000038.jpg \
  --detections build/visdrone-0000337.json \
  --output docs-src/assets/yolf-demo.gif \
  --box-color "#00E5FF" --slide-frames 5
```

If diagnostics are unavailable, the banner still works and the GIF falls back
to a labelled overview with an explicit warning.

Generate a standalone detection file with:

```bash
yolf predict path/to/image.jpg --json > predictions.json
```

## Current assets

The tracked outputs are:

- `docs-src/assets/yolf-banner.jpg`
- `docs-src/assets/yolf-demo.gif`

Media attribution lives in `docs-src/assets/ATTRIBUTION.txt`.
