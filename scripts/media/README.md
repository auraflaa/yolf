# Media generation

Regenerate the repository banner and demo GIF from a source image plus YOLF
detections. This is developer tooling; it is not installed in the `yolf` wheel.

## Requirements

```bash
pip install -e ".[detect]"
```

The scripts use Pillow for drawing. If you pass `--detections`, the detection
stack is not needed.

## Banner

```bash
python scripts/media/make_assets.py banner \
  --image path/to/wide-source.jpg \
  --detections path/to/predictions.json \
  --labels person \
  --crop-y 0 --crop-height 900 \
  --output docs/assets/yolf-banner.jpg
```

Defaults: `3000x771`, JPEG quality 94, cyan `#2CC6D9` boxes. The image is
center-cover cropped, never stretched. Use `--crop-y` / `--crop-height` when a
specific strip is required.

## Demo GIF

```bash
python scripts/media/make_assets.py gif \
  --image path/to/source.jpg \
  --detections path/to/predictions.json \
  --labels car,truck,bus \
  --output docs/assets/yolf-demo.gif
```

Defaults: `900x506`, 20 fps, 6 dynamic-focus detections, blue/green stage
colours, and no counts or metric text in the overlay. The highest-scoring
detections drive the dynamic-focus phase; the rest are revealed by the static
coverage grid.

## Detections

`--detections` accepts:

- a YOLF CLI `--json` envelope (`detections`),
- a benchmark-style object with `dets`, `bounding_boxes`, or `boxes`,
- a plain list of detections.

Each detection needs `label`, `score`, and either:

- `box`: `[x1, y1, x2, y2]`, or
- `bbox`: `[x, y, width, height]`.

If `--detections` is omitted, the script runs YOLF on the image with
`yolov8x.pt`. Override with `--model`, `--device`, and `--confidence`.

Generate a detection file separately with:

```bash
yolf predict path/to/image.jpg --json > predictions.json
```

## Current assets

The tracked outputs are:

- `docs/assets/yolf-banner.jpg`
- `docs/assets/yolf-demo.gif`

The banner/GIF are kept in place until new source images and detections are
provided. Media attribution lives in `docs/assets/ATTRIBUTION.txt`.
