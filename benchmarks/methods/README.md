# Benchmark methods

YOLF ships **no predefined competitor methods**. Add your own method here, or
point the runner at any Python file/module.

## Contract

A method file exports one factory:

```python
def create_method(config):
    return MyMethod(config)
```

`MyMethod` must expose:

```python
def predict(self, image_path: str):
    ...
```

The return value can be:

```python
[
    {"label": "car", "bbox": [x, y, w, h], "score": 0.93},
    ...
]
```

or a mapping:

```python
{
    "bounding_boxes": [...],
    "stats": {
        "tiles_evaluated": 4,
        "zoom_crops": 0,
        "total_patches": 4,
        "pixels_processed": 655360,
        "pixel_amplification": 1.0,
    },
    "metadata": {"name": "my-method"},
}
```

A mapping may use `detections` or `boxes` instead of `bounding_boxes`. Optional
method attributes are `name`, `model`, `device`, `backend`, `provider`, and
`get_config()`. `bbox` is `[x, y, width, height]`. A `box` field is accepted as
`[x1, y1, x2, y2]` and converted automatically.

## Run a local method

```bash
cp my_method.py benchmarks/methods/my_method.py

python -m benchmarks run \
  --dataset visdrone \
  --images-dir data/visdrone/val/images \
  --data-dir data/visdrone \
  --method my_method \
  --method-args '{"threshold": 0.4}' \
  --method-name my-method \
  --status development
```

Other forms:

```bash
--method path/to/my_method.py
--method path/to/my_method.py:create_method
--method my_package.my_methods:create_method
```

Installed packages can register a method through the
`yolf.benchmark_methods` entry-point group.

A frozen protocol can select the method with `"method": "my_method"`. When the
field is absent it defaults to `yolf`, and existing protocol SHA-256 values are
unchanged. `--method` cannot be combined with `--api-url`; use
`--method server --api-url ...` for the YOLF server.

## What the harness records

The run records the plugin source path, SHA-256, factory, method arguments,
resolved plugin config, predictions, failures, and the normal accuracy and
latency blocks. Compute counters are only available when the plugin returns
`stats`; otherwise `compute.available` is `false`.

No method implementation is included in this repository. That is deliberate.
