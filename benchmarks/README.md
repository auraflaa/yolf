# YOLF Benchmark Harness

This directory contains the reproducible benchmark runner, provenance
collector, and append-only result ledger used for YOLF results. It is **not**
part of the installable `yolf` wheel: campaign paths, hardware logs, and result
history should not ship to library users.

The user-facing guide is [`docs-src/benchmarking.md`](../docs-src/benchmarking.md).

## Quick start

From the repository root:

```bash
# In-process YOLF run
python -m benchmarks run \
  --dataset visdrone \
  --data-dir /datasets/VisDrone2019-DET-val \
  --variant base --preset campaign_v3 \
  --model weights/yolov8x.pt --device cuda:0 \
  --sample-size 500 --seed 42 \
  --status development

# YOLF edge runtime (TensorRT engine or ONNX Runtime)
python -m benchmarks run \
  --dataset visdrone --data-dir /datasets/VisDrone2019-DET-val \
  --variant s --model weights/yolov8s.engine \
  --backend tensorrt --device cuda --warmup 10 \
  --status development

# YOLF REST server run
python -m benchmarks run \
  --dataset visdrone --data-dir /datasets/VisDrone2019-DET-val \
  --api-url http://127.0.0.1:5000 --variant s \
  --status development

# Inspect and verify the ledger
python -m benchmarks verify
python -m benchmarks list --limit 20
python -m benchmarks show <run_id>

# Compare two ledger runs (refuses incompatible protocols by default)
python -m benchmarks compare <run_a> <run_b>
```

Every run writes a self-contained directory under `benchmarks/runs/<run_id>/`
and appends one hash-chained entry to `benchmarks/ledger.jsonl`.

## User-supplied methods

The harness ships no predefined competitor methods. Add your own by creating
`benchmarks/methods/<name>.py` (or passing a path or `module:factory`):

```python
def create_method(config):
    return MyMethod(config)


class MyMethod:
    def predict(self, image_path):
        return [{"label": "car", "bbox": [x, y, w, h], "score": 0.9}]
```

Then run it with `--method`:

```bash
python -m benchmarks run \
  --dataset visdrone --data-dir /datasets/VisDrone2019-DET-val \
  --method my_method --method-args '{"threshold": 0.4}' \
  --method-name my-method --status development
```

The full contract, result shapes, optional telemetry, and provenance behavior
are in [`methods/README.md`](methods/README.md) and
[`docs-src/benchmarking.md`](../docs-src/benchmarking.md#3-user-supplied-methods).
`method` is an optional protocol field; when absent it defaults to `yolf`, so
existing protocol digests do not change.

## Protocols

A citable run needs a frozen protocol, not just a command line. Protocols live
in `benchmarks/protocols/` and declare the dataset, official split, sample size
and seed, inference parameters, evaluator settings, uncertainty settings, and
compute ceilings. They contain no results.

```bash
# Reproduce the frozen v3 VisDrone protocol
python -m benchmarks run \
  --protocol visdrone-val-v3 \
  --data-dir /datasets/VisDrone2019-DET-val \
  --model weights/yolov8x.pt --device cuda:0 \
  --status current
```

`--status current` is rejected unless the protocol has an official split, a
frozen model identifier, a positive bootstrap count, image hashing, and the
ledger enabled. An explicit CLI value that contradicts the protocol, or an
undeclared detector parameter, is also rejected. A `development` run records
those differences under `protocol.overrides` and
`protocol.unprotocoled_params` instead. Never edit a frozen protocol in place:
copy it, rename it, and freeze the new version.

## Uncertainty

`--bootstrap N` (or a protocol's `bootstrap` field) computes percentile
confidence intervals by resampling **evaluated images**, not detections.
Detections from one image are correlated, so resampling them would make the
interval dishonestly narrow. Intervals are seeded (`--bootstrap-seed`) and
reproducible, and are written under `metrics.uncertainty`; latency intervals
are written under `metrics.latency_ms.uncertainty`.

```bash
python -m benchmarks run ... --bootstrap 1000 --bootstrap-seed 42 \
  --confidence-level 0.95
```

An interval describes sampling variability for the recorded manifest. It does
not repair a biased protocol, a non-official split, an unmatched compute
budget, or a checkpoint that was not frozen.

## Compute

Efficiency claims use detector work, not wall-clock alone. When the pipeline
reports it, `metrics.compute` records detector patches per image, processed
pixels, and pixel amplification. Latency is also recorded, but it depends on the
host, load, and device, so it is not a compute budget. If a YOLF server does
not report per-image stats, the harness reports `compute.available: false`.

## Comparing runs

```bash
python -m benchmarks compare <run_a> <run_b>
python -m benchmarks compare <run_a> <run_b> --json
```

`compare` refuses different datasets, splits, manifests, evaluator settings, or
protocols by default. Use `--allow-different-samples` or
`--allow-different-protocols` only when an unpaired or cross-protocol comparison
is intentional; both are then reported as warnings. The output shows metric
deltas, whether confidence intervals overlap, and whether mean compute is
matched (0.8–1.25× ratio). Interval overlap is descriptive: it is not a
hypothesis test and not a paired bootstrap. For a paired claim, evaluate both
YOLF variants on the same manifest and use an image-level paired bootstrap.

## Development

```bash
python -m compileall -q benchmarks
ruff check benchmarks --select E9,F63,F7,F82
python -m unittest discover -s benchmarks/tests -t . -p "test_*.py" -v
```

The harness tests live under `benchmarks/tests/`, not the root `tests/`
directory, so installed-wheel CI jobs remain unaffected.

## Rules

1. Only entries with `"status": "current"` **and** a frozen protocol are
   citable. A protocol edit invalidates the comparison; publish a new protocol.
2. Never edit or delete ledger lines. Publish a new run instead.
3. A number is not comparable unless the backbone, thresholds, label
   namespace, evaluation IoU, protocol, and image sample are recorded and
   identical. Use `compare` to check this rather than reading the table.
4. Report image-level bootstrap intervals. A point estimate alone is not
   evidence that two YOLF runs differ.
5. Efficiency claims require matched compute: report detector patches and
   processed pixels for every YOLF run. Latency is hardware- and load-dependent
   and is not a compute budget.
6. The ledger is tamper-evident, not tamper-proof. Publish the ledger together
   with the referenced run artifacts.
