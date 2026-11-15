---
title: "Reproducible benchmarks"
description: "YOLF benchmark protocol, deterministic sampling, provenance, result ledger, presets, and reproducibility caveats."
---

# Reproducible Benchmarks

YOLF ships an evaluation library in `yolf.evaluation`, but the campaign harness
lives outside the wheel in the repository's top-level `benchmarks/` directory.
That separation is deliberate: library users get the maths, while the project
keeps the dataset paths, hardware notes, and result history that make a
published number auditable.

This page explains how to run the harness, what it records, and which claims
the output does **not** support.

!!! note "Backend status"
    Only CPU and OpenVINO CPU are verified. Benchmarks on CUDA, ROCm, XPU, MPS,
    DirectML, TensorRT, RKNN, or the non-CPU ONNX Runtime providers are
    exploratory until that backend is verified. See
    [Backend validation](guide/backend-validation.md).

!!! warning "Only `current` entries are citable"
    A benchmark is exploratory until its protocol is frozen. The ledger's
    `status` field distinguishes `development`, `current`, `ablation`, and
    `historical` runs. A `current` run also requires `--protocol`, an official
    split, a frozen model, image hashing, bootstrap intervals, and the ledger.
    Do not quote a `development` run in a paper, README, or release note.

## Install

The harness is not installed by `pip install yolf`; run it from a checkout:

```bash
git clone https://github.com/auraflaa/yolf
cd yolf
pip install -e ".[dev]"
```

- **In-process inference** needs the detection stack:
  `pip install -e ".[detect]"`.
- **Server mode** needs a reachable YOLF server; the client itself only uses
  the standard library.

## Protocols

A protocol freezes the rules of a run before results are collected. Protocol
files live in `benchmarks/protocols/` and contain no results:

- `visdrone-val-v3.json` — the v3 VisDrone validation campaign
  (`campaign_v3`, 500 images, seed 42, `projection` fusion, 1000 bootstrap
  resamples).
- `template-development.json` — a copy-and-freeze starting point. It is not
  citable because it does not declare an official split or a model.

```bash
python -m benchmarks run \
  --protocol visdrone-val-v3 \
  --data-dir /datasets/VisDrone2019-DET-val \
  --model weights/yolov8x.pt \
  --device cuda:0 \
  --status current
```

A protocol declares dataset, split, sample size and seed, variant, preset,
model, inference parameters, evaluator settings, bootstrap settings, and
compute ceilings. The optional `method` field selects the benchmark method and
defaults to `yolf`. The runner applies the protocol only where the command line
is silent. For `--status current`, contradictory explicit values and undeclared
detector parameters are rejected rather than silently recorded. In a
`development` run they are preserved as `protocol.overrides` and
`protocol.unprotocoled_params`.

The protocol's SHA-256 is written to `provenance.json`, `run.json`, and the
ledger entry. A changed protocol creates a different digest; never edit a
frozen protocol in place.

## Run modes

YOLF has two built-in modes: in-process inference and a running YOLF server.
The harness ships no third-party detector integrations. If you want to measure
your own method on the same manifest and evaluator, use the
[user-supplied method](#3-user-supplied-methods) contract below.

### 1. In-process inference

```bash
python -m benchmarks run \
  --dataset visdrone \
  --data-dir /datasets/VisDrone2019-DET-val \
  --variant base \
  --preset campaign_v3 \
  --model weights/yolov8x.pt \
  --device cuda:0 \
  --sample-size 500 \
  --seed 42 \
  --warmup 10 \
  --status development
```

The runner has no separate download step. YOLF may still resolve or
auto-download a recognized Ultralytics name, so for an auditable comparison pass
an existing checkpoint and make sure the same file is used for every YOLF run.

Edge runtimes use the same command with explicit `--backend` and `--provider`:

```bash
# Jetson TensorRT engine
python -m benchmarks run \
  --dataset visdrone \
  --data-dir /datasets/VisDrone2019-DET-val \
  --variant s \
  --model weights/yolov8s.engine \
  --backend tensorrt \
  --device cuda \
  --warmup 10 \
  --sample-size 200 \
  --status development

# Portable ONNX Runtime
python -m benchmarks run \
  --dataset visdrone \
  --data-dir /datasets/VisDrone2019-DET-val \
  --variant s \
  --model weights/yolov8s.onnx \
  --backend onnxruntime \
  --provider cuda \
  --warmup 10 \
  --status development
```

The run's `method` block records the backend and provider next to the device,
model, and resolved YOLF configuration.

### 2. Running server

```bash
yolf serve --model weights/yolov8x.pt --variant s --port 8000

python -m benchmarks run \
  --dataset visdrone \
  --data-dir /datasets/VisDrone2019-DET-val \
  --api-url http://127.0.0.1:8000 \
  --variant s \
  --sample-size 200 \
  --status development
```

The client measures wall-clock request latency and records the server's
reported model, variant, device info, and resolved configuration from
`GET /info`. If the server requires authentication, set
`YOLF_SERVER_API_KEY` or pass `--api-key`.

### 3. User-supplied methods

The harness does not ship implementations for other detectors. To measure your
own method, provide a Python module with a factory:

```python
def create_method(config):
    return MyMethod(config)


class MyMethod:
    name = "my-method"
    model = None
    device = "cuda:0"

    def __init__(self, config):
        self.threshold = config["method_args"].get("threshold", 0.5)

    def predict(self, image_path):
        return [
            {"label": "car", "bbox": [x, y, width, height], "score": 0.93},
        ]
```

`bbox` is `[x, y, width, height]`, the same convention as the harness ground
truth. A `box` field is also accepted as `[x1, y1, x2, y2]` and converted
automatically. The return value can instead be a mapping with
`bounding_boxes`, `detections`, or `boxes`, or an object whose `to_dict()`
returns that list.

Place the file at `benchmarks/methods/<name>.py` and run it by name, or pass a
path or an importable `module:factory`:

```bash
python -m benchmarks run \
  --dataset visdrone \
  --data-dir /datasets/VisDrone2019-DET-val \
  --method my_method \
  --method-args '{"threshold": 0.4}' \
  --method-name my-method \
  --status development

python -m benchmarks run ... --method path/to/my_method.py
python -m benchmarks run ... --method my_package.methods:create_method
```

An installed package can register a method through the
`yolf.benchmark_methods` entry-point group. When `--method-name` is omitted,
the ledger label comes from the module's `NAME` or the file/module name.

Every plugin run records the source path, source SHA-256, factory name, method
arguments, and the configuration returned by an optional `get_config()`.
Predictions and per-image failures use the same artifacts and evaluator as a
YOLF run. If the method returns `stats` with `tiles_evaluated`, `zoom_crops`,
`total_patches`, `pixels_processed`, or `pixel_amplification`, those counters
feed `metrics.compute`; without them `compute.available` is `false`.

A protocol can pin a user method with `"method": "my_method"`. When the field
is absent it means `yolf`, and the protocol SHA is unchanged. A `current` run
still requires an official split, bootstrap intervals, image hashing, and the
ledger. The model field may be null for a plugin because the plugin owns its
weights; the source digest is what identifies the implementation.

`--method` cannot be combined with `--api-url`, and `--method server` requires
`--api-url`.

## Sampling and manifests

`--sample-size N --seed S` selects images with a deterministic
random-without-replacement draw over the sorted population. The exact sample is
written to `manifest.json` with each image's size and SHA-256.

If you pass `--data-dir` but no `--images-dir`, the runner tries the dataset's
standard image layout. Explicit `--images-dir` is safer for bespoke datasets.

!!! danger "Sampled ground truth is filtered"
    Evaluation uses **only the sampled images' ground truth**. Counting the
    remaining dataset objects as false negatives would silently destroy recall.
    `metrics.json` records the evaluated image/object counts, and
    `run.json` separately records the source dataset counts and how many
    ground-truth entries fell outside the manifest.

## Artifacts

Each run directory contains:

| File | Contents |
|---|---|
| `manifest.json` | Sorted image list, sample policy, seed, sizes, SHA-256 per image, manifest digest |
| `provenance.json` | Git commit and dirty-tree digests, dependency versions, Python/platform/CPU/memory, checkpoint hash, command, requested parameters, protocol metadata, plugin source and digest |
| `predictions.json` | Normalised per-image predictions and, for live runs, latency and pipeline or plugin telemetry |
| `metrics.json` | mAP/AP, per-class results, optional size metrics, image-level intervals, compute accounting, latency distribution, failures |
| `errors.json` | Per-image failures, when any occurred |
| `summary.txt` | Human-readable summary, including protocol and interval lines |
| `run.json` | Final document, including protocol metadata and the ledger sequence and entry digest |

`run.json` is written after the ledger entry because it contains that entry's
identity, so it is not listed inside the entry's artifact hashes.

## Evaluation semantics and limitations

The harness calls `yolf.evaluation`, not `pycocotools`. Artifacts state the
caveat explicitly:

- AP is **101-point interpolated** AP.
- mAP averages **classes present in the evaluated sample**, not a fixed dataset
  class list.
- Size metrics use a COCO-area approximation, not pycocotools area ranges.
- `--mode ap --eval-iou` reports single-IoU AP; `--mode map` reports the mean
  over IoU 0.50:0.05:0.95.

These choices are reproducible, but they mean the numbers are **not directly
comparable** to COCO leaderboard mAP. When comparing with a paper that used
pycocotools, re-evaluate the YOLF run with the same evaluator or state the
difference explicitly.

## Confidence intervals

Pass `--bootstrap N` (or set `bootstrap` in a protocol) to compute percentile
confidence intervals:

```bash
python -m benchmarks run ... \
  --bootstrap 1000 --bootstrap-seed 42 --confidence-level 0.95
```

The resampling unit is the **evaluated image**, not the detection. Detections
from the same image are correlated; resampling them would produce intervals
that are far too narrow. Images are drawn with replacement, and duplicate draws
are kept distinct so the evaluator sees the correct multiplicity.

Intervals are written to `metrics.uncertainty` for the headline metrics
(`mAP`, `mAP50`, `mAP75`, or `AP`, `precision`, `recall`, `f1`) and to
`metrics.latency_ms.uncertainty` for mean, median, and p95 latency. Each
interval records its estimate, bounds, confidence level, resample count, seed,
and YOLF variant, so it can be reproduced.

!!! warning "Intervals are not a significance test"
    A confidence interval describes sampling variability for the recorded
    manifest. It does not correct a biased protocol, a non-official split, an
    unmatched compute budget, or checkpoint drift. Overlapping intervals are
    not evidence of no difference, and separated intervals are not a paired
    test. For a comparative YOLF claim, evaluate both variants on the same
    manifest and use an image-level paired bootstrap.

## Compute accounting

When YOLF runs in-process, or through a server that returns pipeline telemetry,
`metrics.compute` records:

- `detector_patches_total` and per-image patch counts (mean, median, p95);
- `tiles_total` and `zoom_crops_total`;
- `pixels_processed_total`;
- `pixel_amplification` per image; and
- the protocol ceiling, when one is declared.

Detector patches and processed pixels are the compute units. Latency is
recorded too, but it depends on the host, device, batch size, and load, so it is
not a compute budget. The YOLF server or a user-supplied method must return
per-image `stats` to support an efficiency claim; otherwise `compute.available`
is `false` and no efficiency comparison is valid.

If a protocol declares `compute.max_patches_per_image`, a `current` run that
exceeds it is rejected. A `development` run records the overrun as a warning.

## Provenance

`provenance.json` deliberately records inconvenient facts:

- the exact git commit;
- a digest of worktree and staged diffs, plus whether the tree was dirty;
- dependency versions (including `torch`, CUDA, and `ultralytics` when present);
- Python, platform, CPU model, logical core count, and memory;
- the checkpoint path, size, and SHA-256 when it exists locally;
- the command line and working directory;
- the frozen protocol name, path, SHA-256, declared defaults, and any recorded
  override or unprotocoled parameter;
- the requested parameters and the resolved configuration when the detector
  reports one;
- for a user-supplied method, the source path, source SHA-256, factory name,
  method arguments, and resolved plugin configuration.

Server runs record the model reported by the server rather than the client's
local default. Plugin runs record the model their method reports, if any.

## The result ledger

The ledger is append-only JSONL at `benchmarks/ledger.jsonl` (override with
`--ledger` or `YOLF_BENCHMARK_LEDGER`). Each entry contains:

- a monotonically increasing `sequence`;
- `previous_sha256`, the digest of the preceding entry;
- `entry_sha256`, the digest of the entry body;
- the dataset/manifest digest, YOLF variant, protocol digest, metrics, git and
  dependency identity, artifact hashes, run directory, and notes.

Verify it with:

```bash
python -m benchmarks verify
python -m benchmarks list --limit 20
python -m benchmarks show <run_id>
```

`verify` recomputes every digest and link. An edit, deletion, or reordering
breaks the chain and is reported. This is **tamper evidence, not tamper
proofing**: someone can rewrite the entire chain. Publish the ledger and the
referenced run artifacts together when a result is cited.

## Comparing runs

```bash
python -m benchmarks compare <run_a> <run_b>
python -m benchmarks compare <run_a> <run_b> --json
```

`compare` refuses different dataset names, splits, manifests, evaluator
settings, or protocol digests by default. If an unpaired or cross-protocol
comparison is intentional, `--allow-different-samples` and
`--allow-different-protocols` downgrade those specific checks to warnings. The
output reports metric deltas, relative change, confidence-interval overlap, and
whether mean compute is matched (a 0.8–1.25× ratio). Missing compute counters
are reported as a warning because they do not support an efficiency claim, and
non-`current` runs are flagged.

!!! warning "Interval overlap is not a significance test"
    `compare` reports overlap as a descriptive check only. It is not a
    hypothesis test and not a paired bootstrap. A paired claim requires both
    YOLF variants to be evaluated on the same manifest, followed by an
    image-level paired bootstrap.

### Status values

| Status | Meaning |
|---|---|
| `development` | Exploratory. Not citable. |
| `current` | Protocol-compliant result. Citable. |
| `ablation` | Controlled comparison of a variant or parameter. |
| `historical` | Superseded; kept for traceability, never deleted or edited. |

To supersede a result, append a new run (for example with `--status historical`
and a note naming the superseded `run_id`) and leave the original line intact.

## What the harness does not establish

A recorded run is auditable, not automatically publishable. Before claiming a
state-of-the-art result:

1. **Freeze the protocol.** Same backbone, same confidence/NMS thresholds,
   same label namespace, same evaluation IoU, and same image sample for every
   YOLF variant. Mark the run `current` and use `compare`; recorded differences
   are not corrected for you.
2. **Match compute.** YOLF's adaptive passes can cost more inference work than
   a single full-image pass. Report detector patches and processed pixels for
   every YOLF run, and compare at matched budgets where the claim is efficiency.
   Latency alone is not enough.
3. **Report uncertainty.** Use `--bootstrap` or a protocol's bootstrap setting,
   and report the image-level interval alongside every point estimate. A small
   delta with overlapping intervals is not a demonstrated improvement; a paired
   claim needs a paired bootstrap.
4. **Use official splits and protocols.** A convenient local export is not a
   leaderboard submission. State which split, annotation version, and scoring
   server were used.
5. **Keep latency honest.** Latency is hardware-, batch-, and load-dependent.
   Never compare a GPU YOLF run against a CPU YOLF run without saying so.
6. **Publish the evidence.** Cite the ledger entry's `run_id` and digest, and
   include the run directory or an archive with the same hashes.
7. **Audit a user-supplied method.** The harness records what the plugin
   returned, not whether the plugin is honest or correct. Publish the plugin
   source digest and review preprocessing, weights, thresholds, and any
   test-set leakage before citing its numbers.

See [`benchmarks/README.md`](https://github.com/auraflaa/yolf/blob/main/benchmarks/README.md)
for the harness source layout and developer commands.
