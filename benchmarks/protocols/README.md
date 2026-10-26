# Benchmark protocols

A protocol freezes the rules of a benchmark run: dataset, official split,
sample size and seed, inference parameters, evaluator settings, uncertainty
settings, and compute ceilings. Protocols contain **no results**.

- `visdrone-val-v3.json` — prospective protocol for the v3 VisDrone campaign.
  It reproduces the `campaign_v3` inference preset (`confidence=0.01`,
  detector NMS `iou_threshold=0.65`, `base_pass_iou=0.25`, `pe_v2` fusion) and
  requires 500 images, 1000 bootstrap resamples, and size-stratified metrics.
- `template-development.json` — starting point for a new protocol. It is not
  citable because `official_split` is false.

A run is marked `current` only when:

1. `--protocol` is supplied;
2. no explicit CLI value contradicts the protocol;
3. the manifest contains at least `min_images` images;
4. hashing and the ledger are enabled; and
5. the protocol has `official_split: true` and `bootstrap >= 1`.

For a different dataset, copy the template, set the dataset/split and the exact
official scoring rules, and record the protocol in the ledger with the run.
Changing a protocol after collecting results creates a new protocol; never edit
a frozen protocol in place.
