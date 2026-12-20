---
name: yolf
description: Engineering judgment and diagnostic playbooks for YOLF (You Only Look Focused) high-resolution adaptive object detection. Use when deciding whether to use YOLF vs single-pass scaling, choosing a variant (base/A/S), tuning zoom/fusion parameters, hitting a latency budget, or fixing missed tiny objects, seam splits, OOM, or backend errors.
license: Apache-2.0
compatibility: Python 3.9+ (3.11+ recommended); requires an existing detector checkpoint (never invent one). Installed `yolf --help` is the source of truth for flags and install extras.
metadata:
  version: "1.0.7"
  package: "yolf"
  docs: "https://auraflaa.github.io/yolf/"
  repository: "https://github.com/auraflaa/yolf"
---

# YOLF Field Manual

YOLF wraps a **frozen** detector and changes *where* and *at what resolution* it runs (global discovery → coverage grid → targeted zoom crops → geometry-aware fusion). Do **not** duplicate `--help` here; call `yolf <cmd> --help` or `yolf env --json` for flags and available runtimes.

## 1. Gate: Should you even use YOLF?

Do not blindly wrap every image in tiling. Check the image geometry and runtime first:

- **Prefer plain dynamic single-pass scaling** when the runtime supports large square inputs and large-object collapse is not severe:
  - Compact thermal scenes: `SP-1280` edges fixed `640 px` YOLF on `FLIR Thermal` (`26.86` vs `26.32 AP`).
  - Foreground-heavy CCTV: `SP-1536` leads `MOT17Det` (`35.73` vs `33.76 AP`).
  - Extremely tiny objects where latency is unconstrained: `SP-2560` leads `AI-TOD v2` (`3.40` vs `2.55 AP`, at `3.1×` YOLF's latency).
  - Frame long side `<= ~2×` detector input with clearly visible objects: plain inference is cheaper.
- **Use YOLF** when:
  - Input size is fixed (e.g., `640 px` exported ONNX, OpenVINO, or TensorRT graphs).
  - Scenes mix large foreground objects and tiny distant targets (`VisDrone-val` single-pass scaling `640 → 2560 px` drops `AP_L` by `−6.54`, whereas YOLF preserves `63.26 AP_L` and reaches `26.00 AP`).
  - Uniform slicing (SAHI) cuts foreground targets at tile seams or wastes compute on empty background.

## 2. Non-obvious traps (check these first)

1. **`paper_campaign` / `benchmark` presets flood production apps.** They set `confidence=0.01` and `max_det=500`. Use `default` (`confidence=0.25`, `max_targets=6`) or `fast` for real inference.
2. **`base_pass_conf` silently kills zoom recall.** Stage 1 discovery (`base_pass_conf=0.05` default) seeds zoom windows even for priors below the final `confidence` threshold. Raising `base_pass_conf` too high prevents zoom crops from ever firing on faint distant targets.
3. **Confusing `iou_threshold` with `global_nms_threshold`.** `iou_threshold` controls per-patch detector NMS inside a single crop; duplicate or suppressed boxes across overlapping tiles are controlled by `global_nms_threshold` (and `gnms_mode`).
4. **Calling `detect(...)` inside a loop reloads the model every image.** Instantiate `YOLF`, `YOLFA`, or `YOLFS` once and call `.predict(...)` across the batch.
5. **Runtime mismatches.** OpenVINO (`--device intel:cpu` / `intel:gpu`) is Ultralytics-only; Torchvision and Hugging Face adapters fail on OpenVINO and must use CPU/CUDA/MPS/XPU/DirectML. Never guess CUDA/ROCm/XPU wheels — inspect `yolf env --json` first and retry `--device cpu` before blaming the model.
6. **Passing API keys via `--api-key` exposes them in process lists.** Always export `YOLF_SERVER_API_KEY` in the environment instead of passing `--api-key` on shared hosts.
7. **Detection count is not AP.** Never report higher `total_detections` as better accuracy without labeled evaluation, and never compare runs with different `confidence`, `grid_size`, or `max_det`.

## 3. Diagnostic playbooks

### Playbook A — Triage a new scene or dataset
1. Run `yolf env --json` to confirm the active device and installed backends.
2. Smoke-test one image with `--json --quiet` and inspect `telemetry.small_object_ratio` (`<32² px` fraction), `tiles_evaluated`, and `zoom_crops`.
3. Pick the variant:
   - `base` (`YOLF`): mixed scales (default starting point).
   - `a` (`YOLFA`): crowded scenes prioritizing small targets; skips redundant residual grid cells covered by zooms (on `VisDrone-val`, `~10.4%` lower T4 latency than `base` within `0.01 AP`).
   - `s` (`YOLFS`): dense aerial/satellite/maritime small-object domains (skips global discovery pass, starts from native-resolution grid).

### Playbook B — Hit a latency or VRAM budget
Tune **one knob at a time**, re-measuring `telemetry.latency_ms` on identical hardware and settings:
1. Cut zoom budget first: `--max-targets 4` captures `95.3%` of full `K=8` zoom gains on `VisDrone-val` (`26.10` vs `26.23 AP`, `9.52` passes/img).
2. Try `--no-zoom` (`K=0`): on `VisDrone-val`, Stage 2 alone uses fewer passes than `SAHI-NMS` (`6.12` vs `6.19`) while still beating it (`23.46` vs `21.64 AP`).
3. Use `--preset fast` for interactive CPU checks (not for benchmark claims).
4. Export to ONNX/OpenVINO if CPU-bound with an Ultralytics checkpoint; lower `grid_size` or use a smaller checkpoint if CUDA OOMs.

### Playbook C — Fix bad detections
- **0 detections:** Verify model path, class names, image readability, and `confidence` before touching tiling.
- **Missed tiny distant objects:** Verify `zoom_crops > 0` in `--json` telemetry. If `0`, lower `base_pass_conf` or switch to `variant="a"` / `"s"`. If `> 0`, increase `max_targets` or lower `confidence`.
- **Bisected / duplicate foreground boxes across seams:** Check `grid_edge_drop`, `base_trust_px`, and `global_nms_threshold` (do not just raise `iou_threshold`).
- **JSON parse failure in scripts:** Always pass `--json --quiet` so backend progress output stays on stderr.

## 4. Verification & reporting contract

Before declaring a run successful, verify:
- `yolf env --json` parses and confirms the chosen device is available.
- Inference exits `0`, `--json` stdout parses as one JSON object, and any `--output` artifact exists and is non-empty.
- Report exact **checkpoint, variant, device/backend/provider, image, command, `total_detections`, `latency_ms`, `tiles_evaluated`, `zoom_crops`**, and explicitly note any CPU fallback, preview runtime, or lack of ground-truth AP evaluation.

## 5. Boundaries

- Never invent or silently download a checkpoint (`--model` is required).
- Ask before installing CUDA/ROCm/XPU PyTorch, downloading multi-GB weights, binding `yolf serve` to `0.0.0.0`, or running `yolf update --yes`.
- Do not use this skill for YOLO training/fine-tuning or plain non-YOLF inference.
- Keep user images local; redact secrets and absolute local paths in shared reports.

## References

- Docs & Benchmarks: https://auraflaa.github.io/yolf/ · https://auraflaa.github.io/yolf/benchmarks/
- YOLF vs. SAHI: https://auraflaa.github.io/yolf/guide/yolf-vs-sahi/
- Runtime Support & Errors: https://auraflaa.github.io/yolf/guide/backend-validation/ · https://auraflaa.github.io/yolf/errors/
- Preprint: https://arxiv.org/abs/2612.08125
