# YOLF Documentation

Welcome to the **YOLF (You Look Only Focused)** documentation.

YOLF is an adaptive inference framework designed for small-object detection in high-resolution images. It wraps standard, off-the-shelf detectors (like YOLOv8) and focuses inference passes dynamically on regions where objects need higher resolution, without requiring model retraining.

---

## Quick Navigation

- **Getting Started**
  - [Installation Guide](installation.md) — How to install YOLF and configure hardware acceleration.
  - [5-Minute Quickstart](quickstart.md) — Fast walkthrough covering all three execution modalities.
  - [CLI Reference](cli.md) — Command-line interface usage, flags, and exit codes.
  - [Cheatsheet](cheatsheet.md) — Common code snippets and parameter lookup table.
- **User Guide**
  - [System Architecture](architecture.md) - How the adaptive tiling and consensus pipeline works.
  - [Small-Object Preset (YOLF-S)](yolf_s_spec.md) - Guide for drone, aerial, and satellite imagery.
  - [Reproducible Benchmarks](benchmarking.md) - Provenance, deterministic sampling, and the result ledger.
  - [Hardware Acceleration](guide/hardware.md) - Running on NVIDIA CUDA, Apple MPS, and CPU.
  - [Error Handling & Troubleshooting](errors.md) — Exception hierarchy, problem details, and debugging.
- **Reference**
  - [Python API Reference](api.md) — Comprehensive SDK reference for classes and methods.
  - [FAQ](faq.md) — Frequently asked questions.
  - [Troubleshooting Guide](troubleshooting.md) — Solutions to common issues.
  - [Terminology & Glossary](glossary.md) — Definitions of terms used across YOLF.

---

## The Three Pipeline Presets

| Preset | Python Class | Best Suited For |
|---|---|---|
| **Base YOLF** | `yolf.YOLF` | Standard balanced pipeline for general multi-scale imagery where small and large objects coexist. |
| **YOLF-A** | `yolf.YOLFA` | Aggressive refinement pipeline prioritizing high-density clusters and crowded scenes. |
| **YOLF-S** | `yolf.YOLFS` | Specialized small-object preset for drone, aerial, and satellite surveillance. |

---

## Three Ways to Deploy

1. **Python Library / Framework**: Use directly in your Python code like SAHI or Synapse (`import yolf`).
2. **Containerized Docker Server**: Deploy as a microservice with local model checkpoints attached via volume mounts.
3. **Standalone Host Service**: Run directly on your workstation or VM via the unified CLI (`yolf serve`).
