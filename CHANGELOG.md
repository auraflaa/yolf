# Changelog

All notable changes to YOLF are documented in this file.

## [1.0.7] - 2026-12-15

### Added
- **Ecosystem Model Adapters:** Added adapters for **RF-DETR**, **Roboflow Inference**, **MMDetection**, and **Detectron2** with `predict_batch` support and edge-case fixes.
- **Edge & Embedded Runtimes:** Added **LiteRT / TFLite**, **NCNN**, and header-only C **micro-YOLF** (`embedded/yolf_micro.h`) support.
- **Guides & Citation:** Added the **YOLF vs. SAHI** guide (`docs-src/guide/yolf-vs-sahi.md`) and `arXiv:2612.08125` citation/badges across `README.md`, `CITATION.cff`, and notebooks.

### Fixed & Improved
- Fixed TFLite score-scaling bug, NCNN return checks, `api.py` `None` guard, and improved adapter error handling and CLI diagnostics.
- Synced `README.md`, `docs-src/`, `llms.txt`, and `SKILL.md` with all new adapters and edge runtimes; restored left-sidebar docs navigation and added BreadcrumbList JSON-LD and search verification metadata.

## [1.0.6] - 2026-12-09

### Documentation & Ecosystem
- Added distinct semantic brand-colored badges and **Open in Kaggle** / **Open in Colab** quickstart badges to `README.md`, `docs-src/index.md`, and `pyproject.toml` (`[project.urls]`).
- Added an **Interactive Notebooks** quickstart table in `README.md` linking all 4 Kaggle and Google Colab notebooks.
- Fixed Kaggle notebook badge layout by wrapping badges in a borderless 1-row HTML table so Kaggle does not stack them vertically.
- Added an **Ecosystem-wide release checklist** to `docs-src/releasing.md` covering GitHub, PyPI, GitHub Pages, Docker Hub, GHCR, and Kaggle/Colab notebooks.

## [1.0.5] - 2026-12-08

### Security & Reliability
- Blocked non-global and CGNAT (`100.64.0.0/10`) / IPv4-mapped SSRF targets in `image_loader.py`, added pre-decode Pillow decompression-bomb checks, and closed socket/TLS descriptors on all error paths.
- Fixed `/metrics` unbounded path cardinality (`<unmatched>` sentinel), capped `SlidingWindowRateLimiter` key growth, and fixed `max_upload_bytes=0` handling in `server.py`.
- Fixed `verify_checkpoint_checksum` manifest hash lookup on `.tmp` downloads and switched to atomic `os.replace()` in `weights.py` and `updater.py`.
- Fixed `detector.predict(..., retain_source_image=...)`, `YOLFS(..., enable_zoom=False)`, `yolf update --check --force`, `openvino` NPU backend routing, and `ONNXRuntimeAdapter` per-call `max_det`.

### Packaging, CI & Docs
- Added `MANIFEST.in` pruning non-package repository assets (shrinking sdist from 5.52 MB to ~290 KB), removed unused `requests` from core dependencies, and added `opencv-python-headless`/`Pillow` to `yolf[server]`.
- Fixed `release.yml` `wheel-check`, `SHA256SUMS.txt` artifact separation, and multi-arch CPU QEMU/annotations; scoped `docs.yml` permissions.
- Enabled Mermaid diagram rendering in `mkdocs.yml` and verified the full 358-test suite plus live Docker E2E server checks.

## [1.0.4] - 2026-12-08

### Added
- Interactive Kaggle and Google Colab notebook suite under [`notebooks/`](notebooks/README.md) (`yolf_quickstart.ipynb`, `high_res_detection_analysis.ipynb`, `yolf_production_guide.ipynb`, `yolf_cpu_edge_guide.ipynb`).
- Automated `python scripts/release.py bump <version>` helper to keep metadata, Dockerfiles, and docs synchronized.
- Repository structure map in `README.md`.

### Fixed
- Converted relative links in `README.md` to absolute GitHub URLs for PyPI rendering.
- Updated `CONTRIBUTING.md`, source file headers, and JSON-LD metadata to Apache License 2.0.
- Cleaned up unused imports across `src/` and `scripts/media/`.

## [1.0.3] - 2026-12-07

### Changed
- Switched project license from PolyForm Noncommercial 1.0.0 to **Apache License 2.0**.
- Clarified statistical bootstrap notation (`P(ΔAP > 0) = 1.000` over 1,000 resamples) in `README.md` and benchmark docs.
- Published `1.0.3` / `latest` CPU container images to Docker Hub (`priyangshuxmukherjee/yolf`) and GHCR (`ghcr.io/auraflaa/yolf`).

## [1.0.1] - 2026-11-29

### Changed
- Streamlined CI workflows and Docker release tagging (`latest` + versioned tags).
- Updated documentation landing pages and PyPI project links.

## [1.0.0] - 2026-11-29

### Added
- Initial public PyPI release (`pip install yolf` / `pip install "yolf[detect,server]"`).
- Python API (`YOLF`, `YOLFA`, `YOLFS`, `detect`), CLI (`yolf predict`, `yolf serve`, `yolf env`, `yolf update`), and Flask/Gunicorn REST server.
- Multi-runtime support across PyTorch (CPU, CUDA, MPS, XPU), ONNX Runtime, OpenVINO, and TensorRT.
