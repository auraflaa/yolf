---
title: "Contributing"
description: "Contribute to YOLF: development setup, test suite, code style, pull requests, and release process."
---

# Contributing to YOLF

Thank you for your interest in contributing to **YOLF (You Only Look Focused)**! YOLF is an open-source, training-free adaptive inference framework for small-object detection on high-resolution imagery.

We welcome contributions across all areas:
- New model framework adapters (e.g. Torchvision, Hugging Face, custom PyTorch models)
- Hardware acceleration backends (CUDA, Apple Silicon MPS, Intel XPU, OpenVINO)
- Pipeline latency and memory optimizations
- Documentation improvements and user guides
- Bug reports and reproduction cases

---

## Code of Conduct

All contributors and maintainers are expected to abide by our [Code of Conduct](https://github.com/auraflaa/yolf/blob/main/docs-src/code_of_conduct.md). We are committed to fostering an inclusive, welcoming, and harassment-free community.

---

## Development Setup

### 1. Prerequisites

- Python 3.9 to 3.13 (3.11+ recommended; 3.9 and 3.10 are end-of-life upstream)
- Git
- PyTorch >= 2.0.0
- GPU drivers if testing hardware acceleration (CUDA, MPS, XPU, OpenVINO)

### 2. Fork and Clone

```bash
git clone https://github.com/<your-username>/yolf.git
cd yolf
git remote add upstream https://github.com/auraflaa/yolf.git
git fetch upstream
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv

# On Linux / macOS:
source .venv/bin/activate

# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
```

### 4. Install in Editable Mode

```bash
pip install --upgrade pip
pip install -e ".[detect,server,bench,dev,docs]"
```

The detector, server, and benchmark extras are needed for the full local test
suite. Verify your local installation and detected hardware accelerator:
```bash
yolf env
```

---

## Development Workflow

### Branching Conventions

`dev` is the integration branch. Create topic branches from the latest `dev`
and open pull requests against `dev`:

```bash
git checkout dev
git pull upstream dev
git checkout -b <type>/<short-description>
```

`main` is the stable branch and only receives tested merges from `dev`.

Common prefixes:
- `fix/` — Bug fixes (e.g. `fix/torchvision-score-precision`)
- `feat/` — New features or model adapters (e.g. `feat/faster-rcnn-adapter`)
- `perf/` — Latency or throughput optimizations (e.g. `perf/batched-inference`)
- `docs/` — Documentation updates or corrections (e.g. `docs/api-guide`)
- `refactor/` — Internal code structure improvements

### Commit Messages

We follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <imperative summary>

[optional detailed description]

[optional issue reference, e.g. Closes #25]
```

---

## Coding Guidelines

1. **Clean Python & PEP 8**: Adhere to PEP 8 standards with descriptive naming.
2. **Type Hints**: Annotate public interfaces with standard `typing` annotations.
3. **Structured Logging**: Use `from yolf.common.logger import get_logger` rather than raw `print()` calls.
4. **Actionable Errors**: Domain exceptions must inherit from `YOLFError` (see `src/yolf/errors.py`; the legacy `src/yolf/common/exceptions.py` is a compatibility re-export) and include error codes, contextual dictionaries, and actionable remediation advice. Document every new failure mode in [Error Handling](errors.md) and [Troubleshooting](troubleshooting.md).
5. **Model Task Validation**: When developing model adapters, ensure non-detection models (image classifiers, segmenters, pose models) are validated upfront and rejected with clear logging.
6. **Documentation & Privacy Integrity**:
   - The public repository and docs site serve as developer guides.
   - Do **not** commit code-level novelty formulas, internal research transcripts, or private ablation notes.
   - All benchmark claims must be reproducible and genuine.

---

## Testing Requirements

Before submitting changes, ensure all unit tests pass:

```bash
# Full test suite
python -m pytest -q

# By layer
python -m pytest -q tests/unit
python -m pytest -q tests/integration
python -m pytest -q tests/system
python -m pytest -q tests/contract
```

All new features and bug fixes must include corresponding tests in the layer
that matches their scope: unit for helpers, integration for API/CLI/server
wiring, system for end-to-end pipeline behavior, and contract for packaging,
compatibility, and release checks.

---

## Documentation Verification

Documentation source lives in `docs-src/`. The built static site is written to
`docs/` and served by GitHub Pages from the `/docs` folder.

Preview documentation changes locally with live reload:

```bash
mkdocs serve
```

Validate that documentation builds strictly without errors or warnings:

```bash
mkdocs build --strict
```

The build is configured to write `docs/.nojekyll` so GitHub Pages serves the
generated files without Jekyll processing.

---

## Submitting Pull Requests

1. Push your branch to your GitHub fork:
   ```bash
   git push origin <type>/<short-description>
   ```
2. Open a Pull Request against `auraflaa/yolf:dev`. Do not target `main`
   directly; maintainers merge `dev` into `main` after testing.
3. Complete all sections of the [Pull Request Template](https://github.com/auraflaa/yolf/blob/dev/.github/pull_request_template.md).
4. Verify that CI test and lint checks pass.

---

## Maintainer Release Process

Releases are **manual and on demand**. The tag identifies the source; it does
not publish by itself. Package and Docker publication are independent choices,
and the Release workflow does not wait on the CI workflow.

1. **Tag Version**: The Git tag is the single source of truth for the package
   and Docker image version. See [Releasing & Versioning](https://github.com/auraflaa/yolf/blob/main/docs-src/releasing.md).
   ```bash
   git tag -a v0.1.0 -m "YOLF 0.1.0"
   git push origin v0.1.0
   ```
2. **Release Workflow (`release.yml`)**:
   - Builds `.tar.gz` and `.whl` distributions from the tagged commit.
   - Validates metadata with `twine check --strict`.
   - Installs the wheel and sdist in clean environments and runs the installed
     wheel test suite.
   - Publishes to PyPI/TestPyPI when `pypi_target` is selected.
   - Publishes Docker Hub images when `publish_docker: true`.
   - Attaches the wheel, source tarball, and checksums to the GitHub Release
     when a publication job succeeds.
3. **Run it on demand**:
   ```bash
   gh workflow run Release --ref v0.1.0 \
     -f pypi_target=pypi -f publish_docker=false -f dry_run=false
   ```
   CI (`tests.yml`) runs separately for stability; `dry_run: true` builds and
   validates without publishing.

