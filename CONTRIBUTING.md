# Contributing to YOLF

Thank you for your interest in contributing to **YOLF (You Only Look Focused)**! YOLF is an open-source, training-free adaptive inference framework for small-object detection on high-resolution imagery.

We welcome contributions of all types: bug fixes, performance optimizations, support for new hardware accelerators and model frameworks, documentation improvements, and algorithmic refinements.

Please take a moment to review this document before submitting your contribution.

---

## Code of Conduct

All contributors and maintainers are expected to adhere to our [Code of Conduct](CODE_OF_CONDUCT.md). We are committed to providing a friendly, safe, and welcoming environment for everyone.

---

## Getting Started

### 1. Prerequisites

- Python 3.9 to 3.13
- Git
- PyTorch >= 2.0.0
- An environment with appropriate GPU drivers if testing hardware acceleration (CUDA, Apple Silicon MPS, Intel XPU/OpenVINO)

### 2. Fork and Clone

```bash
# Fork repository on GitHub, then clone your fork:
git clone https://github.com/<your-username>/yolf.git
cd yolf

# Add upstream remote
git remote add upstream https://github.com/auraflaa/yolf.git
git fetch upstream
```

### 3. Create a Virtual Environment

```bash
# Using venv (recommended)
python -m venv .venv

# Activate on Linux / macOS:
source .venv/bin/activate

# Activate on Windows (PowerShell):
.venv\Scripts\Activate.ps1

# Activate on Windows (Command Prompt):
.venv\Scripts\activate.bat
```

### 4. Install in Editable Mode with Development Dependencies

```bash
pip install --upgrade pip
pip install -e ".[dev,docs]"
```

Verify your installation and local hardware acceleration:
```bash
yolf env
```

---

## Development Workflow

### Branching Convention

`dev` is the integration branch. Create a descriptive topic branch off the
latest `dev`, open pull requests against `dev`, and let maintainers promote
tested changes to `main`.

```bash
git checkout dev
git pull upstream dev
git checkout -b <type>/<short-description>
```

`main` is the stable branch and only receives tested merges from `dev`.

Common branch prefixes:
- `fix/` — Bug fixes (e.g. `fix/torchvision-score-precision`)
- `feat/` — New features or model adapters (e.g. `feat/generic-pytorch-adapter`)
- `perf/` — Latency or throughput optimizations (e.g. `perf/batched-tile-inference`)
- `docs/` — Documentation improvements or typo fixes (e.g. `docs/api-examples`)
- `refactor/` — Code refactoring without behavioral changes

### Commit Guidelines

We encourage clear, atomic commit messages following the [Conventional Commits](https://www.conventionalcommits.org/) convention:

```
<type>(<scope>): <short description in imperative mood>

[optional body explaining motivation and context]

[optional footer referencing issues, e.g. Fixes #42]
```

Examples:
- `feat(models): add TorchvisionDetectionAdapter for Faster R-CNN and RetinaNet`
- `fix(server): resolve duplicate variant keyword argument on launch`
- `docs(api): document universal output normalizer schema`
- `test(server): add unit tests for multipart and raw binary image uploads`

---

## Coding Standards & Style

1. **PEP 8 Compliance**: Follow standard Python conventions. Keep code readable, modular, and clean.
2. **Type Annotations**: Use Python standard type hints (`typing.List`, `Dict`, `Optional`, `Union`, `Tuple`, `Callable`).
3. **Docstrings & Comments**: Add descriptive docstrings (Google or Sphinx style) to all public classes, functions, and methods.
4. **Structured Logging**: Use the framework's centralized logger (`from yolf.common.logger import get_logger`) rather than `print()` statements. Use standard log levels: `DEBUG`, `INFO`, `WARNING`, `ERROR`.
5. **Robust Error Handling**: Domain exceptions should inherit from `YOLFError` (see `src/yolf/errors.py`), providing an explicit error code, detailed context, and actionable remediation advice.
6. **Task Validation**: If introducing or modifying model adapters, ensure non-detection models (e.g. image classifiers, segmenters) are validated upfront with prominent logging and a clean `ConfigurationError`.
7. **Privacy & Integrity**:
   - **No proprietary formulas or internal research notes**: The public repository and documentation serve as developer guides. Do not commit code-level novelty formulas, internal research transcripts, or proprietary ablation notes.
   - **No falsified benchmarks**: Any performance or latency numbers presented must be reproducible, substantiated, and verified against genuine test sets.

---

## Running the Test Suite

Before opening a pull request, run the test suite locally to verify that all tests pass:

```bash
# Full suite
python -m pytest -q

# One layer: unit, integration, system, or contract
python -m pytest -q tests/unit
python -m pytest -q tests/integration
python -m pytest -q tests/system
python -m pytest -q tests/contract

# One module
python -m pytest -q tests/integration/test_server.py
```

### Adding New Tests

Every new feature, bug fix, or model adapter must be accompanied by tests in the
layer that matches its scope. See [`tests/README.md`](tests/README.md) for the
layer definitions:
- Unit tests cover pure helpers such as geometry, fusion, adapters, and weights.
- Integration tests cover the public API, CLI, REST server, and error reporting.
- System tests cover end-to-end Base, A, and S pipeline behavior.
- Contract tests cover packaging, Docker, compatibility claims, and release tools.

Test adapters with mock modules and varying output structures, test error
conditions with actionable messages, and use Flask's test client
(`app.test_client()`) for endpoints.

---

## Documentation Standards

Our documentation is powered by **MkDocs Material**:

```bash
# Start local live-reload documentation server
mkdocs serve
```
Open `http://127.0.0.1:8000` in your browser.

### Verifying Documentation Builds Cleanly

Before submitting documentation changes, run strict validation:

```bash
mkdocs build --strict
```

The build must pass with **0 errors and 0 warnings**.

---

## Submitting a Pull Request

1. **Push your branch** to your fork:
   ```bash
   git push origin <type>/<short-description>
   ```
2. **Open a Pull Request** against `upstream/dev` on GitHub. Do not target
   `main` directly; maintainers merge `dev` into `main` after testing.
3. **Complete the PR Template**: Fill out each section of the Pull Request template:
   - Clear summary of the problem and your solution.
   - Checklist confirming tests have been run.
   - Any public API changes or backward-incompatible modifications.
4. **Respond to Review Feedback**: Maintainers will review your PR. Be prepared to discuss implementation details and apply requested changes.

### Pre-Submission Checklist

- [ ] All tests pass locally (`python -m pytest -q`).
- [ ] Documentation builds with zero errors or warnings (`mkdocs build --strict`).
- [ ] No binary weight files (`*.pt`, `*.onnx`, `*.engine`) or large media files committed.
- [ ] No machine-specific paths, credentials, or sensitive tokens.
- [ ] PR description is clear and links to any related GitHub issues.

---

## Release Process (Maintainers)

Releases are published to PyPI automatically through GitHub Actions ([`.github/workflows/release.yml`](.github/workflows/release.yml)) using [PyPA Trusted Publishing (OIDC)](https://docs.pypi.org/trusted-publishers/):

1. **Tag Release**: The Git tag is the single source of truth for the package
   and Docker image version. Do not edit version files by hand; see
   [`docs-src/releasing.md`](docs-src/releasing.md).
   ```bash
   git tag -a v0.0.1 -m "YOLF 0.0.1"
   git push origin v0.0.1
   ```
3. **Automated Release Pipeline**:
   - Executes the complete unit test suite.
   - Builds source distribution (`.tar.gz`) and universal wheel (`.whl`).
   - Runs strict metadata validation (`twine check --strict dist/*`).
   - Installs built wheel in an isolated environment and executes smoke tests (`yolf --version`, `yolf env`, `yolf docs`).
   - Computes cryptographic SHA256 checksums (`SHA256SUMS.txt`).
   - Publishes distributions to PyPI via Trusted Publishing OIDC.
   - Attaches `.whl`, `.tar.gz`, and `SHA256SUMS.txt` to the GitHub Release.
4. **Manual & Staging Dispatches**:
   - Maintainers can manually trigger releases via `workflow_dispatch` on GitHub Actions, selecting `pypi` or `testpypi`.
   - Supports `dry_run: true` to test the full build, validation, and smoke tests without publishing.

---

## Reporting Issues

- **Bug Reports**: Use our [Bug Report Template](.github/ISSUE_TEMPLATE/bug_report.yml) and include output from `yolf env`, a minimal reproduction snippet, and full logs.
- **Feature Requests**: Use our [Feature Request Template](.github/ISSUE_TEMPLATE/feature_request.yml) describing the problem, proposed API, and alternatives.
- **Security Vulnerabilities**: Report security issues privately according to our [Security Policy](SECURITY.md). Do **not** open public issues for security concerns.

Thank you for contributing to YOLF!
