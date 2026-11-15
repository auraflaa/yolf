---
title: Repository guide
description: "A guide to the YOLF repository: Python package, CLI, REST server, Docker images, documentation, benchmarks, tests, and detector adaptation."
---

<p align="center">
  <img src="assets/logo-wordmark.svg#only-light" alt="YOLF - You Only Look Focused" width="100%" style="max-width:460px">
  <img src="assets/logo-wordmark-dark.svg#only-dark" alt="YOLF - You Only Look Focused" width="100%" style="max-width:460px">
</p>

<h1 align="center">A focused inference layer for high-resolution imagery.</h1>

<p align="center"><b>Keep the detector. Change where it looks.</b></p>

<p align="center">
  <img src="assets/yolf-banner.jpg" alt="YOLF detections on a VisDrone street scene" width="100%" style="max-width:900px">
</p>

<p align="center"><sub>YOLF on high-resolution imagery. Source: <a href="https://github.com/VisDrone/VisDrone-Dataset">VisDrone dataset</a>; consult its terms before redistribution. <a href="assets/ATTRIBUTION.txt">Media attribution</a>.</sub></p>

YOLF is a training-free inference layer for frozen object detectors. It keeps
the detector and its learned weights, and changes where that detector is
applied so high-resolution imagery remains workable. The repository ships the
Python package, CLI, REST server, Docker images, documentation, tests,
benchmarks, and the tooling used to build the published media.

## Start here

<div class="grid cards" markdown>

- **Use the Python package**

    Install the detector stack, run inference from Python, and export the
    results your application already uses.

    [Installation](installation.md) · [Quickstart](quickstart.md) · [API](api.md)

- **Run the REST server**

    Start a standalone inference service with health, info, metrics, and
    prediction endpoints.

    [CLI: serve](cli.md) · [Server API](api.md#http-rest-server-api-precedence-hierarchy)

- **Deploy with Docker**

    Pull the verified CPU image, or build the CUDA/ROCm variant from the
    included Dockerfiles and Compose file. CUDA and ROCm are under review and
    testing.

    [Docker guide](quickstart.md#3-modality-2-containerized-docker-server-volume-weights) · [Installation](installation.md)

- **Work on the source**

    Browse the package layout, run the test suite, reproduce benchmarks, or
    adapt the detector layer.

    [Contributing](contributing.md) · [Adapting detectors](guide/adapting-detectors.md)

</div>

## Repository map

| Path | What lives there |
|---|---|
| `src/yolf/` | Core package: public Python API, CLI, configuration, server, device selection, base pipeline, and shared fusion utilities. |
| `src/yolf_a/` | Aggressive refinement package and configuration. |
| `src/yolf_s/` | Static-first package and configuration for small-object domains. |
| `tests/` | Unit and integration tests for the package surface, pipelines, adapters, server, and configuration. |
| `benchmarks/` | Benchmark runner, protocol files, plugins, and result tooling. |
| `docker/` | CPU, CUDA, and ROCm Dockerfiles plus the Compose file and WSGI entry point. |
| `docs-src/` | MkDocs source: guides, API reference, hardware notes, and media assets. |
| `docs/` | Generated static GitHub Pages site served from the `/docs` folder. |
| `scripts/media/` | Developer tooling for the banner, demo GIF, and stored detection captures. |
| `.github/` | CI and release workflows, issue forms, and the PR template. |

## Run it

!!! note "Accelerator status"
    Only CPU and OpenVINO CPU are verified. The CUDA/ROCm/MPS/XPU examples are
    under review and testing; use `device="cpu"` or `device="intel:cpu"` for a
    verified path. If you run one, please open a
    [Backend Validation Report](https://github.com/auraflaa/yolf/issues/new?template=backend_validation.yml).

=== "Python package"

    ```bash
    pip install "yolf[detect]"
    ```

    ```python
    from yolf import YOLF

    # "yolov8x.pt" is an example checkpoint; use any supported detector.
    detector = YOLF(model="yolov8x.pt", device="cpu")
    result = detector.predict("high_resolution_image.jpg")
    result.save("annotated.jpg")
    ```

    The core package is import-light. `[detect]` adds the detector stack;
    `[server]` adds Flask/gunicorn, so pair it with `[detect]` to run the REST
    service; `[docs]` and `[dev]` add documentation and development tooling.

=== "CLI"

    ```bash
    yolf predict image.jpg --output annotated.jpg
    yolf predict image.jpg --json
    yolf serve --host 0.0.0.0 --port 8000
    yolf env
    ```

    Use `yolf help` for the layered command reference, and `yolf docs` to open
    the documentation or a specific topic.

=== "REST server"

    ```bash
    pip install "yolf[detect,server]"
    yolf serve --host 0.0.0.0 --port 8000 --device cpu
    ```

    The server exposes a small operational surface for inference, health,
    runtime information, and metrics. Server startup arguments provide
    deployment defaults; request payloads can override the relevant inference
    parameters. See the [server guide](api.md#http-rest-server-api-precedence-hierarchy)
    for authentication, input modes, and security controls.

=== "Docker"

    ```bash
    # CPU (verified)
    docker pull auraflaa/yolf:cpu
    docker run -d -p 5000:5000 -v /path/to/weights:/app/weights \
      -e YOLF_MODEL=yolov8x.pt -e YOLF_DEVICE=cpu \
      --name yolf auraflaa/yolf:cpu

    # CUDA (under review and testing)
    docker pull auraflaa/yolf:gpu
    docker run -d --gpus all -p 5000:5000 -v /path/to/weights:/app/weights \
      -e YOLF_MODEL=yolov8x.pt -e YOLF_DEVICE=cuda \
      --name yolf-gpu auraflaa/yolf:gpu
    ```

    The CPU image is verified; the CUDA image is under review and testing. The
    repository also contains `docker/Dockerfile.rocm` and
    `docker/docker-compose.yml` for AMD deployments, also under review and
    testing. Mount a weights directory to keep checkpoints outside the
    container and set the server API key when the service is exposed beyond
    localhost.

=== "From source"

    ```bash
    git clone https://github.com/auraflaa/yolf.git
    cd yolf
    pip install -e ".[detect,server,dev]"
    python -m pytest tests benchmarks/tests -q
    ```

    Run `mkdocs serve` for the documentation site, or `mkdocs build --strict`
    before submitting documentation changes.

## Package and deployment surfaces

| Surface | Purpose |
|---|---|
| **Python package** | Import `YOLF`, `YOLFA`, `YOLFS`, or the one-line `detect` helper. Works with local files, NumPy arrays, and PIL images. |
| **CLI** | Run predictions, launch the server, inspect devices, and open documentation from one entry point. |
| **REST server** | Serve predictions over HTTP with startup configuration, request overrides, authentication, rate limits, and input controls. |
| **Docker** | Pull the verified CPU image, or build the CUDA/ROCm images from the repository; CUDA and ROCm are under review and testing. |
| **Docs site** | MkDocs Material pages for installation, API, CLI, hardware, deployment, benchmarks, errors, and detector adaptation. |
| **Benchmarks** | Protocol-driven evaluation harness and result ledger for reproducible comparisons. |

## Direction and approach

YOLF is built around a small set of responsibilities:

- **Frozen detector, new context.** The detector remains the source of object
  predictions; YOLF controls the context and resolution at which it is asked.
- **Adaptive focus.** Dense, uncertain, or small-object regions receive more
  attention than uniform background.
- **Coverage as a safety net.** A coarse pass keeps the whole image accounted
  for, so adaptive focus does not become blind spot generation.
- **Global reconciliation.** Predictions from multiple views are reconciled in
  one global step rather than trusted tile-by-tile.
- **Adapter boundary.** Model loading, local decode, and local suppression stay
  behind an adapter boundary. YOLF's orchestration, coverage, and global fusion
  remain detector-independent.

For the detailed pipeline, see [How YOLF works](architecture.md). For detector
integration, see [Adapting YOLF to a detector](guide/adapting-detectors.md).

## Documentation map

<div class="grid cards" markdown>

- **Getting started**

    Installation, first prediction, CLI, and the quickstart paths for Python,
    server, and Docker.

    [Installation](installation.md) · [Quickstart](quickstart.md) · [CLI](cli.md)

- **User guide**

    The pipeline overview, operating profiles, hardware support, and
    detector-adaptation guide.

    [Architecture](architecture.md) · [Hardware](guide/hardware.md) · [Adapting detectors](guide/adapting-detectors.md)

- **Reference**

    API classes, configuration precedence, hyperparameters, error codes, and
    troubleshooting.

    [API](api.md) · [Cheat sheet](cheatsheet.md) · [Errors](errors.md)

- **Project**

    Contribution workflow, release process, security policy, and the dev/main
    branch model.

    [Contributing](contributing.md) · [Releasing](releasing.md) · [Security](security.md)

</div>

## Contributing

Development happens on `dev`. Open pull requests against `dev`; maintainers
promote tested changes to `main`. See [Contributing](contributing.md) for the
full workflow, coding standards, and test requirements.

---

<sub>YOLF is released under the Apache-2.0 License. Media attribution lives in <a href="assets/ATTRIBUTION.txt">docs-src/assets/ATTRIBUTION.txt</a>.</sub>
