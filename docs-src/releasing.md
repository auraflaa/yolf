---
title: "Releasing and versioning"
description: "Manual, on-demand YOLF package and Docker releases from a v* tag, setuptools-scm versioning, PyPI trusted publishing, Docker Hub secrets, and GitHub Pages documentation deployment."
---

# Releasing YOLF

YOLF uses a single version source: the Git release tag. The same resolved
version is attached to the Python package, the GitHub release, and (when Docker
publication is enabled) the Docker Hub image, so
`pip install yolf==X.Y.Z` and `docker pull <image>:X.Y.Z` always refer to the
same code.

The first public release is **`v0.1.0`**.

Releases are **manual and on demand**. Nothing publishes from commits, pushes,
or pull requests. A maintainer explicitly runs the **Release** workflow from a
`v*` tag and chooses package, Docker, or both. The workflow defaults to a dry
run.

## How the version is resolved

The build uses [setuptools-scm](https://setuptools-scm.readthedocs.io/) with
`fallback_version = "0.1.0"`:

| Git state | Package version |
|---|---|
| Commit tagged `v0.1.0` | `0.1.0` |
| Commit after `v0.1.0` | `0.1.1.devN` |
| Source archive or Docker build with no `.git` | `0.1.0` fallback (overridden by the release workflow) |

Local version segments such as `+g<hash>` are disabled so PyPI accepts every
build. `src/yolf/_version.py` is only a fallback for an unbuilt source tree;
built distributions contain the generated `src/yolf/_version_scm.py`.

Check the version locally:

```bash
python -m setuptools_scm
python -c "import yolf; print(yolf.__version__)"
```

## Cut a release

The helper validates the working tree, branch, and tag before creating it:

```bash
python scripts/release.py status
python scripts/release.py check 0.1.0
python scripts/release.py tag 0.1.0 --push
```

The tag identifies the source; it does not publish by itself. After the tag
exists, run the Release workflow on demand from that tag:

```bash
gh workflow run Release --ref v0.1.0 \
  -f pypi_target=pypi \
  -f publish_docker=false \
  -f dry_run=false
```

The equivalent manual tag steps are:

```bash
git switch main
git pull
git tag -a v0.1.0 -m "YOLF 0.1.0"
git push origin v0.1.0
```

The [Release workflow](https://github.com/auraflaa/yolf/blob/main/.github/workflows/release.yml)
runs on demand and is independent of the CI test workflow:

- **build** — resolves the version from the tag, rejects a tag/version
  mismatch, builds the sdist and wheel, runs `twine check --strict`, and
  installs the wheel and sdist into clean environments.
- **publish-pypi** — publishes to PyPI with Trusted Publishing (OIDC) when
  `pypi_target` is `pypi` or `testpypi`. No API token is stored in the
  repository.
- **publish-docker-cpu** — builds `docker/Dockerfile.cpu` with
  `YOLF_BUILD_VERSION` set to the resolved version and pushes the CPU tags.
- **publish-docker-gpu** — builds `docker/Dockerfile.gpu` with the same version
  and pushes the CUDA tags. The job asserts that CUDA is present and the server
  imports; that is a build check, not a hardware smoke test.
- **publish-docker-preview** — builds `docker/Dockerfile.rocm`,
  `docker/Dockerfile.openvino`, and `docker/Dockerfile.xpu` in parallel and
  pushes their runtime tags. These runtimes remain **in preview** until a
  published image passes a hardware runtime check.
- **github-release** — attaches the built distributions to the GitHub Release
  when at least one publication job succeeds.

Package and Docker are independent: `pypi_target` controls the package and
`publish_docker` controls the container images. The build job runs for either
choice, and one publication failing does not block the other's job from
running. Production PyPI and Docker runs require a `v*` tag; TestPyPI and
dry runs may use a branch.

## Manual release choices

**Actions → Release → Run workflow** exposes:

| Input | Default | Meaning |
|---|---|---|
| `pypi_target` | `none` | `none`, `pypi`, or `testpypi` |
| `publish_docker` | `false` | Publish all Docker Hub images from a `v*` tag |
| `dry_run` | `true` | Build, verify, and install without publishing |

Common combinations:

| Goal | `pypi_target` | `publish_docker` | `dry_run` |
|---|---|---|---|
| Validate only | `none` | `false` | `true` |
| PyPI only | `pypi` | `false` | `false` |
| PyPI + Docker | `pypi` | `true` | `false` |
| Docker only | `none` | `true` | `false` |
| TestPyPI | `testpypi` | `false` | `false` |
| TestPyPI + Docker | `testpypi` | `true` | `false` |

Run manual publication jobs from the `v*` tag, not from a feature branch. The
`release` environment can require reviewer approval before Docker and GitHub
Release publication.

```bash
# Package only
gh workflow run Release --ref v0.1.0 \
  -f pypi_target=pypi -f publish_docker=false -f dry_run=false

# Docker only
gh workflow run Release --ref v0.1.0 \
  -f pypi_target=none -f publish_docker=true -f dry_run=false

# Both
gh workflow run Release --ref v0.1.0 \
  -f pypi_target=pypi -f publish_docker=true -f dry_run=false
```

There is no tag-push trigger and no `PUBLISH_DOCKER` repository variable. Both
publication choices are made in the manual workflow dispatch.

## Docker Hub tags

CPU and OpenVINO CPU images are supported. CUDA, ROCm, OpenVINO GPU, and
Intel XPU images are published for evaluation and remain **in preview**.

| Tag | Runtime | Status | Meaning |
|---|---|---|---|
| `<image>:0.1.0` | CPU | Supported | Immutable CPU release tag (use this in production) |
| `<image>:latest` | CPU | Supported | Most recent CPU release |
| `<image>:cpu` | CPU | Supported | Most recent CPU release |
| `<image>:cpu-0.1.0` | CPU | Supported | Immutable CPU release tag |
| `<image>:gpu`, `<image>:cuda` | CUDA | Preview | Moving CUDA tags |
| `<image>:gpu-0.1.0`, `<image>:cuda-0.1.0` | CUDA | Preview | Immutable CUDA tags |
| `<image>:rocm` | AMD ROCm | Preview | Moving ROCm tag |
| `<image>:rocm-0.1.0` | AMD ROCm | Preview | Immutable ROCm tag |
| `<image>:openvino` | Intel OpenVINO | Preview | Moving OpenVINO tag |
| `<image>:openvino-0.1.0` | Intel OpenVINO | Preview | Immutable OpenVINO tag |
| `<image>:xpu` | Intel XPU | Preview | Moving XPU tag |
| `<image>:xpu-0.1.0` | Intel XPU | Preview | Immutable XPU tag |

The image name defaults to `priyangshuxmukherjee/yolf`. Set the `DOCKERHUB_IMAGE`
repository variable to use another namespace, for example
`my-org/yolf`. It must include a namespace (`<account>/<repository>`).

Docker publication is a manual choice. Set `publish_docker: true` in the
Release workflow when you want the images; leave it false for a package-only
release. There is no tag-triggered default.

Each published image is build-verified after the push: the workflow pulls it
back, asserts `importlib.metadata.version("yolf")` and `yolf.__version__` equal
the release version, checks the `org.opencontainers.image.version` label, and
imports `yolf.server.create_app`. The CUDA image additionally asserts that its
PyTorch build has `torch.version.cuda` set. These checks prove the image is
intact, not that accelerator inference has been validated on real hardware.

```bash
# CPU (supported, Windows / macOS / Linux)
docker pull priyangshuxmukherjee/yolf:cpu
docker run -p 5000:5000 -e YOLF_MODEL=yolo26s.pt -v yolf_weights:/app/weights priyangshuxmukherjee/yolf:cpu

# CUDA image (preview; CUDA package runtime supported)
docker pull priyangshuxmukherjee/yolf:gpu
docker run --gpus all -p 5000:5000 -e YOLF_MODEL=yolo26s.pt -v yolf_weights:/app/weights priyangshuxmukherjee/yolf:gpu
```

All runtime images can be built from the tagged commit. Pass the same version
argument so the installed package and OCI labels stay aligned with PyPI:

```bash
docker build --build-arg YOLF_BUILD_VERSION=0.1.0 \
  -t yolf:0.1.0-cpu -f docker/Dockerfile.cpu .
docker build --build-arg YOLF_BUILD_VERSION=0.1.0 \
  -t yolf:0.1.0-gpu -f docker/Dockerfile.gpu .
docker build --build-arg YOLF_BUILD_VERSION=0.1.0 \
  -t yolf:0.1.0-rocm -f docker/Dockerfile.rocm .
docker build --build-arg YOLF_BUILD_VERSION=0.1.0 \
  -t yolf:0.1.0-openvino -f docker/Dockerfile.openvino .
docker build --build-arg YOLF_BUILD_VERSION=0.1.0 \
  -t yolf:0.1.0-xpu -f docker/Dockerfile.xpu .
```

The CUDA build can start on a CPU-only host with `-e YOLF_DEVICE=cpu`, but the
CPU image is smaller and is the correct choice there.

## Docker Hub secrets

Add these **repository secrets** (Settings → Secrets and variables → Actions):

| Secret | Value |
|---|---|
| `DOCKERHUB_USERNAME` | Docker Hub account that owns the image namespace |
| `DOCKERHUB_TOKEN` | Docker Hub access token with **Read & Write** scope |

If the publish job stops with
`Docker Hub credentials are missing`, add both secrets exactly as named above.
If it stops with `is not a namespaced Docker Hub repository`, set
`DOCKERHUB_IMAGE` to `<account>/<repository>`.

## Dry run and TestPyPI

Use **Actions → Release → Run workflow**:

- `dry_run: true` builds, verifies, and installs the distributions without
  publishing anything. It is allowed from a branch and produces a
  `X.Y.Z.devN` version.
- `pypi_target: testpypi` with `dry_run: false` publishes the package to
  TestPyPI.
- `pypi_target: none` with `publish_docker: true` publishes only the Docker
  images. This requires a `v*` tag and Docker Hub secrets.
- Docker is independent of `pypi_target`; it can run with TestPyPI, with PyPI,
  or alone.

## Release environment

Create a protected GitHub environment named `release` and add required
reviewers if releases need a human approval gate. The Docker and GitHub Release
jobs use it. PyPI uses the `pypi` / `testpypi` environment configured for
Trusted Publishing.

## Documentation deployment

Documentation is independent of package and Docker releases. The
`.github/workflows/docs.yml` workflow builds `docs-src/` with
`mkdocs build --strict` and deploys the artifact to GitHub Pages on every push
to `main` that touches `docs-src/`, `mkdocs.yml`, `overrides/`, or the workflow.
It can also be started manually with **Actions → docs → Run workflow**.

Generated `docs/` output is not committed. Configure the repository once:

1. Open **Settings → Pages**.
2. Set **Build and deployment → Source** to **GitHub Actions**.
3. Confirm the workflow has `pages: write` and `id-token: write` permissions.

If deployment fails with `Get Pages site failed`, the Pages source is still set
to a branch. Switch it to **GitHub Actions** and rerun the workflow.

## Local release validation

```bash
python -m pip install -e ".[dev]"
python scripts/release.py status
python scripts/release.py check 0.1.0
python -m setuptools_scm
python -m build
twine check --strict dist/*
```

`python scripts/release.py docker 0.1.0` builds the CPU image locally without
pushing it. Add `--runtime gpu`, `rocm`, `openvino`, or `xpu` for another
server image.

Install the resulting wheel into a clean environment and confirm that the
imported version matches the installed metadata:

```bash
python -c "from importlib.metadata import version; import yolf; \
assert yolf.__version__ == version('yolf'); print(yolf.__version__)"
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Tag vX.Y.Z resolved to A.B.C` | The tag does not match the version setuptools-scm computed. Fetch tags (`git fetch --tags`) and re-tag the correct commit. |
| Wheel version is `0.1.0` on a tag | The checkout was shallow. The workflow uses `fetch-depth: 0`; do the same in any mirror or fork. |
| `Docker Hub credentials are missing` | Add `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN`; see [Docker Hub secrets](#docker-hub-secrets). |
| Docker job skipped on a tag | Set `publish_docker: true` in the manual Release dispatch and make sure the run uses the `v*` tag ref. |
| Manual publish job skipped | Production manual runs must select a `v*` tag; `pypi_target` defaults to `none` and `dry_run` defaults to `true`. |
| Docker image reports the fallback `0.1.0` | Pass `--build-arg YOLF_BUILD_VERSION=<version>` or let the release workflow supply it. |
| PyPI rejects the version | Confirm the tag is PEP 440 (`v0.1.0`, `v0.1.1rc1`) and that no local `+` segment is present. |
| `Get Pages site failed` | Set **Settings → Pages → Build and deployment → Source** to **GitHub Actions**, then rerun the docs workflow. |
| Docs deploy is stale after a docs change | Check the `docs` workflow run for `main`; generated `docs/` is not committed and is rebuilt from `docs-src/`. |
