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

The first public release is **`v1.0.0`** (current release: **`v1.0.6`**).

Releases are **manual and on demand**. Nothing publishes from commits, pushes,
or pull requests. A maintainer explicitly runs the **Release** workflow from a
`v*` tag and chooses package, Docker, or both. The workflow defaults to a dry
run.

## How the version is resolved

The build uses [setuptools-scm](https://setuptools-scm.readthedocs.io/) with
`fallback_version = "1.0.6"`:

| Git state | Package version |
|---|---|
| Commit tagged `v1.0.6` | `1.0.6` |
| Commit after `v1.0.6` | `1.0.7.devN` |
| Source archive or Docker build with no `.git` | `1.0.6` fallback (overridden by the release workflow) |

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
python scripts/release.py check 1.0.6
python scripts/release.py tag 1.0.6 --push
```

The tag identifies the source; it does not publish by itself. After the tag
exists, run the Release workflow on demand from that tag:

```bash
gh workflow run Release --ref v1.0.6 \
  -f pypi_target=pypi \
  -f publish_docker=false \
  -f dry_run=false
```

The equivalent manual tag steps are:

```bash
git switch main
git pull
git tag -a v1.0.6 -m "YOLF 1.0.6"
git push origin v1.0.6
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
gh workflow run Release --ref v1.0.6 \
  -f pypi_target=pypi -f publish_docker=false -f dry_run=false

# Docker only
gh workflow run Release --ref v1.0.6 \
  -f pypi_target=none -f publish_docker=true -f dry_run=false

# Both
gh workflow run Release --ref v1.0.6 \
  -f pypi_target=pypi -f publish_docker=true -f dry_run=false
```

There is no tag-push trigger and no `PUBLISH_DOCKER` repository variable. Both
publication choices are made in the manual workflow dispatch.

## Docker Hub & GHCR tags

CPU (`linux/amd64`) is published and verified on Docker Hub (`priyangshuxmukherjee/yolf`).
Multi-arch CPU (`linux/arm64`), CUDA, ROCm, OpenVINO, Intel XPU images, and the
GitHub Container Registry (`ghcr.io/auraflaa/yolf`) mirror are configured in
`.github/workflows/release.yml` and marked **coming soon** until built and pushed via CI.

| Tag | Runtime | Status | Meaning |
|---|---|---|---|
| `<image>:latest`, `<image>:1.0.6` | CPU (`linux/amd64`) | **Live & verified** | Default CPU image (`linux/arm64` coming soon) |
| `<image>:gpu`, `<image>:gpu-<ver>` | CUDA | Coming soon (preview) | NVIDIA CUDA image |
| `<image>:rocm`, `<image>:rocm-<ver>` | AMD ROCm | Coming soon (preview) | AMD ROCm image |
| `<image>:openvino`, `<image>:openvino-<ver>` | Intel OpenVINO | Coming soon (preview) | Intel OpenVINO image |
| `<image>:xpu`, `<image>:xpu-<ver>` | Intel XPU | Coming soon (preview) | Intel XPU image |

The Docker Hub image defaults to `priyangshuxmukherjee/yolf` (override with the
`DOCKERHUB_IMAGE` repository variable). In CI, every Docker publish job also
authenticates to `ghcr.io` with `GITHUB_TOKEN` (`packages: write`) and mirrors
the same tags to `ghcr.io/auraflaa/yolf` with OCI `org.opencontainers.image.*`
metadata (including `annotation-index.org.opencontainers.image.description` for
multi-arch manifests).

### Release verification status

- **Run and verified:**
  - PyPI `yolf 1.0.6` (`pip install yolf` / `pip install "yolf[detect]"`), wheel and sdist uploaded and live (`Apache-2.0`).
  - Docker Hub CPU image (`priyangshuxmukherjee/yolf:latest`, `:1.0.6`, `linux/amd64`): built with Apache-2.0 metadata and pushed (same `latest` / `<version>` tagging).
  - `docker/docker-compose.yml` validated with `docker compose config -q` (cross-OS `yolf_weights` named volume).
  - GitHub Release `v1.0.6` published with wheel/sdist assets and MkDocs deployed to `gh-pages`.
- **Not yet run / unverified:**
  - End-to-end GitHub Actions `release.yml` execution (PyPI OIDC Trusted Publishing, multi-arch `linux/arm64` CPU build, and `ghcr.io/auraflaa/yolf` mirror push) — pending CI budget availability.
  - Container builds and pushes for CUDA (`:gpu`), ROCm (`:rocm`), OpenVINO (`:openvino`), Intel XPU (`:xpu`), and standalone PyPI `docker/Dockerfile` — not yet built or runtime-tested in containers.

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
docker pull priyangshuxmukherjee/yolf:latest
docker run -p 5000:5000 -e YOLF_MODEL=yolo26s.pt -v yolf_weights:/app/weights priyangshuxmukherjee/yolf:latest

# CUDA image (preview; CUDA package runtime supported)
docker pull priyangshuxmukherjee/yolf:gpu
docker run --gpus all -p 5000:5000 -e YOLF_MODEL=yolo26s.pt -v yolf_weights:/app/weights priyangshuxmukherjee/yolf:gpu
```

All runtime images can be built from the tagged commit. Pass the same version
argument so the installed package and OCI labels stay aligned with PyPI:

```bash
docker build --build-arg YOLF_BUILD_VERSION=1.0.6 \
  -t yolf:1.0.6-cpu -f docker/Dockerfile.cpu .
docker build --build-arg YOLF_BUILD_VERSION=1.0.6 \
  -t yolf:1.0.6-gpu -f docker/Dockerfile.gpu .
docker build --build-arg YOLF_BUILD_VERSION=1.0.6 \
  -t yolf:1.0.6-rocm -f docker/Dockerfile.rocm .
docker build --build-arg YOLF_BUILD_VERSION=1.0.6 \
  -t yolf:1.0.6-openvino -f docker/Dockerfile.openvino .
docker build --build-arg YOLF_BUILD_VERSION=1.0.6 \
  -t yolf:1.0.6-xpu -f docker/Dockerfile.xpu .
```

The CUDA build can start on a CPU-only host with `-e YOLF_DEVICE=cpu`, but the
CPU image is smaller and is the correct choice there.

## Docker Hub secrets

Add these **environment secrets** inside the protected `release` environment (Settings → Environments → `release`):

| Secret | Value |
|---|---|
| `DOCKERHUB_USERNAME` | Docker Hub account that owns the image namespace (`priyangshuxmukherjee`) |
| `DOCKERHUB_TOKEN` | Docker Hub access token with **Read & Write** scope |

GHCR (`ghcr.io/auraflaa/yolf`) uses the built-in `GITHUB_TOKEN` (`packages: write`) and requires no extra secret. For PyPI, configure Trusted Publishing (OIDC) or add `PYPI_API_TOKEN` inside the `pypi` environment.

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
python scripts/release.py check 1.0.6
python -m setuptools_scm
python -m build
twine check --strict dist/*
```

`python scripts/release.py docker 1.0.6` builds the CPU image locally without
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
| Wheel version falls back to `fallback_version` on a tag | The checkout was shallow. The workflow uses `fetch-depth: 0`; do the same in any mirror or fork. |
| `Docker Hub credentials are missing` | Add `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN`; see [Docker Hub secrets](#docker-hub-secrets). |
| Docker job skipped on a tag | Set `publish_docker: true` in the manual Release dispatch and make sure the run uses the `v*` tag ref. |
| Manual publish job skipped | Production manual runs must select a `v*` tag; `pypi_target` defaults to `none` and `dry_run` defaults to `true`. |
| Docker image reports the fallback version | Pass `--build-arg YOLF_BUILD_VERSION=<version>` or let the release workflow supply it. |
| PyPI rejects the version | Confirm the tag is PEP 440 (`v1.0.0`, `v1.0.2rc1`) and that no local `+` segment is present. |
| `Get Pages site failed` | Set **Settings → Pages → Build and deployment → Source** to **GitHub Actions**, then rerun the docs workflow. |
| Docs deploy is stale after a docs change | Check the `docs` workflow run for `main`; generated `docs/` is not committed and is rebuilt from `docs-src/`. |


## Ecosystem-wide release checklist

Every release or documentation/badge update must be propagated across all hosted surfaces:

1. **GitHub (`auraflaa/yolf`)**: `README.md`, `pyproject.toml`, `src/yolf/_version.py`, `mkdocs.yml`, `.github/ISSUE_TEMPLATE/bug_report.yml`, `CHANGELOG.md`, annotated tag `vX.Y.Z` on `main`, and fast-forward `dev` to `main`.
2. **PyPI (`yolf`)**: build `sdist` and `wheel`, run `twine check --strict dist/*`, upload with `twine upload dist/*`, and verify `https://pypi.org/pypi/yolf/X.Y.Z/json`.
3. **GitHub Pages (`auraflaa.github.io/yolf`)**: run `mkdocs build --strict` and `mkdocs gh-deploy --force --strict`.
4. **Docker Hub (`priyangshuxmukherjee/yolf`) & GHCR (`ghcr.io/auraflaa/yolf`)**: build `docker/Dockerfile.cpu` with `--build-arg YOLF_BUILD_VERSION=X.Y.Z`, run live container E2E tests, and push `:X.Y.Z` and `:latest`.
5. **Kaggle & Google Colab (`notebooks/*.ipynb`)**: regenerate notebooks, push all 4 Kaggle kernels (respecting the max 2 concurrent GPU session limit), and verify all 4 reach `COMPLETE`.
