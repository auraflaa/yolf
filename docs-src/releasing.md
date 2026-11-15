---
title: "Releasing and versioning"
description: "Tag-driven YOLF package and Docker releases, setuptools-scm versioning, PyPI trusted publishing, and Docker Hub secrets."
---

# Releasing YOLF

YOLF uses a single version source: the Git release tag. The same resolved
version is attached to the Python package, the GitHub release, and (when Docker
publication is enabled) the Docker Hub image, so
`pip install yolf==X.Y.Z` and `docker pull <image>:X.Y.Z` always refer to the
same code.

The first public release is **`v0.0.1`**.

Releases are **not** published from commits, pushes, or pull requests. A
release happens only when a maintainer pushes a `v*` tag, publishes a GitHub
Release, or explicitly runs the **Release** workflow with a tag selected. The
manual workflow defaults to a dry run and requires explicit choices for PyPI
and Docker.

## How the version is resolved

The build uses [setuptools-scm](https://setuptools-scm.readthedocs.io/) with
`fallback_version = "0.0.1"`:

| Git state | Package version |
|---|---|
| Commit tagged `v0.0.1` | `0.0.1` |
| Commit after `v0.0.1` | `0.0.2.devN` |
| Source archive or Docker build with no `.git` | `0.0.1` fallback (overridden by the release workflow) |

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

The equivalent manual steps are:

```bash
git switch main
git pull
git tag -a v0.1.0 -m "YOLF 0.1.0"
git push origin v0.1.0
```

The [Release workflow](https://github.com/auraflaa/yolf/blob/main/.github/workflows/release.yml)
then runs:

- **test** — full unit and benchmark suites on CPU.
- **build** — resolves the version from the tag, rejects a tag/version
  mismatch, builds the sdist and wheel, runs `twine check --strict`, and
  installs the wheel and sdist into clean environments.
- **publish-pypi** — publishes to PyPI with Trusted Publishing (OIDC). No API
  token is stored in the repository.
- **publish-docker-cpu** — optionally builds `docker/Dockerfile.cpu` with
  `YOLF_BUILD_VERSION` set to the resolved version and pushes the CPU tags.
- **publish-docker-gpu** — builds `docker/Dockerfile.gpu` with the same version
  and pushes the CUDA tags. The job asserts that CUDA is present and the server
  imports; that is a build check, not a hardware smoke test. The CUDA tags
  remain **under review and testing** until a published image passes the
  backend smoke check.

A tag push and a published GitHub Release both trigger the workflow. Production
PyPI publishing is refused for manual runs that do not point at a `v*` tag.

## Manual release choices

**Actions → Release → Run workflow** exposes:

| Input | Default | Meaning |
|---|---|---|
| `pypi_target` | `none` | `none`, `pypi`, or `testpypi` |
| `publish_docker` | `false` | Docker Hub publication from a `v*` tag |
| `dry_run` | `true` | Build, verify, and install without publishing |

Common combinations:

| Goal | `pypi_target` | `publish_docker` | `dry_run` |
|---|---|---|---|
| Validate only | `none` | `false` | `true` |
| PyPI only | `pypi` | `false` | `false` |
| PyPI + Docker | `pypi` | `true` | `false` |
| Docker only | `none` | `true` | `false` |
| TestPyPI | `testpypi` | `false` | `false` |

Run manual publication jobs from the `v*` tag, not from a feature branch. The
`release` environment can require reviewer approval before Docker and GitHub
Release publication.

For tag-triggered runs, Docker is opt-in through the repository variable
`PUBLISH_DOCKER=true`. This keeps a package release independent from Docker Hub
credentials and lets you publish the image only when you choose to.

## Docker Hub tags

Only the CPU tags are published today. The GPU job is under review and
testing; do not assume the CUDA tags are available.

| Tag | Runtime | Status | Meaning |
|---|---|---|---|
| `<image>:0.0.1` | CPU | **Published / verified** | Immutable release tag (use this in production) |
| `<image>:latest` | CPU | **Published / verified** | Most recent CPU release |
| `<image>:cpu` | CPU | **Published / verified** | Most recent CPU release |
| `<image>:cpu-0.0.1` | CPU | **Published / verified** | Immutable CPU release tag |
| `<image>:gpu` | CUDA | Under review and testing | Most recent CUDA release |
| `<image>:cuda` | CUDA | Under review and testing | Alias for `:gpu` |
| `<image>:gpu-0.0.1` | CUDA | Under review and testing | Immutable CUDA release tag |
| `<image>:cuda-0.0.1` | CUDA | Under review and testing | Alias for `:gpu-0.0.1` |

The image name defaults to `auraflaa/yolf`. Set the `DOCKERHUB_IMAGE`
repository variable to use another namespace, for example
`my-org/yolf`. It must include a namespace (`<account>/<repository>`).

Tag-triggered Docker publication is opt-in. Set the **repository variable**
`PUBLISH_DOCKER=true` when you want a tag push to publish the image. Without it,
the package and GitHub Release still publish and Docker is skipped. Manual
workflow runs use the `publish_docker` input instead.

Each published image is build-verified after the push: the workflow pulls it
back, asserts `importlib.metadata.version("yolf")` and `yolf.__version__` equal
the release version, and checks the `org.opencontainers.image.version` label.
The CUDA image additionally asserts that its PyTorch build has
`torch.version.cuda` set and that `yolf.server.create_app` imports. These checks
prove the image is intact, not that CUDA inference has been validated on real
hardware.

```bash
# CPU (published and verified)
docker pull auraflaa/yolf:cpu
docker run -p 5000:5000 -v ./weights:/app/weights auraflaa/yolf:cpu

# CUDA (under review and testing)
docker pull auraflaa/yolf:gpu
docker run --gpus all -p 5000:5000 -v ./weights:/app/weights auraflaa/yolf:gpu
```

Both images can be built from the tagged commit. Pass the same version argument
so the installed package and OCI labels stay aligned with PyPI:

```bash
docker build --build-arg YOLF_BUILD_VERSION=0.0.1 \
  -t yolf:0.0.1-cpu -f docker/Dockerfile.cpu .
docker build --build-arg YOLF_BUILD_VERSION=0.0.1 \
  -t yolf:0.0.1-gpu -f docker/Dockerfile.gpu .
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
- `pypi_target: testpypi` with `dry_run: false` publishes to TestPyPI. Docker
  publication is skipped for TestPyPI.
- `pypi_target: none` with `publish_docker: true` publishes only the Docker
  image. This requires a `v*` tag and Docker Hub secrets.

## Release environment

Create a protected GitHub environment named `release` and add required
reviewers if releases need a human approval gate. The Docker and GitHub Release
jobs use it. PyPI uses the `pypi` / `testpypi` environment configured for
Trusted Publishing.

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
pushing it. Add `--gpu` for `docker/Dockerfile.gpu`.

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
| Wheel version is `0.0.1` on a tag | The checkout was shallow. The workflow uses `fetch-depth: 0`; do the same in any mirror or fork. |
| `Docker Hub credentials are missing` | Add `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN`; see [Docker Hub secrets](#docker-hub-secrets). |
| Docker job skipped on a tag | Set repository variable `PUBLISH_DOCKER=true`, or run the workflow manually with `publish_docker`. |
| Manual publish job skipped | Production manual runs must select a `v*` tag; `pypi_target` defaults to `none` and `dry_run` defaults to `true`. |
| Docker image reports the fallback `0.0.1` | Pass `--build-arg YOLF_BUILD_VERSION=<version>` or let the release workflow supply it. |
| PyPI rejects the version | Confirm the tag is PEP 440 (`v0.0.1`, `v0.0.2rc1`) and that no local `+` segment is present. |
