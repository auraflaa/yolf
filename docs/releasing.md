---
title: "Releasing and versioning"
description: "Tag-driven YOLF package and Docker releases, setuptools-scm versioning, PyPI trusted publishing, and Docker Hub secrets."
---

# Releasing YOLF

YOLF uses a single version source: the Git release tag. The same resolved
version is attached to the Python package, the GitHub release, and the Docker
Hub image, so `pip install yolf==X.Y.Z` and `docker pull <image>:X.Y.Z` always
refer to the same code.

The first public release is **`v0.0.1`**.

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

1. Make sure `main` is green and the version-bearing commit is merged.
2. Create an annotated tag that matches a PEP 440 version:

   ```bash
   git switch main
   git pull
   git tag -a v0.0.1 -m "YOLF 0.0.1"
   git push origin v0.0.1
   ```

3. The [Release workflow](https://github.com/auraflaa/yolf/blob/main/.github/workflows/release.yml)
   runs four gates:
   - **test** — full unit and benchmark suites on CPU.
   - **build** — resolves the version from the tag, rejects a tag/version
     mismatch, builds the sdist and wheel, runs `twine check --strict`, and
     installs the wheel and sdist into clean environments.
   - **publish-pypi** — publishes to PyPI with Trusted Publishing (OIDC). No
     API token is stored in the repository.
   - **publish-docker** — builds `docker/Dockerfile.cpu` with
     `YOLF_BUILD_VERSION` set to the resolved version and pushes it to Docker
     Hub.

A release directly from a tag and a published GitHub Release both trigger the
workflow. Production PyPI publishing is refused for manual runs that do not
point at a `v*` tag.

## Docker Hub tags

The Docker job publishes:

| Tag | Meaning |
|---|---|
| `<image>:0.0.1` | Immutable release tag (use this in production) |
| `<image>:latest` | Most recent release |
| `<image>:cpu` | Most recent CPU release |
| `<image>:cpu-0.0.1` | Immutable CPU release tag |

The image name defaults to `auraflaa/yolf`. Set the `DOCKERHUB_IMAGE`
repository variable to use another namespace, for example
`my-org/yolf`. It must include a namespace (`<account>/<repository>`).

The published image is verified after the push: the workflow pulls it back,
asserts `importlib.metadata.version("yolf")` and `yolf.__version__` equal the
release version, and checks the `org.opencontainers.image.version` label.

```bash
docker pull auraflaa/yolf:0.0.1
docker run -p 5000:5000 -v ./weights:/app/weights auraflaa/yolf:0.0.1
```

The GPU image (`docker/Dockerfile.gpu`) is maintained for local and
GPU-accelerated deployments but is not published by the default release job.
Build it from the tagged commit with the same version argument:

```bash
docker build \
  --build-arg YOLF_BUILD_VERSION=0.0.1 \
  -t yolf:0.0.1-gpu -f docker/Dockerfile.gpu .
```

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

- Set `dry_run: true` to build, verify, and install the distributions without
  publishing anything. This is allowed from a branch and produces a
  `X.Y.Z.devN` version.
- Set `pypi_target: testpypi` (and `dry_run: false`) to publish to TestPyPI.
  Docker Hub publishing is skipped unless the run is attached to a `v*` tag.

## Local release validation

```bash
python -m pip install -e ".[dev]"
python -m setuptools_scm
python -m build
twine check --strict dist/*
```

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
| Docker image reports the fallback `0.0.1` | Pass `--build-arg YOLF_BUILD_VERSION=<version>` or let the release workflow supply it. |
| PyPI rejects the version | Confirm the tag is PEP 440 (`v0.0.1`, `v0.0.2rc1`) and that no local `+` segment is present. |
