---
title: "Updating YOLF"
description: "Check PyPI, upgrade the current environment, understand update caching, and keep production installs pinned."
---

# Updating YOLF

YOLF ships an explicit update command instead of silently modifying an
environment on import.

!!! note "Pre-release"
    YOLF is not on PyPI yet. Until the first release, `yolf update --check`
    reports that no published version is available. Update a source checkout
    with `git pull` and reinstall it.

## Check first

```bash
yolf update --check
yolf update --check --json
```

`--check` contacts the PyPI JSON API and reports the installed and latest
versions without installing anything. The JSON form is stable for scripts:

```json
{
  "current_version": "0.1.0",
  "latest_version": "0.2.0",
  "update_available": true,
  "checked": true
}
```

## Install an update

```bash
yolf update            # prompt, then upgrade
yolf update --yes      # non-interactive
yolf update --force    # reinstall even when current
```

The command uses the interpreter that owns the `yolf` executable:

```bash
python -m pip install --upgrade yolf
```

It does not touch a different virtual environment, a system Python, or an
editable checkout. In an editable checkout it prints the git/pip steps instead:

```bash
git pull
python -m pip install -e .
```

Environments managed by `pipx` or `uv tool` are also left alone. Use the
manager that owns the command:

```bash
pipx upgrade yolf
uv tool upgrade yolf
```

## Cache and privacy

A successful check is cached for 24 hours in the per-user cache directory:

| Platform | Path |
|---|---|
| Linux | `$XDG_CACHE_HOME/yolf/update.json` or `~/.cache/yolf/update.json` |
| macOS | `~/.cache/yolf/update.json` |
| Windows | `%LOCALAPPDATA%\yolf\update.json` |

The cache stores only versions, an availability flag, and a timestamp. No
image, model, or telemetry data is sent. Override the path with `YOLF_UPDATE_CACHE` or disable checks with
`YOLF_UPDATE_CHECK=0`. The version endpoint can be overridden with
`YOLF_PYPI_JSON_URL` for an internal mirror.

## Production policy

For long-lived deployments, pin an exact release and update deliberately. Once
releases are published:

```bash
pip install "yolf==0.2.0"
docker pull auraflaa/yolf:0.2.0
```

Until then, pin a Git commit or tag, build the container from that checkout, and
roll out the rebuilt image through your normal deployment process. Do not run
`yolf update` inside an immutable container.

Published Docker images and PyPI packages will be released from the same Git
tag, so their versions will match.

## Docker updates

Containers are immutable by design. When images are published, pull the new
release tag and recreate the service rather than running `yolf update` inside
the container:

```bash
docker pull auraflaa/yolf:0.2.0
export YOLF_MODEL=yolo26s.pt
docker compose -f docker/docker-compose.yml --profile cpu up -d
```

Until then, rebuild from the pinned commit and recreate the service.

Keep the weights volume outside the container so model checkpoints survive the
recreate.

## Source checkout updates

For an editable checkout, pull the branch and reinstall the editable package:

```bash
git pull
python -m pip install -e ".[detect,server]"
```

## Troubleshooting updates

- `yolf update` refuses in CI: pass `--yes` or update in the deployment
  pipeline.
- The reported version is `0.0.1`: the checkout has no Git metadata. Use a
  tagged checkout or pass `--build-arg YOLF_BUILD_VERSION=<version>` when
  building Docker images.
- The version check is cached: delete the platform cache file or set
  `YOLF_UPDATE_CHECK=0` to disable it.
- A pinned environment is intentionally behind: update the pin, rebuild, and
  roll out normally.

## Release relationship

`yolf update` follows published PyPI releases. Maintainers cut releases from a
tag, not from every commit. See [Releasing and versioning](https://github.com/auraflaa/yolf/blob/main/docs-src/releasing.md) for the
tag and workflow path.
