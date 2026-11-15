# Repository scripts

These scripts are developer and maintainer tooling. They are not installed in
the `yolf` wheel and are not part of the public Python API.

| Script | Purpose | Audience |
|---|---|---|
| `backend_smoke.py` | Run one real inference through a selected backend and fail on silent fallback or missing detections. | Runtime validation |
| `ci_cpu_integration.py` | Exercise the full CPU lifecycle: weight download, API inference, CLI, OpenVINO export/reuse, and REST server. | CI |
| `check_compatibility_claims.py` | Verify README claims, public API names, extras, devices, docs links, Docker files, and REST routes. | CI and maintainers |
| `release.py` | Validate a version, create the release tag, and build a runtime image locally. | Maintainers |
| `mkdocs_nojekyll.py` | MkDocs hook that writes `.nojekyll` into the built Pages folder. | Docs build |
| `media/make_assets.py` | Rebuild the repository banner and demo GIF from a real YOLF-S run or a saved detection JSON. | Maintainers |

## Backend smoke check

`backend_smoke.py` requires a model and an image. There is no bundled model or
reference image:

```bash
python scripts/backend_smoke.py \
  --model path/to/model.pt \
  --image path/to/image.jpg \
  --backend ultralytics --device cpu
```

Set `YOLF_TEST_MODEL` and `YOLF_TEST_IMAGE` instead of passing both flags.

## Release flow

Publication happens in GitHub Actions, not from these scripts. The local helper
only validates and prepares a tag:

```bash
python scripts/release.py status
python scripts/release.py check 0.1.0
python scripts/release.py tag 0.1.0 --push
```

Build a local release image with:

```bash
python scripts/release.py docker 0.1.0 --runtime cpu
python scripts/release.py docker 0.1.0 --runtime gpu
```

Supported runtimes are `cpu`, `gpu`, `rocm`, `openvino`, and `xpu`.

## Media

Media generation is documented in [`media/README.md`](media/README.md). It uses
the real YOLF-S diagnostics or a saved YOLF JSON capture; no synthetic
architecture animation is required.
