---
title: "Security policy"
description: "Report security vulnerabilities in YOLF and understand the server input, authentication, and dependency security model."
---

# Security Policy & Vulnerability Reporting

## Supported Versions

Security updates are applied to the active development branch and to the
current published release line once releases are available:

| Version | Supported |
|---|---|
| `main` / pre-release | Active development; security fixes on a best-effort basis |
| Current published minor line | Supported after publication |
| Older releases | Upgrade to the current line |

---

## Reporting a Security Vulnerability

**Please do not report security vulnerabilities through public GitHub issues or discussions.**

If you discover a security issue or vulnerability in YOLF, please report it privately:

1. **GitHub Security Advisory (Preferred)**: Navigate to the **Security** tab of the [auraflaa/yolf](https://github.com/auraflaa/yolf) repository and click **Report a vulnerability**.
2. **Private Email**: Send an encrypted or confidential report to [priyangshumukherjee07@gmail.com](mailto:priyangshumukherjee07@gmail.com).

### What to Include in Your Report

Please provide:
- A clear description of the vulnerability and its potential security impact.
- The affected component (e.g. model weight loader, REST inference server, CLI).
- Minimal step-by-step reproduction instructions or a self-contained demonstration script.
- The environment details (`yolf env`: OS, Python, PyTorch, GPU accelerator).
- Any proposed remediation, patch, or mitigation.

### Response SLA

- **Initial Acknowledgment**: Within 48 hours.
- **Triage & Remediation Plan**: Within 5 business days.
- **Public Disclosure**: Coordinated following the release of a tested security patch.

---

## Built-in Server Security Controls

`yolf serve` and the Docker images ship defense-in-depth by default. The full
parameter table lives in [`api.md`](api.md#built-in-server-security-controls).

| Control | Default | Environment variable / flag |
|---|---|---|
| Bearer authentication (optional) | disabled | `YOLF_SERVER_API_KEY` / `--api-key` |
| Per-client rate limiting | 120 req/min (`0` disables) | `YOLF_SERVER_RATE_LIMIT` / `--rate-limit` |
| Request-body cap | 32 MiB | `YOLF_MAX_UPLOAD_BYTES` / `--max-upload-bytes` |
| Decoded-pixel cap (decompression-bomb guard) | 100 MP | `YOLF_MAX_IMAGE_PIXELS` / `--max-image-pixels` |
| Local `image_path` inputs | denied | `YOLF_ALLOW_LOCAL_PATHS` (constrain with `YOLF_SERVER_INPUT_DIR`) |
| Remote `image_url` inputs | denied | `YOLF_ALLOW_REMOTE_IMAGES` (narrow with `YOLF_ALLOWED_HOSTS`) |

Only `/health` is public. Local paths and remote URLs are refused unless you
opt in explicitly; when remote fetching is enabled, private, loopback,
link-local, and internal hosts are blocked. Docker images run as a non-root
user under gunicorn (one worker, threads) and honor `YOLF_SERVER_PORT`.

---

## Model Files and Supply Chain

- Load checkpoints only from trusted sources. PyTorch `.pt` files use pickle
  serialization and must be treated as executable content.
- Prefer ONNX, TensorRT, OpenVINO, or RKNN exports for deployment when the
  export pipeline is trusted.
- Verify checksums or artifact provenance for downloaded weights in CI and
  production.
- Keep model weights outside the container image and mount them read-only.

## Dependencies and Updates

- Pin production versions and update deliberately.
- Install optional runtimes only from official indexes or the matching vendor
  wheel.
- Run `pip-audit` or the equivalent dependency scanner in CI if your
  organization requires it.
- Do not run `yolf update` inside an immutable container; build a new image
  from the release tag.

## Data Handling and Privacy

YOLF does not send inference images, model outputs, or telemetry to a remote
service. The update check contacts PyPI for version metadata only and caches a
timestamp locally. Server requests remain in the deployment unless you
explicitly enable remote image URLs or external logging sinks.

## Production Deployment Security Best Practices

When operating the YOLF inference server (`yolf serve`) in production environments:

1. **Verify Checkpoint Authenticity**: Only load model checkpoints (`.pt`, `.onnx`, `.engine`) from trusted and verified sources. PyTorch `.pt` files use pickle serialization which should never be loaded from untrusted origins.
2. **Reverse Proxy & TLS**: Always place the REST API behind an authenticated reverse proxy (e.g. Nginx, Envoy, or an API gateway) with HTTPS / TLS termination, request size limiting (`MAX_CONTENT_LENGTH`), and rate limiting.
3. **Container Isolation**: Deploy with non-root user containers and mount model weights directories as read-only volumes.
