# Security Policy & Vulnerability Reporting

## Supported Versions

Security updates are applied to active releases:

| Version | Supported |
|---|---|
| 0.1.x | :white_check_mark: Active |
| < 0.1 | :x: End of Life |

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

## Production Deployment Security Best Practices

When operating the YOLF inference server (`yolf serve`) in production environments:

1. **Verify Checkpoint Authenticity**: Only load model checkpoints (`.pt`, `.onnx`, `.engine`) from trusted and verified sources. PyTorch `.pt` files use pickle serialization which should never be loaded from untrusted origins.
2. **Reverse Proxy & TLS**: Always place the REST API behind an authenticated reverse proxy (e.g. Nginx, Envoy, or an API gateway) with HTTPS / TLS termination, request size limiting (`MAX_CONTENT_LENGTH`), and rate limiting.
3. **Container Isolation**: Deploy with non-root user containers and mount model weights directories as read-only volumes.
