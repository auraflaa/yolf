# Security Policy

## Supported Versions

Security updates are applied to the active development branch and to the
current published release line once releases are available:

| Version | Supported |
| ------- | ------------------ |
| `main` / pre-release | Active development; security fixes on a best-effort basis |
| Current published minor line | Supported after publication |
| Older releases | Upgrade to the current line |

---

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

If you discover a security vulnerability in YOLF, please report it privately through GitHub Security Advisories:
- Navigate to the **Security** tab of the repository on GitHub.
- Click **Report a vulnerability** to open a confidential advisory draft.
- Alternatively, email the maintainers privately at [priyangshumukherjee07@gmail.com](mailto:priyangshumukherjee07@gmail.com).

### What to Include in Your Report

Please include the following details to help us investigate and reproduce the issue quickly:
- **Description**: A clear summary of the vulnerability and its potential security impact.
- **Affected Components**: Specific functions, classes, CLI commands, or REST API endpoints involved.
- **Proof of Concept**: Step-by-step instructions or a minimal self-contained script demonstrating the vulnerability.
- **Environment**: Operating system, Python version, PyTorch version, and hardware accelerator.
- **Suggested Remediation**: Any proposed fix or mitigation, if known.

### Response Timeline

- **Initial Acknowledgment**: Within 48 hours of receipt.
- **Triage & Assessment**: Within 5 business days, including confirmation of severity and expected remediation timeline.
- **Patch Release & Advisory Publication**: Coordinated disclosure once a patch is tested and verified.

---

## Security Best Practices for Deployments

YOLF is designed as an inference execution library and HTTP REST server. When deploying YOLF in production or public-facing environments, observe the following operational security best practices:

1. **Model Weights Provenance**: Only load model checkpoints (`.pt`, `.onnx`, `.engine`) from trusted, cryptographically verified sources. PyTorch checkpoint files (`.pt`) use pickle deserialization under the hood, which can execute arbitrary code if loading untrusted files.
2. **Reverse Proxy & Authentication**: When exposing the YOLF REST inference server (`yolf serve` on port 5000), always deploy behind an authenticated reverse proxy (e.g. Nginx, Envoy, or an API gateway) with TLS termination, rate limiting, and request size caps.
3. **Payload Sanitization**: Ensure image payload size limits (`MAX_CONTENT_LENGTH`) are configured on public web gateways to prevent denial-of-service from abnormally large image uploads.
4. **Least Privilege**: Run Docker containers using non-root user accounts and mount storage volumes as read-only whenever possible.
