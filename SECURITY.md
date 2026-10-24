# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |
| < 0.1   | :x:                |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

If you discover a security vulnerability in YOLF, please report it privately via GitHub Security Advisories:
- Go to the **Security** tab of [auraflaa/yolf](https://github.com/auraflaa/yolf).
- Click **Report a vulnerability**.

Please include in your report:
- A description of the issue and potential impact.
- Step-by-step instructions or a minimal script to reproduce the behavior.
- Any suggested remediations or patches.

We will acknowledge receipt within 48 hours and coordinate a fix and release.

## Security Scope

YOLF is an inference acceleration framework for object detection models. Standard security practices apply:
- Do not run untrusted model weights or configurations from unverified sources.
- When deploying the REST inference server in public environments, place it behind an authenticated reverse proxy or API gateway.
