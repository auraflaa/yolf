---
title: "Agent skill"
description: "Install the single-file YOLF agent skill with npx skills, or copy SKILL.md manually. The Python CLI does not bundle a skill downloader."
---

# Agent skill

YOLF ships a single-file agent skill at
[`skills/yolf/SKILL.md`](https://github.com/auraflaa/yolf/blob/main/skills/yolf/SKILL.md).
It teaches a compatible coding agent to set up, verify, and operate YOLF using
the installed CLI, Python API, and REST server.

## Install

```bash
npx skills add auraflaa/yolf@yolf
```

Or download/copy `skills/yolf/SKILL.md` into your agent's skills directory.

## What the skill covers

- environment preflight and the smallest install that fits;
- model formats and checkpoint resolution;
- `yolf predict`, the Python API, and `yolf serve`;
- variant selection, tuning order, and telemetry interpretation;
- runtime status, server security, and common failure fixes.

The skill is instructions only. It has no helper scripts and does not download
models or code at runtime. It uses the installed CLI's own help:

```bash
yolf --help
yolf help runtime
yolf predict --help
```

## Why there is no `yolf --skill` downloader

The skill is distributed like a normal agent skill. The Python package does not
install, download, or update it. That keeps one source of truth in
`skills/yolf/SKILL.md`, avoids a second supply-chain path inside the inference
CLI, and prevents version skew between the installed package and the skill.

## Compatible agents

The `skills/yolf/SKILL.md` file follows the open Agent Skills specification and works with:

- **Vercel `skills` CLI** (`npx skills add auraflaa/yolf@yolf`)
- **Claude Code** (`.claude/skills/yolf/SKILL.md`)
- **Cursor** (`.cursor/skills/yolf/SKILL.md`)
- **Antigravity / Gemini CLI / Codex** (`SKILL.md` skill directories)
