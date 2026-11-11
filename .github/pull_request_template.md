## Description

<!-- What does this PR change, and why? Keep it concise but complete. -->

## Related Issue

<!-- Use a GitHub keyword so the issue closes automatically, e.g. Closes #123. -->

Closes #

## Type of Change

- [ ] Bug fix (non-breaking)
- [ ] New feature (non-breaking)
- [ ] Breaking change (public API, CLI, schema, or behavior)
- [ ] Performance improvement
- [ ] Refactor / code quality
- [ ] Documentation
- [ ] CI / build / packaging
- [ ] Tests
- [ ] Media / documentation assets

## Changes

<!-- Bullet the important changes. Mention affected packages or docs. -->

-
-
-

## How Has This Been Tested?

<!-- Check the commands you ran. Add hardware or manual checks where relevant. -->

- [ ] `python -m pytest tests benchmarks/tests -q`
- [ ] `ruff check src tests benchmarks --select E9,F63,F7,F82`
- [ ] `python -m compileall -q src tests benchmarks`
- [ ] `mkdocs build --strict` (documentation changes)
- [ ] `python -m build` (packaging changes)
- [ ] Manual or hardware verification (describe below)
- [ ] Not run (explain below)

**Test details / output:**

```text
<!-- Paste the relevant summary, failure, or hardware result. -->
```

## Checklist

- [ ] This PR targets `dev`, not `main`.
- [ ] I linked the related issue.
- [ ] I added or updated tests for behavior changes.
- [ ] I updated documentation for public API, CLI, configuration, or behavior changes.
- [ ] I considered backward compatibility and documented any migration path.
- [ ] I did not commit credentials, model weights, datasets, or generated run artifacts.
- [ ] I followed the [Contributing Guide](CONTRIBUTING.md) and [Code of Conduct](CODE_OF_CONDUCT.md).

## Breaking Changes

<!-- If this is a breaking change, describe the impact and migration path. Otherwise write "None". -->

None.

## Screenshots / Media

<!-- For UI, documentation, banner, or GIF changes, add before/after images or a short recording. -->
