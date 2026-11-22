# Test Suite

Tests are grouped by the layer they exercise. Put new tests in the folder that
matches their scope rather than adding another top-level module.

| Folder | Scope |
|---|---|
| `tests/unit/` | Pure helpers: geometry, fusion, IoU, matching, evaluation, device selection, adapters, configuration, and weights. |
| `tests/integration/` | Public API, CLI, REST server wiring, and error-reporting behavior, with mocked models and runtimes. |
| `tests/system/` | End-to-end Base, A, and S pipeline behavior with the mock detector. |
| `tests/contract/` | Packaging, compatibility claims, release contracts, and the core-only package surface. |

## Running

```bash
# Full suite
python -m pytest -q

# One layer
python -m pytest -q tests/unit
python -m pytest -q tests/integration
python -m pytest -q tests/system
python -m pytest -q tests/contract

# One module
python -m pytest -q tests/integration/test_server.py
```

The repository root and `src/` are on `pythonpath` through `pyproject.toml`.
Tests that need a specific workspace path derive it from `__file__`.
