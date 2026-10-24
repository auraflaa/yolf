# Contributing to YOLF

Thank you for your interest in improving YOLF (You Look Only Focused). We welcome bug reports, documentation improvements, algorithmic ideas, and code contributions.

## Reporting Bugs

Please search existing issues before opening a new one. When filing a bug report at https://github.com/auraflaa/yolf/issues, include:

- The Python and PyTorch / Ultralytics versions you are running.
- The exact inference configuration or command line arguments.
- A minimal reproducible example (e.g. an image and code snippet).
- The full error traceback, if applicable.

## Development Setup

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/auraflaa/yolf.git
   cd yolf
   ```

2. Create a virtual environment and activate it:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. Install YOLF in editable development mode with development dependencies:
   ```bash
   pip install --upgrade pip
   pip install -e ".[dev]"
   ```

## Running Tests

All unit tests run locally without requiring GPU hardware or downloading heavy checkpoint weights:

```bash
# Run the complete test suite
python -m unittest discover -s tests -p "test_*.py"
```

Or with `pytest`:
```bash
pytest -v tests/
```

## Pull Request Guidelines

1. **Branch Naming**: Use descriptive prefixes such as `feat/`, `fix/`, `docs/`, `refactor/`.
2. **Atomic Commits**: Follow Conventional Commits format (e.g., `feat(yolf): add scale-aware zoom filter`).
3. **Tests**: Ensure any new features, bug fixes, or configuration options are accompanied by unit tests in `tests/`.
4. **Documentation**: Keep documentation in `docs/` in sync with any behavioral or parameter changes.
