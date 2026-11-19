# Copyright 2026 Priyangshu Mukherjee
"""Model-loading failure guards (pure stdlib).

Single source for the hard-fail behavior required by the benchmark integrity
rules: a requested weight that cannot be loaded must raise, never fall back
to a different checkpoint/architecture. All ultralytics-backed predictors
call raise_load_failure (or raise an equivalent RuntimeError) instead of
silently substituting yolov8x.pt.
"""

from typing import NoReturn


def raise_load_failure(requested_model, resolved_path, cause) -> NoReturn:
    """Raise a RuntimeError that fully identifies the failed load.

    The error message always states:
    * the requested model (as given by the caller / config / payload)
    * the requested weights (resolved file path)
    * the actual underlying failure (exception text)

    Never substitute another architecture or checkpoint automatically.
    """
    msg = (
        "Failed to load requested model weight. "
        f"requested_model={requested_model!r} "
        f"resolved_weights={resolved_path!r} "
        f"failure={cause!r}. "
        "Refusing to fall back to a different checkpoint: a benchmark must "
        "run the exact declared model or not run at all."
    )
    raise RuntimeError(msg) from (cause if isinstance(cause, BaseException) else None)
