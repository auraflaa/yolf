#!/usr/bin/env python3
"""Run a real inference through a selected YOLF backend.

This is the conformance check behind the backend validation matrix.  It runs
the full YOLF pipeline (not just a model adapter), reports the runtime that was
actually resolved, and fails when the requested runtime silently fell back or
when no detection is produced.

Examples:
    python scripts/backend_smoke.py --model yolo26n.pt --image scene.jpg \
        --backend ultralytics --device cpu
    python scripts/backend_smoke.py --model yolo26n.onnx --image scene.jpg \
        --backend onnxruntime --provider cpu
    python scripts/backend_smoke.py --model yolo26n_openvino_model \
        --image scene.jpg --backend openvino --device intel:cpu
    python scripts/backend_smoke.py --model yolo26n.engine --image scene.jpg \
        --backend tensorrt --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=os.environ.get("YOLF_TEST_MODEL"),
        help=(
            "Checkpoint, ONNX file, IR directory, engine, or RKNN model. "
            "Required; no model is bundled or recommended."
        ),
    )
    parser.add_argument(
        "--image",
        default=os.environ.get("YOLF_TEST_IMAGE"),
        help=(
            "Image used for the smoke inference. Required; pass a local image "
            "or set YOLF_TEST_IMAGE."
        ),
    )
    parser.add_argument(
        "--variant",
        default=os.environ.get("YOLF_TEST_VARIANT", "s"),
        choices=["base", "a", "s"],
    )
    parser.add_argument("--backend", default=None, help="Backend or alias.")
    parser.add_argument("--device", default=None, help="Device or device alias.")
    parser.add_argument("--provider", default=None, help="ONNX Runtime provider.")
    parser.add_argument(
        "--expected-backend",
        default=None,
        help="Fail unless the resolved backend matches this value.",
    )
    parser.add_argument(
        "--expected-device",
        default=None,
        help="Fail unless the resolved device matches this value (prefix match for cuda:N).",
    )
    parser.add_argument(
        "--expected-provider",
        default=None,
        help="Fail unless the resolved ONNX Runtime provider matches this value.",
    )
    parser.add_argument(
        "--expect-detections",
        type=int,
        default=1,
        help="Minimum detections expected from the smoke image.",
    )
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--json-out", default=None)
    return parser


def _matches(actual: object, expected: str | None) -> bool:
    if not expected:
        return True
    if actual is None:
        return False
    actual_text = str(actual)
    if actual_text == expected:
        return True
    # CUDA resolves to ``cuda:0``; DirectML to ``privateuseone:0``.
    return actual_text.startswith(expected + ":")


def _finish(report: dict, json_out: str | None, status: int) -> int:
    text = json.dumps(report, indent=2, sort_keys=True, default=str)
    print(text)
    if json_out:
        Path(json_out).write_text(text + "\n", encoding="utf-8")
    return status


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if not args.model:
        parser.error(
            "--model is required (or set YOLF_TEST_MODEL). "
            "No model is bundled or recommended."
        )
    if not args.image:
        parser.error(
            "--image is required (or set YOLF_TEST_IMAGE). "
            "Pass a local image with the objects you expect to detect."
        )
    report: dict = {
        "status": "error",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "model": args.model,
        "image": args.image,
        "variant": args.variant,
        "requested_backend": args.backend,
        "requested_device": args.device,
        "requested_provider": args.provider,
    }

    try:
        from yolf.api import YOLF
        from yolf.errors import YOLFError
    except Exception as exc:  # pragma: no cover - broken installation
        report.update(
            stage="import",
            error=f"{type(exc).__name__}: {exc}",
        )
        return _finish(report, args.json_out, 1)

    kwargs = {"model": args.model, "variant": args.variant}
    if args.backend:
        kwargs["backend"] = args.backend
    if args.device:
        kwargs["device"] = args.device
    if args.provider:
        kwargs["provider"] = args.provider

    try:
        detector = YOLF(**kwargs)
        for _ in range(max(0, args.warmup)):
            detector.predict(args.image)

        samples: list[float] = []
        results = []
        for _ in range(max(1, args.repeat)):
            started = time.perf_counter()
            results.append(detector.predict(args.image))
            samples.append((time.perf_counter() - started) * 1000.0)
    except YOLFError as exc:
        report.update(
            stage="inference",
            error=str(exc),
            code=getattr(exc, "code", None),
            details=getattr(exc, "details", None),
        )
        return _finish(report, args.json_out, 1)
    except Exception as exc:  # pragma: no cover - defensive
        report.update(
            stage="inference",
            error=f"{type(exc).__name__}: {exc}",
        )
        return _finish(report, args.json_out, 1)

    last = results[-1]
    counts = sorted({int(result.count) for result in results})
    resolved_backend = last.metadata.get("backend") or getattr(
        detector, "backend", None
    )
    resolved_device = last.metadata.get("device") or getattr(detector, "device", None)
    resolved_provider = last.metadata.get("provider") or getattr(
        detector, "provider", None
    )

    expected_ok = (
        _matches(resolved_backend, args.expected_backend)
        and _matches(resolved_device, args.expected_device)
        and _matches(resolved_provider, args.expected_provider)
    )
    detected_ok = min(counts) >= args.expect_detections
    status = "ok" if expected_ok and detected_ok else "unexpected"
    if not expected_ok:
        report["expected_mismatch"] = {
            "backend": [resolved_backend, args.expected_backend],
            "device": [resolved_device, args.expected_device],
            "provider": [resolved_provider, args.expected_provider],
        }
    if not detected_ok:
        report["expected_mismatch"] = {
            "detections": [counts, args.expect_detections],
        }

    report.update(
        status=status,
        resolved_backend=resolved_backend,
        resolved_device=resolved_device,
        resolved_provider=resolved_provider,
        counts=counts,
        labels=sorted(set(last.labels)),
        latency_ms={
            "min": round(min(samples), 3),
            "median": round(sorted(samples)[len(samples) // 2], 3),
        },
        timings=last.timings,
        stats=last.stats,
    )
    return _finish(report, args.json_out, 0 if status == "ok" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
