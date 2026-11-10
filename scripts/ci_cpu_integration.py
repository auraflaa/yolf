"""CPU runtime integration: download, run, and model-state sync.

Exercises the full CPU lifecycle that unit tests deliberately avoid:

1. ``weights_download``  - auto-download ``yolov8n.pt`` into a fresh weights
   directory and prove a second resolve reuses the cached file (no re-download).
2. ``lib_cpu_run``       - real inference through the public API on CPU with
   Ultralytics' bundled ``bus.jpg`` (guaranteed person/bus detections) and a
   result-schema check.
3. ``cli_cpu_run``       - the same image through ``yolf predict --json``.
4. ``openvino_sync``     - ``device="openvino"`` exports IR on first use,
   reloads it, agrees with the CPU run on detection counts, and a second
   construction reuses the IR without re-exporting.
5. ``server_cpu_sync``   - the REST server on CPU serves the same checkpoint
   (``/health`` + ``/info`` report it) and returns real detections for the
   same image.

Writes a JSON report to ``ci-artifacts/cpu_integration.json`` and exits
non-zero if any step fails.  Standard library only (plus the yolf package).
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPORT_DIR = Path("ci-artifacts")
WEIGHT_NAME = "yolov8n.pt"
BUS_URL = "https://ultralytics.com/images/bus.jpg"
PORT = 5123

report: dict = {"python": sys.version.split()[0], "platform": sys.platform, "steps": []}


def write_report() -> None:
    """Persist the report even when a step aborts the run."""
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "cpu_integration.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )


def record(step: str, ok: bool, **detail) -> None:
    entry = {"step": step, "ok": bool(ok)}
    entry.update({k: v for k, v in detail.items() if v is not None})
    report["steps"].append(entry)
    write_report()
    print(f"[{'PASS' if ok else 'FAIL'}] {step} " + json.dumps(detail, default=str)[:300], flush=True)
    if not ok:
        raise SystemExit(f"step failed: {step}: {detail}")


def parse_cli_payload(stdout: str):
    """Extract the ``--json`` envelope from CLI output.

    Detection libraries write progress bars, ANSI control sequences, and
    download banners to stdout, so the envelope is not necessarily the first
    JSON-looking fragment.  Scan every object start and return the first
    complete mapping that carries the CLI schema marker.
    """
    decoder = json.JSONDecoder()
    start = stdout.find("{")
    while start != -1:
        try:
            candidate, _ = decoder.raw_decode(stdout[start:])
        except ValueError:
            pass
        else:
            if isinstance(candidate, dict) and "total_detections" in candidate:
                return candidate
        start = stdout.find("{", start + 1)
    return None


def bus_image() -> Path:
    """Locate or download a test image with guaranteed person/bus content."""
    try:
        import ultralytics

        candidate = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
        if candidate.is_file():
            return candidate
    except Exception:
        pass
    dest = Path(tempfile.gettempdir()) / "yolf-ci-bus.jpg"
    if not dest.is_file():
        urllib.request.urlretrieve(BUS_URL, dest)
    return dest


def main() -> int:
    from yolf.common.weights import resolve_model_weights

    workdir = Path(tempfile.mkdtemp(prefix="yolf-ci-"))
    weights_dir = workdir / "weights"
    weights_dir.mkdir(parents=True)
    os.environ["YOLF_WEIGHTS_DIR"] = str(weights_dir)
    os.environ.setdefault("YOLF_LOG_TO_FILE", "0")
    report["workdir"] = str(workdir)

    bus = bus_image()
    print(f"using image: {bus} ({bus.stat().st_size} bytes)", flush=True)

    # ---------------------------------------------------------------- 1 -----
    started = time.perf_counter()
    resolved = resolve_model_weights(WEIGHT_NAME, weights_dir=str(weights_dir), auto_download=True)
    pt = Path(str(resolved))
    elapsed = round(time.perf_counter() - started, 1)
    if not (pt.is_file() and pt.stat().st_size > 1_000_000):
        record("weights_download", False, resolved=str(pt))
    import hashlib

    sha = hashlib.sha256(pt.read_bytes()).hexdigest()
    first_mtime = pt.stat().st_mtime_ns
    time.sleep(0.05)
    resolved2 = resolve_model_weights(WEIGHT_NAME, weights_dir=str(weights_dir), auto_download=True)
    cached = (
        Path(str(resolved2)) == pt
        and Path(str(resolved2)).stat().st_mtime_ns == first_mtime
    )
    record(
        "weights_download", cached,
        path=str(pt), size_bytes=pt.stat().st_size, sha256=sha[:16],
        download_s=elapsed, cache_reused=cached,
    )

    # ---------------------------------------------------------------- 2 -----
    from yolf import YOLF

    started = time.perf_counter()
    det_cpu = YOLF(model=str(pt), device="cpu")
    res_cpu = det_cpu.predict(str(bus))
    lib_s = round(time.perf_counter() - started, 1)
    labels = sorted(set(res_cpu.labels))
    schema_keys = sorted(res_cpu.to_dict()[0].keys()) if res_cpu.count else []
    record(
        "lib_cpu_run",
        res_cpu.count > 0 and "person" in labels and {"box", "score", "label"} <= set(schema_keys),
        detections=res_cpu.count, labels=labels, construct_predict_s=lib_s,
        schema_keys=schema_keys,
    )

    # ---------------------------------------------------------------- 3 -----
    env = dict(os.environ)
    cli_out = workdir / "annotated.jpg"
    proc = subprocess.run(
        [sys.executable, "-m", "yolf", "predict", str(bus),
         "--model", str(pt), "--device", "cpu", "--json", "--output", str(cli_out)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
        timeout=600,
    )
    # ``yolf predict --json`` prints one envelope, but the detector stack may
    # still emit progress bars or ANSI output on stdout.  Locate the envelope
    # explicitly and require a real person detection.
    parsed = parse_cli_payload(proc.stdout)
    if isinstance(parsed, dict):
        cli_detections = parsed.get("total_detections")
        cli_labels = parsed.get("labels") or []
    else:
        cli_detections = None
        cli_labels = []
    cli_ok = (
        proc.returncode == 0
        and cli_out.is_file()
        and (cli_detections or 0) > 0
        and "person" in cli_labels
    )
    record(
        "cli_cpu_run", cli_ok,
        returncode=proc.returncode, annotated_saved=cli_out.is_file(),
        detections=cli_detections, labels=cli_labels,
        stdout_head=proc.stdout[:160],
    )

    # ---------------------------------------------------------------- 4 -----
    started = time.perf_counter()
    det_ov = YOLF(model=str(pt), device="openvino")
    adapter_path = str(getattr(getattr(det_ov, "model_adapter", None), "model_path", ""))
    res_ov = det_ov.predict(str(bus))
    ov_s = round(time.perf_counter() - started, 1)
    irdir = weights_dir / "openvino" / f"{pt.stem}_openvino_model"
    ir_files = sorted(p.name for p in irdir.rglob("*")) if irdir.is_dir() else []
    has_ir = any(p.endswith(".xml") for p in ir_files) and any(p.endswith(".bin") for p in ir_files)
    counts_close = abs(res_ov.count - res_cpu.count) <= max(2, int(0.1 * max(res_cpu.count, 1)))
    snapshot = {str(p): p.stat().st_mtime_ns for p in irdir.rglob("*")} if irdir.is_dir() else {}

    det_ov2 = YOLF(model=str(pt), device="openvino")
    adapter_path2 = str(getattr(getattr(det_ov2, "model_adapter", None), "model_path", ""))
    snapshot2 = {str(p): p.stat().st_mtime_ns for p in irdir.rglob("*")} if irdir.is_dir() else {}
    from yolf.common.device import is_openvino_gpu_available

    expected_ov_device = "intel:gpu" if is_openvino_gpu_available() else "intel:cpu"
    record(
        "openvino_sync",
        has_ir and res_ov.count > 0 and counts_close
        and adapter_path.endswith("_openvino_model")
        and adapter_path2 == adapter_path
        and det_ov.model_adapter.device == expected_ov_device
        and snapshot == snapshot2,
        device=det_ov.model_adapter.device, expected_device=expected_ov_device,
        ir_dir=str(irdir), ir_files=ir_files,
        ov_detections=res_ov.count, cpu_detections=res_cpu.count,
        ov_construct_predict_s=ov_s, ir_reused_on_second_construct=(snapshot == snapshot2),
    )
    del det_cpu, det_ov, det_ov2

    # ---------------------------------------------------------------- 5 -----
    env["PYTHONIOENCODING"] = "utf-8"
    server = subprocess.Popen(
        [sys.executable, "-m", "yolf", "serve",
         "--host", "127.0.0.1", "--port", str(PORT),
         "--model", str(pt), "--device", "cpu"],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
    )
    try:
        base = f"http://127.0.0.1:{PORT}"
        health = None
        deadline = time.time() + 300
        while time.time() < deadline:
            if server.poll() is not None:
                break
            try:
                with urllib.request.urlopen(base + "/health", timeout=5) as resp:
                    health = json.loads(resp.read().decode())
                break
            except Exception:
                time.sleep(2)
        if not health:
            record("server_cpu_sync", False, reason="server never became healthy")

        info = json.loads(urllib.request.urlopen(base + "/info", timeout=30).read().decode())
        payload = json.dumps(
            {"image_base64": base64.b64encode(Path(bus).read_bytes()).decode(), "confidence": 0.25}
        ).encode()
        req = urllib.request.Request(
            base + "/predict", data=payload, headers={"Content-Type": "application/json"}
        )
        started = time.perf_counter()
        with urllib.request.urlopen(req, timeout=600) as resp:
            pred = json.loads(resp.read().decode())
        predict_s = round(time.perf_counter() - started, 1)

        model_synced = (
            health.get("model") == str(pt)
            and info.get("model") == str(pt)
            and health.get("device") == "cpu"
        )
        record(
            "server_cpu_sync",
            bool(pred.get("total_detections", 0) > 0) and model_synced,
            health_model=health.get("model"), info_model=info.get("model"),
            device=health.get("device"), detections=pred.get("total_detections"),
            variant=pred.get("variant"), predict_s=predict_s,
        )
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except Exception:
            server.kill()

    # ------------------------------------------------------------ report ----
    ok = all(s["ok"] for s in report["steps"])
    report["summary"] = {"steps_ok": sum(1 for s in report["steps"] if s["ok"]),
                         "steps_total": len(report["steps"])}
    write_report()
    print(f"SUMMARY: {report['summary']['steps_ok']}/{report['summary']['steps_total']} ok")
    if not ok:
        return 1
    shutil.rmtree(workdir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
