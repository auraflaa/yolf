# Copyright 2026 Anonymous Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Append-only, hash-chained benchmark ledger.

Every completed (or failed) benchmark run gets exactly one line in
``benchmarks/ledger.jsonl``.  Each entry includes the SHA-256 of the previous
entry, so editing or deleting a historical result breaks the chain and is
reported by :func:`verify_ledger`.  The ledger is intentionally small: bulky
predictions live in the run directory and are referenced by hash.

This is tamper *evidence*, not tamper proofing.  Anyone can rewrite the whole
chain; the point is that a normal edit or accidental overwrite is detected.
Publish the ledger and its run artifacts together when results are cited.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List

from .provenance import canonical_json, sha256_json, utc_now

SCHEMA_VERSION = "1.0"
DEFAULT_LEDGER = Path(__file__).resolve().parent / "ledger.jsonl"


class LedgerError(Exception):
    """Base error for ledger operations."""


class LedgerIntegrityError(LedgerError):
    """Raised when the ledger cannot be parsed or its hash chain is broken."""


def ledger_path(path: os.PathLike[str] | str | None = None) -> Path:
    """Resolve the ledger path from an argument, the environment, or the repo."""
    if path is not None:
        return Path(path)
    override = os.environ.get("YOLF_BENCHMARK_LEDGER")
    if override:
        return Path(override)
    return DEFAULT_LEDGER


def read_entries(
    path: os.PathLike[str] | str | None = None,
) -> List[Dict[str, Any]]:
    """Read and parse every entry.  Blank lines are ignored."""
    ledger = ledger_path(path)
    if not ledger.exists():
        return []

    entries: List[Dict[str, Any]] = []
    with ledger.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                entry = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise LedgerIntegrityError(
                    f"{ledger}:{line_number}: invalid JSON ({exc})"
                ) from exc
            if not isinstance(entry, dict):
                raise LedgerIntegrityError(
                    f"{ledger}:{line_number}: entry must be a JSON object"
                )
            entries.append(entry)
    return entries


def entry_digest(entry: Dict[str, Any]) -> str:
    """Hash an entry body, excluding the digest field itself."""
    body = {key: value for key, value in entry.items() if key != "entry_sha256"}
    return sha256_json(body)


def verify_entries(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Verify sequence numbers, the previous-hash chain, and entry digests."""
    errors: List[str] = []
    previous: str | None = None

    for expected_sequence, entry in enumerate(entries, start=1):
        run_id = entry.get("run_id", "<unknown>")
        sequence = entry.get("sequence")
        if sequence != expected_sequence:
            errors.append(
                f"entry {expected_sequence} ({run_id}): sequence is "
                f"{sequence!r}, expected {expected_sequence}"
            )

        if entry.get("previous_sha256") != previous:
            errors.append(
                f"entry {expected_sequence} ({run_id}): previous_sha256 does "
                "not match the preceding entry"
            )

        recorded_digest = entry.get("entry_sha256")
        computed_digest = entry_digest(entry)
        if recorded_digest != computed_digest:
            errors.append(
                f"entry {expected_sequence} ({run_id}): entry_sha256 does not "
                "match the entry contents"
            )

        previous = recorded_digest or computed_digest

    return {
        "ok": not errors,
        "entries": len(entries),
        "last_sha256": previous,
        "errors": errors,
    }


def verify_ledger(
    path: os.PathLike[str] | str | None = None,
) -> Dict[str, Any]:
    """Verify the ledger at ``path``, returning a machine-readable report."""
    ledger = ledger_path(path)
    try:
        entries = read_entries(ledger)
    except LedgerIntegrityError as exc:
        return {
            "ok": False,
            "ledger": str(ledger),
            "entries": 0,
            "errors": [str(exc)],
        }
    report = verify_entries(entries)
    report["ledger"] = str(ledger)
    return report


@contextmanager
def _exclusive_lock(target: Path) -> Iterator[None]:
    """Best-effort cross-process lock for the append operation."""
    lock_path = target.with_name(target.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        try:
            if os.name == "nt":
                import msvcrt

                os.lseek(descriptor, 0, os.SEEK_SET)
                msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(descriptor, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(descriptor)


def append_entry(
    record: Dict[str, Any],
    path: os.PathLike[str] | str | None = None,
    *,
    allow_duplicate: bool = False,
) -> Dict[str, Any]:
    """Append one run record, linking it to the previous entry.

    The caller supplies the semantic fields (``run_id``, ``status``,
    ``metrics``, ...); this function adds ``sequence``, ``previous_sha256``,
    ``entry_sha256``, and a timestamp when missing.
    """
    if not isinstance(record, dict):
        raise TypeError("ledger record must be a dict")
    ledger = ledger_path(path)
    ledger.parent.mkdir(parents=True, exist_ok=True)

    with _exclusive_lock(ledger):
        entries = read_entries(ledger)
        report = verify_entries(entries)
        if not report["ok"]:
            raise LedgerIntegrityError(
                "refusing to append to a corrupt ledger: "
                + "; ".join(report["errors"])
            )

        run_id = record.get("run_id")
        if not run_id:
            raise LedgerError("ledger record requires a non-empty 'run_id'")
        if any(entry.get("run_id") == run_id for entry in entries):
            if not allow_duplicate:
                raise LedgerError(f"run_id {run_id!r} is already in the ledger")

        entry = dict(record)
        entry.setdefault("schema_version", SCHEMA_VERSION)
        entry.setdefault("created_at", utc_now())
        entry["sequence"] = len(entries) + 1
        entry["previous_sha256"] = (
            entries[-1].get("entry_sha256") if entries else None
        )
        entry.pop("entry_sha256", None)
        entry["entry_sha256"] = entry_digest(entry)

        line = canonical_json(entry)
        with ledger.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return entry


def find_entry(
    run_id: str, path: os.PathLike[str] | str | None = None
) -> Dict[str, Any] | None:
    for entry in read_entries(path):
        if entry.get("run_id") == run_id:
            return entry
    return None


def latest_entries(
    count: int = 10, path: os.PathLike[str] | str | None = None
) -> List[Dict[str, Any]]:
    entries = read_entries(path)
    if count <= 0:
        return []
    return entries[-count:]


def summarize_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten an entry into the fields normally shown in a results table."""
    metrics = entry.get("metrics") or {}
    dataset = entry.get("dataset") or {}
    method = entry.get("method") or {}
    return {
        "run_id": entry.get("run_id"),
        "sequence": entry.get("sequence"),
        "created_at": entry.get("created_at"),
        "status": entry.get("status"),
        "dataset": dataset.get("name"),
        "split": dataset.get("split"),
        "method": method.get("name") or method.get("variant"),
        "variant": method.get("variant"),
        "images": dataset.get("images"),
        "mAP": metrics.get("mAP"),
        "mAP50": metrics.get("mAP50"),
        "mAP75": metrics.get("mAP75"),
        "latency_ms": (metrics.get("latency_ms") or {}).get("mean"),
    }
