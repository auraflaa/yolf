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

"""Command-line entry point for the benchmark harness."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .ledger import (
    DEFAULT_LEDGER,
    find_entry,
    ledger_path,
    read_entries,
    summarize_entry,
    verify_ledger,
)


def _format_value(value, width: int, digits: int = 4) -> str:
    if value is None:
        return "-".rjust(width)
    if isinstance(value, float):
        return f"{value:.{digits}f}".rjust(width)
    return str(value)[:width].rjust(width)


def _cmd_run(argv: Sequence[str]) -> int:
    from .run import main as run_main

    return run_main(argv)


def _cmd_verify(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks verify",
        description="Verify the append-only ledger hash chain.",
    )
    parser.add_argument("--ledger", default=None, help="Ledger path")
    parser.add_argument("--json", action="store_true", help="Emit JSON")
    args = parser.parse_args(list(argv))

    report = verify_ledger(ledger_path(args.ledger))
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        state = "OK" if report["ok"] else "FAILED"
        print(f"Ledger: {report.get('ledger')}")
        print(f"Status: {state}")
        print(f"Entries: {report.get('entries', 0)}")
        for error in report.get("errors", []):
            print(f"  - {error}")
    return 0 if report["ok"] else 1


def _cmd_list(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks list",
        description="List recent benchmark ledger entries.",
    )
    parser.add_argument("--ledger", default=None, help="Ledger path")
    parser.add_argument("--limit", type=int, default=20, help="Rows to show (default: 20)")
    parser.add_argument("--json", action="store_true", help="Emit JSON")
    args = parser.parse_args(list(argv))

    entries = read_entries(ledger_path(args.ledger))
    if args.limit > 0:
        entries = entries[-args.limit :]
    rows = [summarize_entry(entry) for entry in entries]

    if args.json:
        print(json.dumps(rows, indent=2, sort_keys=True))
        return 0

    if not rows:
        print("No ledger entries yet.")
        return 0

    print(
        f"{'seq':>4} {'status':<11} {'dataset':<12} {'split':<6} "
        f"{'method':<14} {'images':>6} {'mAP':>8} {'mAP50':>8} {'ms':>9}  run_id"
    )
    print("-" * 110)
    for row in rows:
        print(
            f"{row['sequence']:>4} {str(row['status']):<11} "
            f"{str(row['dataset']):<12} {str(row['split']):<6} "
            f"{str(row['method']):<14} "
            f"{_format_value(row['images'], 6, 0)} "
            f"{_format_value(row['mAP'], 8)} "
            f"{_format_value(row['mAP50'], 8)} "
            f"{_format_value(row['latency_ms'], 9, 1)}  {row['run_id']}"
        )
    return 0


def _cmd_compare(argv: Sequence[str]) -> int:
    from .compare import main as compare_main

    return compare_main(argv)


def _cmd_show(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks show",
        description="Show one ledger entry by run id.",
    )
    parser.add_argument("run_id", help="Run identifier")
    parser.add_argument("--ledger", default=None, help="Ledger path")
    args = parser.parse_args(list(argv))

    entry = find_entry(args.run_id, ledger_path(args.ledger))
    if entry is None:
        print(f"run_id not found: {args.run_id}", file=sys.stderr)
        return 1
    print(json.dumps(entry, indent=2, sort_keys=True))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    forwarded = list(argv) if argv is not None else sys.argv[1:]
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks",
        description="Reproducible YOLF benchmark harness and result ledger.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=["run", "verify", "list", "show", "compare"],
        help="Subcommand (default: show this help)",
    )
    parser.add_argument(
        "arguments",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to the subcommand",
    )
    args = parser.parse_args(forwarded)

    if args.command is None:
        parser.print_help()
        print(f"\nDefault ledger: {DEFAULT_LEDGER}")
        return 0

    commands = {
        "run": _cmd_run,
        "verify": _cmd_verify,
        "list": _cmd_list,
        "show": _cmd_show,
        "compare": _cmd_compare,
    }
    return commands[args.command](args.arguments)


if __name__ == "__main__":
    raise SystemExit(main())
