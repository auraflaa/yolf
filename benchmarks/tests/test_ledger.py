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

"""Tests for the append-only benchmark ledger."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.ledger import (
    LedgerError,
    LedgerIntegrityError,
    append_entry,
    entry_digest,
    find_entry,
    latest_entries,
    ledger_path,
    read_entries,
    summarize_entry,
    verify_entries,
    verify_ledger,
)
from benchmarks.provenance import canonical_json


class LedgerTestCase(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.ledger = Path(self._tmp.name) / "ledger.jsonl"

    def append(self, run_id, **fields):
        record = {"run_id": run_id, "status": "development"}
        record.update(fields)
        return append_entry(record, self.ledger)

    def rewrite(self, entries):
        self.ledger.write_text(
            "\n".join(canonical_json(entry) for entry in entries) + "\n",
            encoding="utf-8",
        )


class TestLedgerAppend(LedgerTestCase):

    def test_missing_ledger_reads_as_empty(self):
        self.assertEqual(read_entries(self.ledger), [])
        self.assertEqual(verify_ledger(self.ledger)["entries"], 0)
        self.assertTrue(verify_ledger(self.ledger)["ok"])

    def test_entries_are_sequential_and_chained(self):
        first = self.append("run-1", metrics={"mAP": 0.1})
        second = self.append("run-2", metrics={"mAP": 0.2})

        self.assertEqual(first["sequence"], 1)
        self.assertIsNone(first["previous_sha256"])
        self.assertEqual(second["sequence"], 2)
        self.assertEqual(second["previous_sha256"], first["entry_sha256"])
        self.assertTrue(second["created_at"].endswith("Z"))

        report = verify_ledger(self.ledger)
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(report["entries"], 2)
        self.assertEqual(report["last_sha256"], second["entry_sha256"])

    def test_duplicate_run_id_is_rejected(self):
        self.append("run-1")
        with self.assertRaises(LedgerError):
            self.append("run-1")
        self.assertEqual(len(read_entries(self.ledger)), 1)

    def test_duplicate_can_be_explicitly_allowed(self):
        first = self.append("run-1")
        second = append_entry(
            {"run_id": "run-1", "status": "historical"},
            self.ledger,
            allow_duplicate=True,
        )
        self.assertEqual(second["sequence"], 2)
        self.assertEqual(second["previous_sha256"], first["entry_sha256"])

    def test_record_requires_run_id(self):
        with self.assertRaises(LedgerError):
            append_entry({"status": "development"}, self.ledger)

    def test_non_dict_record_is_rejected(self):
        with self.assertRaises(TypeError):
            append_entry(["not", "a", "dict"], self.ledger)

    def test_refuses_to_append_to_corrupt_ledger(self):
        self.append("run-1")
        self.ledger.write_text('{"run_id": "run-1"\n', encoding="utf-8")
        with self.assertRaises(LedgerIntegrityError):
            self.append("run-2")

    def test_digest_excludes_the_digest_field(self):
        entry = {"run_id": "run-1", "sequence": 1}
        baseline = entry_digest(entry)
        entry["entry_sha256"] = "anything"
        self.assertEqual(entry_digest(entry), baseline)

    def test_environment_selects_default_ledger(self):
        with patch.dict(
            os.environ, {"YOLF_BENCHMARK_LEDGER": str(self.ledger)}
        ):
            self.assertEqual(ledger_path(), self.ledger)
            append_entry({"run_id": "env-run"}, None)
        self.assertEqual(find_entry("env-run", self.ledger)["run_id"], "env-run")


class TestLedgerVerification(LedgerTestCase):

    def test_tampered_metric_breaks_the_entry_digest(self):
        first = self.append("run-1", metrics={"mAP": 0.5})
        self.append("run-2", metrics={"mAP": 0.6})

        entries = read_entries(self.ledger)
        entries[0]["metrics"]["mAP"] = 0.9
        self.rewrite(entries)

        report = verify_ledger(self.ledger)
        self.assertFalse(report["ok"])
        self.assertTrue(
            any("entry_sha256" in error for error in report["errors"]),
            report["errors"],
        )
        self.assertNotEqual(entry_digest(entries[0]), first["entry_sha256"])

    def test_deleted_entry_breaks_the_chain(self):
        self.append("run-1")
        self.append("run-2")
        self.append("run-3")

        lines = self.ledger.read_text(encoding="utf-8").splitlines()
        self.ledger.write_text("\n".join([lines[0], lines[2]]) + "\n", encoding="utf-8")

        report = verify_ledger(self.ledger)
        self.assertFalse(report["ok"])
        self.assertTrue(
            any("sequence" in error for error in report["errors"]),
            report["errors"],
        )
        self.assertTrue(
            any("previous_sha256" in error for error in report["errors"]),
            report["errors"],
        )

    def test_recomputed_digest_still_fails_on_previous_link(self):
        self.append("run-1")
        self.append("run-2")

        # An attacker who edits the first entry and recomputes its digest can
        # still not hide the edit: the second entry's previous link now points
        # at a digest that no longer exists in the file.
        entries = read_entries(self.ledger)
        entries[0]["status"] = "historical"
        entries[0]["entry_sha256"] = entry_digest(entries[0])
        self.rewrite(entries)

        report = verify_ledger(self.ledger)
        self.assertFalse(report["ok"])
        self.assertTrue(
            any("previous_sha256" in error for error in report["errors"]),
            report["errors"],
        )

    def test_invalid_json_is_reported(self):
        self.ledger.write_text("{not json}\n", encoding="utf-8")
        report = verify_ledger(self.ledger)
        self.assertFalse(report["ok"])
        self.assertEqual(report["entries"], 0)
        self.assertTrue(report["errors"])

    def test_non_object_entry_is_reported(self):
        self.ledger.write_text("[1, 2, 3]\n", encoding="utf-8")
        report = verify_ledger(self.ledger)
        self.assertFalse(report["ok"])
        self.assertIn("JSON object", report["errors"][0])

    def test_verify_entries_accepts_empty_list(self):
        report = verify_entries([])
        self.assertTrue(report["ok"])
        self.assertIsNone(report["last_sha256"])


class TestLedgerQueries(LedgerTestCase):

    def test_find_latest_and_summary(self):
        self.append(
            "run-1",
            dataset={"name": "visdrone", "split": "val", "images": 4},
            method={"name": "yolf", "variant": "base"},
            metrics={
                "mAP": 0.25,
                "mAP50": 0.4,
                "mAP75": 0.2,
                "latency_ms": {"mean": 12.5},
            },
        )
        self.append("run-2")

        found = find_entry("run-1", self.ledger)
        self.assertEqual(found["run_id"], "run-1")
        self.assertIsNone(find_entry("absent", self.ledger))

        latest = latest_entries(1, self.ledger)
        self.assertEqual([entry["run_id"] for entry in latest], ["run-2"])
        self.assertEqual(latest_entries(0, self.ledger), [])

        summary = summarize_entry(found)
        self.assertEqual(summary["run_id"], "run-1")
        self.assertEqual(summary["dataset"], "visdrone")
        self.assertEqual(summary["images"], 4)
        self.assertEqual(summary["method"], "yolf")
        self.assertEqual(summary["variant"], "base")
        self.assertEqual(summary["mAP"], 0.25)
        self.assertEqual(summary["latency_ms"], 12.5)

    def test_blank_lines_are_ignored(self):
        self.append("run-1")
        existing = self.ledger.read_text(encoding="utf-8")
        self.ledger.write_text("\n" + existing + "\n", encoding="utf-8")
        self.assertEqual(len(read_entries(self.ledger)), 1)
        self.assertTrue(verify_ledger(self.ledger)["ok"])


if __name__ == "__main__":
    unittest.main()
