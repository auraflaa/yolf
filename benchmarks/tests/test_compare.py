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

"""Tests for comparability checks and metric comparisons."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks import compare
from benchmarks.ledger import append_entry


def _entry(
    run_id,
    *,
    dataset="visdrone",
    split="val",
    manifest="manifest-1",
    mode="map",
    eval_iou=0.5,
    protocol_sha="protocol-1",
    protocol_name="frozen",
    status="current",
    values=None,
    interval=(0.4, 0.6),
    compute=10.0,
    compute_available=None,
):
    if values is None:
        values = {"mAP": 0.5, "mAP50": 0.6, "mAP75": 0.4}
    metrics = dict(values)
    if interval is not None:
        metrics["uncertainty"] = {
            "unit": "image",
            "method": "percentile",
            "metrics": {
                name: {
                    "estimate": value,
                    "lower": interval[0],
                    "upper": interval[1],
                }
                for name, value in values.items()
            },
        }
    if compute_available is False or compute is None:
        metrics["compute"] = {
            "available": False,
            "reason": "no pipeline compute counters",
        }
    else:
        metrics["compute"] = {
            "available": True,
            "detector_patches_per_image": {"mean": compute},
        }
    return {
        "run_id": run_id,
        "status": status,
        "dataset": {
            "name": dataset,
            "split": split,
            "manifest_sha256": manifest,
            "images": 10,
        },
        "method": {"name": f"method-{run_id}"},
        "evaluation": {
            "mode": mode,
            "eval_iou": eval_iou,
            "label_namespace": "coco",
        },
        "protocol": (
            None
            if protocol_sha is None
            else {"name": protocol_name, "sha256": protocol_sha}
        ),
        "metrics": metrics,
    }


class TestCompareEntries(unittest.TestCase):

    def test_comparable_runs_have_no_warnings(self):
        first = _entry("a", values={"mAP": 0.6, "mAP50": 0.7, "mAP75": 0.5})
        second = _entry("b", values={"mAP": 0.5, "mAP50": 0.6, "mAP75": 0.4})
        result = compare.compare_entries(first, second)

        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["warnings"], [])
        self.assertAlmostEqual(result["metrics"]["mAP"]["delta"], 0.1)
        self.assertAlmostEqual(result["metrics"]["mAP"]["relative"], 0.2)
        self.assertTrue(result["metrics"]["mAP"]["ci_overlap"])
        self.assertEqual(result["compute"]["ratio"], 1.0)
        self.assertIn("not a hypothesis test", result["caveat"])

    def test_metric_intervals_can_be_separated(self):
        first = _entry("a", values={"mAP": 0.8}, interval=(0.7, 0.9))
        second = _entry("b", values={"mAP": 0.2}, interval=(0.1, 0.3))
        result = compare.compare_entries(first, second)
        self.assertFalse(result["metrics"]["mAP"]["ci_overlap"])

    def test_missing_interval_is_unknown(self):
        first = _entry("a", values={"mAP": 0.8}, interval=None)
        second = _entry("b", values={"mAP": 0.2}, interval=None)
        result = compare.compare_entries(first, second)
        self.assertIsNone(result["metrics"]["mAP"]["ci_overlap"])

    def test_ap_mode_compares_ap_metrics(self):
        values_a = {"AP": 0.5, "precision": 0.6, "recall": 0.4, "f1": 0.48}
        values_b = {"AP": 0.4, "precision": 0.5, "recall": 0.3, "f1": 0.38}
        first = _entry("a", mode="ap", values=values_a)
        second = _entry("b", mode="ap", values=values_b)
        result = compare.compare_entries(first, second)
        self.assertIn("AP", result["metrics"])
        self.assertNotIn("mAP", result["metrics"])
        self.assertAlmostEqual(result["metrics"]["AP"]["delta"], 0.1)

    def test_dataset_mismatch_is_an_error(self):
        first = _entry("a")
        second = _entry("b", dataset="dota")
        result = compare.compare_entries(first, second)
        self.assertFalse(result["ok"])
        self.assertTrue(
            any("dataset name differs" in error for error in result["errors"])
        )

    def test_split_mismatch_is_an_error(self):
        first = _entry("a")
        second = _entry("b", split="test")
        result = compare.compare_entries(first, second)
        self.assertTrue(
            any("dataset split differs" in error for error in result["errors"])
        )

    def test_manifest_mismatch_is_an_error_by_default(self):
        first = _entry("a")
        second = _entry("b", manifest="manifest-2")
        result = compare.compare_entries(first, second)
        self.assertTrue(
            any(
                "dataset manifest_sha256 differs" in error
                for error in result["errors"]
            )
        )

    def test_manifest_mismatch_can_be_downgraded(self):
        first = _entry("a")
        second = _entry("b", manifest="manifest-2")
        result = compare.compare_entries(
            first, second, allow_different_samples=True
        )
        self.assertTrue(result["ok"])
        self.assertTrue(
            any("samples are not paired" in warning for warning in result["warnings"])
        )

    def test_evaluation_mismatch_is_an_error(self):
        first = _entry("a")
        second = _entry("b", eval_iou=0.75)
        result = compare.compare_entries(first, second)
        self.assertTrue(
            any("evaluation eval_iou differs" in error for error in result["errors"])
        )

    def test_protocol_mismatch_is_an_error_by_default(self):
        first = _entry("a")
        second = _entry("b", protocol_sha="protocol-2", protocol_name="other")
        result = compare.compare_entries(first, second)
        self.assertTrue(
            any("protocol differs" in error for error in result["errors"])
        )

    def test_protocol_mismatch_can_be_downgraded(self):
        first = _entry("a")
        second = _entry("b", protocol_sha="protocol-2", protocol_name="other")
        result = compare.compare_entries(
            first, second, allow_different_protocols=True
        )
        self.assertTrue(result["ok"])
        self.assertTrue(
            any("protocol differs" in warning for warning in result["warnings"])
        )

    def test_missing_protocol_is_an_error_by_default(self):
        first = _entry("a", protocol_sha=None)
        second = _entry("b")
        result = compare.compare_entries(first, second)
        self.assertTrue(
            any("no frozen protocol" in error for error in result["errors"])
        )

    def test_missing_protocol_can_be_downgraded(self):
        first = _entry("a", protocol_sha=None)
        second = _entry("b", protocol_sha=None)
        result = compare.compare_entries(
            first, second, allow_different_protocols=True
        )
        self.assertTrue(result["ok"])
        self.assertTrue(
            any("no frozen protocol" in warning for warning in result["warnings"])
        )

    def test_non_current_run_is_a_warning(self):
        first = _entry("a", status="development")
        second = _entry("b")
        result = compare.compare_entries(first, second)
        self.assertTrue(result["ok"])
        self.assertTrue(
            any("'development'" in warning for warning in result["warnings"])
        )

    def test_unmatched_compute_is_a_warning(self):
        first = _entry("a", compute=10.0)
        second = _entry("b", compute=20.0)
        result = compare.compare_entries(first, second)
        self.assertTrue(result["ok"])
        self.assertAlmostEqual(result["compute"]["ratio"], 0.5)
        self.assertTrue(
            any("compute is not matched" in warning for warning in result["warnings"])
        )

    def test_balanced_compute_has_no_warning(self):
        first = _entry("a", compute=10.0)
        second = _entry("b", compute=12.0)
        result = compare.compare_entries(first, second)
        self.assertFalse(
            any("compute is not matched" in warning for warning in result["warnings"])
        )

    def test_missing_compute_is_a_warning(self):
        first = _entry("a", compute=None)
        second = _entry("b", compute=None)
        result = compare.compare_entries(first, second)
        self.assertTrue(
            any(
                "compute counters are missing" in warning
                for warning in result["warnings"]
            )
        )

    def test_format_marks_incomparable_runs(self):
        first = _entry("a")
        second = _entry("b", dataset="dota")
        result = compare.compare_entries(first, second)
        text = compare.format_comparison(result)
        self.assertIn("INCOMPARABLE", text)
        self.assertIn("Incompatibilities:", text)
        self.assertIn("Caveat:", text)


class TestCompareCli(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.ledger = self.root / "ledger.jsonl"

    def _append(self, entry):
        entry = dict(entry)
        entry.setdefault("run_dir", str(self.root / "runs" / entry["run_id"]))
        return append_entry(entry, self.ledger)

    def _main(self, *args):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = compare.main(list(args))
        return code, stdout.getvalue(), stderr.getvalue()

    def test_cli_reports_comparable_runs(self):
        self._append(_entry("a"))
        self._append(_entry("b", values={"mAP": 0.6, "mAP50": 0.7, "mAP75": 0.5}))
        code, output, _ = self._main(
            "a", "b", "--ledger", str(self.ledger)
        )
        self.assertEqual(code, 0)
        self.assertIn("COMPARABLE", output)
        self.assertIn("Comparison: a vs b", output)

    def test_cli_json_output(self):
        self._append(_entry("a"))
        self._append(_entry("b"))
        code, output, _ = self._main(
            "a", "b", "--ledger", str(self.ledger), "--json"
        )
        self.assertEqual(code, 0)
        payload = json.loads(output)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["first"]["run_id"], "a")

    def test_cli_returns_nonzero_for_incomparable_runs(self):
        self._append(_entry("a"))
        self._append(_entry("b", dataset="dota"))
        code, output, _ = self._main(
            "a", "b", "--ledger", str(self.ledger)
        )
        self.assertEqual(code, 1)
        self.assertIn("INCOMPARABLE", output)

    def test_cli_reports_missing_run_ids(self):
        self._append(_entry("a"))
        code, _, error = self._main(
            "a", "absent", "--ledger", str(self.ledger)
        )
        self.assertEqual(code, 1)
        self.assertIn("run_id not found", error)

    def test_cli_uses_run_document_protocol_fallback(self):
        run_dir = self.root / "runs" / "a"
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text(
            json.dumps(
                {
                    "protocol": {
                        "name": "frozen",
                        "sha256": "protocol-1",
                    }
                }
            ),
            encoding="utf-8",
        )
        first = self._append(_entry("a", protocol_sha=None))
        second = self._append(_entry("b"))
        self.assertIsNone(first["protocol"])
        self.assertEqual(second["protocol"]["sha256"], "protocol-1")

        code, output, _ = self._main(
            "a", "b", "--ledger", str(self.ledger)
        )
        self.assertEqual(code, 0, output)
        self.assertIn("COMPARABLE", output)


if __name__ == "__main__":
    unittest.main()
