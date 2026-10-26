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

"""Tests for manifests, prediction normalisation, evaluation, and CLI runs."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks import __main__ as benchmark_cli
from benchmarks import run as benchmark_run
from benchmarks.ledger import read_entries, verify_ledger
from benchmarks.provenance import sha256_file, sha256_json


def _write_json(path, value, *, bom=False):
    path.write_text(
        json.dumps(value),
        encoding="utf-8-sig" if bom else "utf-8",
    )


def _perfect_groundtruth(count):
    return {
        f"img{index}.jpg": [
            {
                "label": "car",
                "bbox": [10.0 + index, 20.0, 30.0, 40.0],
            }
        ]
        for index in range(count)
    }


def _perfect_predictions(groundtruth, *, score=0.9):
    return {
        image: [
            {
                "label": box["label"],
                "bbox": box["bbox"],
                "score": score,
            }
            for box in boxes
        ]
        for image, boxes in groundtruth.items()
    }


class TestImageManifest(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "images"
        self.root.mkdir()
        (self.root / "b.png").write_bytes(b"bb")
        (self.root / "a.jpg").write_bytes(b"a")
        (self.root / "notes.txt").write_text("ignore me", encoding="utf-8")
        nested = self.root / "nested"
        nested.mkdir()
        (nested / "c.JPG").write_bytes(b"ccc")
        (nested / "d.webp").write_bytes(b"dddd")

    def test_files_are_sorted_and_hashed(self):
        manifest = benchmark_run.build_image_manifest(self.root)

        self.assertEqual(
            [entry["path"] for entry in manifest["files"]],
            ["a.jpg", "b.png", "nested/c.JPG", "nested/d.webp"],
        )
        self.assertEqual(manifest["population_size"], 4)
        self.assertEqual(manifest["selected_count"], 4)
        self.assertEqual(manifest["sampling"]["method"], "full")
        for entry in manifest["files"]:
            self.assertEqual(
                entry["sha256"],
                sha256_file(self.root / entry["path"]),
            )
            self.assertEqual(
                entry["bytes"],
                (self.root / entry["path"]).stat().st_size,
            )
        self.assertEqual(
            manifest["sha256"],
            sha256_json({"algorithm": "sha256", "files": manifest["files"]}),
        )

    def test_manifest_is_deterministic(self):
        first = benchmark_run.build_image_manifest(self.root, seed=11)
        second = benchmark_run.build_image_manifest(self.root, seed=11)
        self.assertEqual(first, second)

    def test_sampling_is_seeded_and_clamped(self):
        first = benchmark_run.build_image_manifest(
            self.root, sample_size=2, seed=7
        )
        second = benchmark_run.build_image_manifest(
            self.root, sample_size=2, seed=7
        )
        self.assertEqual(first, second)
        self.assertEqual(first["selected_count"], 2)
        self.assertEqual(first["population_size"], 4)
        self.assertEqual(
            first["sampling"]["method"], "random_without_replacement"
        )
        self.assertEqual(first["sampling"]["seed"], 7)

        oversized = benchmark_run.build_image_manifest(
            self.root, sample_size=99, seed=7
        )
        self.assertEqual(oversized["selected_count"], 4)

    def test_sampling_requires_positive_size(self):
        with self.assertRaises(ValueError):
            benchmark_run.build_image_manifest(self.root, sample_size=0)

    def test_optional_image_hashing(self):
        manifest = benchmark_run.build_image_manifest(
            self.root, hash_images=False
        )
        self.assertFalse(manifest["hash_images"])
        self.assertTrue(
            all("sha256" not in entry for entry in manifest["files"])
        )
        self.assertEqual(
            manifest["sha256"],
            sha256_json({"algorithm": "sha256", "files": manifest["files"]}),
        )

    def test_empty_directory_is_rejected(self):
        empty = Path(self._tmp.name) / "empty"
        empty.mkdir()
        with self.assertRaises(ValueError):
            benchmark_run.build_image_manifest(empty)

    def test_missing_directory_is_rejected(self):
        with self.assertRaises(FileNotFoundError):
            benchmark_run.build_image_manifest(
                Path(self._tmp.name) / "does-not-exist"
            )


class TestGroundtruthManifest(unittest.TestCase):

    def test_manifest_from_groundtruth_keys(self):
        groundtruth = {f"img{index}.jpg": [] for index in range(6)}
        manifest = benchmark_run.manifest_from_groundtruth(
            groundtruth, sample_size=3, seed=5
        )
        self.assertEqual(manifest["selected_count"], 3)
        self.assertEqual(manifest["population_size"], 6)
        self.assertFalse(manifest["hash_images"])
        self.assertIsNone(manifest["images_dir"])
        self.assertEqual(
            [entry["path"] for entry in manifest["files"]],
            sorted(entry["path"] for entry in manifest["files"]),
        )
        self.assertEqual(
            manifest["sha256"],
            sha256_json(
                {
                    "algorithm": "groundtruth-keys",
                    "files": manifest["files"],
                }
            ),
        )


class TestAlignment(unittest.TestCase):

    def test_exact_and_basename_mapping(self):
        manifest = {
            "files": [
                {"path": "a.jpg"},
                {"path": "sub/b.jpg"},
                {"path": "c.jpg"},
            ]
        }
        groundtruth = {
            "a.jpg": [],
            "b.jpg": [],
            "unrelated.jpg": [],
        }
        mapping, missing, unmatched = (
            benchmark_run.align_manifest_to_groundtruth(manifest, groundtruth)
        )
        self.assertEqual(mapping, {"a.jpg": "a.jpg", "sub/b.jpg": "b.jpg"})
        self.assertEqual(missing, ["c.jpg"])
        self.assertEqual(unmatched, ["unrelated.jpg"])

    def test_ambiguous_basename_is_not_guessed(self):
        manifest = {"files": [{"path": "x/img.jpg"}]}
        groundtruth = {"one/img.jpg": [], "two/img.jpg": []}
        mapping, missing, unmatched = (
            benchmark_run.align_manifest_to_groundtruth(manifest, groundtruth)
        )
        self.assertEqual(mapping, {})
        self.assertEqual(missing, ["x/img.jpg"])
        self.assertEqual(unmatched, ["one/img.jpg", "two/img.jpg"])


class TestNormalisation(unittest.TestCase):

    def test_groundtruth_labels_are_canonicalised(self):
        normalized, renames = benchmark_run.normalize_groundtruth(
            {
                "img.jpg": [
                    {"label": "motorbike", "bbox": [1, 2, 3, 4]},
                ]
            }
        )
        self.assertEqual(normalized["img.jpg"][0]["label"], "motorcycle")
        self.assertEqual(renames, {"motorbike": 1})

    def test_groundtruth_canonicalisation_can_be_disabled(self):
        normalized, renames = benchmark_run.normalize_groundtruth(
            {"img.jpg": [{"label": "motorbike", "bbox": [1, 2, 3, 4]}]},
            canonicalize_labels=False,
        )
        self.assertEqual(normalized["img.jpg"][0]["label"], "motorbike")
        self.assertEqual(renames, {})

    def test_invalid_groundtruth_is_rejected(self):
        with self.assertRaises(ValueError):
            benchmark_run.normalize_groundtruth(
                {"img.jpg": [{"label": "car", "bbox": [1, 2, 3]}]}
            )
        with self.assertRaises(ValueError):
            benchmark_run.normalize_groundtruth(
                {"img.jpg": [{"label": "car", "bbox": [1, 2, -3, 4]}]}
            )
        with self.assertRaises(ValueError):
            benchmark_run.normalize_groundtruth(
                {"img.jpg": [{"bbox": [1, 2, 3, 4]}]}
            )

    def test_xywh_predictions_are_normalised(self):
        normalized, renames = benchmark_run.normalize_predictions(
            {
                "img.jpg": [
                    {"label": "motorbike", "bbox": [10, 20, 30, 40], "score": "0.5"}
                ]
            }
        )
        box = normalized["img.jpg"]["bounding_boxes"][0]
        self.assertEqual(box["label"], "motorcycle")
        self.assertEqual(box["bbox"], [10.0, 20.0, 30.0, 40.0])
        self.assertEqual(box["score"], 0.5)
        self.assertEqual(renames, {"motorbike": 1})

    def test_xyxy_box_field_is_converted_to_xywh(self):
        normalized, _ = benchmark_run.normalize_predictions(
            {
                "img.jpg": {
                    "bounding_boxes": [
                        {"label": "car", "box": [10, 20, 40, 60], "score": 0.7}
                    ],
                    "source": "external",
                }
            }
        )
        payload = normalized["img.jpg"]
        self.assertEqual(payload["source"], "external")
        self.assertEqual(
            payload["bounding_boxes"][0]["bbox"], [10.0, 20.0, 30.0, 40.0]
        )

    def test_prediction_bbox_format_is_validated(self):
        with self.assertRaises(ValueError):
            benchmark_run.normalize_predictions({}, bbox_format="yolo")

    def test_missing_prediction_fields_are_rejected(self):
        with self.assertRaises(ValueError):
            benchmark_run.normalize_predictions(
                {"img.jpg": [{"label": "car", "bbox": [1, 2, 3, 4]}]}
            )


class TestLatencyAndEvaluation(unittest.TestCase):

    def test_latency_summary(self):
        records = [
            {"ok": True, "latency_ms": 10.0},
            {"ok": True, "latency_ms": 20.0},
            {"ok": True, "latency_ms": 30.0},
            {"ok": False, "latency_ms": 999.0},
        ]
        summary = benchmark_run.summarize_latency(records)
        self.assertEqual(summary["count"], 3)
        self.assertAlmostEqual(summary["mean"], 20.0)
        self.assertAlmostEqual(summary["median"], 20.0)
        self.assertAlmostEqual(summary["p95"], 30.0)
        self.assertAlmostEqual(summary["min"], 10.0)
        self.assertAlmostEqual(summary["max"], 30.0)
        self.assertAlmostEqual(summary["images_per_second"], 50.0)

    def test_empty_latency_summary(self):
        summary = benchmark_run.summarize_latency([])
        self.assertEqual(summary["count"], 0)
        for key in ("mean", "median", "p95", "min", "max", "images_per_second"):
            self.assertIsNone(summary[key])

    def test_latency_bootstrap_interval(self):
        records = [
            {"ok": True, "latency_ms": 10.0} for _ in range(10)
        ]
        summary = benchmark_run.summarize_latency(
            records, bootstrap=25, confidence=0.9, seed=4
        )
        uncertainty = summary["uncertainty"]
        self.assertEqual(uncertainty["unit"], "image")
        self.assertEqual(uncertainty["n_resamples"], 25)
        self.assertEqual(uncertainty["seed"], 4)
        for name in ("mean", "median", "p95"):
            interval = uncertainty["metrics"][name]
            self.assertEqual(interval["estimate"], 10.0)
            self.assertEqual(interval["lower"], 10.0)
            self.assertEqual(interval["upper"], 10.0)

    def test_latency_without_bootstrap_has_no_uncertainty(self):
        summary = benchmark_run.summarize_latency(
            [{"ok": True, "latency_ms": 1.0}]
        )
        self.assertNotIn("uncertainty", summary)

    def test_compute_summary(self):
        records = [
            {
                "ok": True,
                "tiles_evaluated": 1,
                "zoom_crops": 2,
                "total_patches": 3,
                "pixels_processed": 100,
                "pixel_amplification": 1.5,
            },
            {
                "ok": True,
                "tiles_evaluated": 1,
                "zoom_crops": 2,
                "total_patches": 3,
                "pixels_processed": 100,
                "pixel_amplification": 1.5,
            },
            {
                "ok": False,
                "total_patches": 999,
                "pixels_processed": 999,
            },
        ]
        summary = benchmark_run.summarize_compute(records)
        self.assertTrue(summary["available"])
        self.assertEqual(summary["images"], 2)
        self.assertEqual(summary["detector_patches_total"], 6)
        self.assertEqual(summary["detector_patches_per_image"]["mean"], 3.0)
        self.assertEqual(summary["detector_patches_per_image"]["median"], 3.0)
        self.assertEqual(summary["tiles_total"], 2)
        self.assertEqual(summary["zoom_crops_total"], 4)
        self.assertEqual(summary["pixels_processed_total"], 200)
        self.assertEqual(summary["pixel_amplification"]["mean"], 1.5)
        self.assertIn("not a compute budget", summary["note"])

    def test_compute_summary_without_counters(self):
        summary = benchmark_run.summarize_compute(
            [{"ok": True, "latency_ms": 3.0}]
        )
        self.assertFalse(summary["available"])
        self.assertIn("no pipeline compute counters", summary["reason"])

    def test_bootstrap_metrics_perfect_predictions(self):
        groundtruth = {
            "a.jpg": [{"label": "car", "bbox": [10, 20, 30, 40]}],
            "b.jpg": [{"label": "car", "bbox": [15, 25, 30, 40]}],
        }
        predictions = {
            image: {
                "bounding_boxes": [
                    {
                        "label": box["label"],
                        "bbox": box["bbox"],
                        "score": 0.9,
                    }
                    for box in boxes
                ]
            }
            for image, boxes in groundtruth.items()
        }
        metrics = benchmark_run.evaluate_predictions(
            predictions=predictions, groundtruth=groundtruth, mode="map"
        )
        result = benchmark_run.bootstrap_metrics(
            predictions=predictions,
            groundtruth=groundtruth,
            metrics=metrics,
            mode="map",
            eval_iou=0.5,
            n_resamples=20,
            confidence=0.9,
            seed=3,
        )
        self.assertTrue(result["enabled"])
        self.assertEqual(result["unit"], "image")
        self.assertEqual(result["method"], "percentile")
        self.assertEqual(result["n_resamples"], 20)
        self.assertEqual(result["seed"], 3)
        for name in ("mAP", "mAP50", "mAP75"):
            interval = result["metrics"][name]
            self.assertEqual(interval["lower"], 1.0)
            self.assertEqual(interval["upper"], 1.0)
        self.assertIn("not detections", result["caveat"])

    def test_bootstrap_metrics_needs_two_images(self):
        groundtruth = {"a.jpg": [{"label": "car", "bbox": [10, 20, 30, 40]}]}
        result = benchmark_run.bootstrap_metrics(
            predictions={},
            groundtruth=groundtruth,
            metrics={"mAP": 0.0, "mAP50": 0.0, "mAP75": 0.0},
            mode="map",
            eval_iou=0.5,
            n_resamples=20,
        )
        self.assertFalse(result["enabled"])
        self.assertIn("at least two", result["reason"])

    def test_bootstrap_metrics_disabled(self):
        result = benchmark_run.bootstrap_metrics(
            predictions={},
            groundtruth={"a.jpg": [], "b.jpg": []},
            metrics={"mAP": 0.0},
            mode="map",
            eval_iou=0.5,
            n_resamples=0,
        )
        self.assertFalse(result["enabled"])
        self.assertEqual(result["n_resamples"], 0)

    def test_perfect_predictions_score_one(self):
        # A 10x10 box is COCO-small, so the size metrics have a small GT.
        groundtruth = {"img.jpg": [{"label": "car", "bbox": [10, 20, 10, 10]}]}
        predictions = {
            "img.jpg": {
                "bounding_boxes": [
                    {"label": "car", "bbox": [10, 20, 10, 10], "score": 0.9}
                ]
            }
        }
        metrics = benchmark_run.evaluate_predictions(
            predictions=predictions,
            groundtruth=groundtruth,
            mode="map",
            size_metrics=True,
        )
        self.assertAlmostEqual(metrics["mAP"], 1.0)
        self.assertAlmostEqual(metrics["mAP50"], 1.0)
        self.assertAlmostEqual(metrics["mAP75"], 1.0)
        self.assertEqual(metrics["num_images"], 1)
        self.assertEqual(metrics["num_groundtruth"], 1)
        self.assertEqual(metrics["num_predictions"], 1)
        self.assertEqual(metrics["evaluator"], "yolf.evaluation")
        self.assertIn("pycocotools", metrics["evaluation_caveat"])
        self.assertAlmostEqual(metrics["AP_small"], 1.0)
        self.assertEqual(metrics["AP_medium"], 0.0)

    def test_single_iou_ap_mode(self):
        groundtruth = {"img.jpg": [{"label": "car", "bbox": [10, 20, 30, 40]}]}
        predictions = {
            "img.jpg": {
                "bounding_boxes": [
                    {"label": "car", "bbox": [10, 20, 30, 40], "score": 0.9}
                ]
            }
        }
        metrics = benchmark_run.evaluate_predictions(
            predictions=predictions,
            groundtruth=groundtruth,
            mode="ap",
            eval_iou=0.75,
        )
        self.assertAlmostEqual(metrics["AP"], 1.0)
        self.assertAlmostEqual(metrics["precision"], 1.0)
        self.assertAlmostEqual(metrics["recall"], 1.0)
        self.assertAlmostEqual(metrics["f1"], 1.0)
        self.assertEqual(metrics["iou_threshold"], 0.75)

    def test_missing_prediction_is_a_false_negative(self):
        groundtruth = {"img.jpg": [{"label": "car", "bbox": [10, 20, 30, 40]}]}
        metrics = benchmark_run.evaluate_predictions(
            predictions={},
            groundtruth=groundtruth,
            mode="ap",
        )
        self.assertEqual(metrics["AP"], 0.0)
        self.assertEqual(metrics["recall"], 0.0)

    def test_empty_groundtruth_is_rejected(self):
        with self.assertRaises(ValueError):
            benchmark_run.evaluate_predictions(
                predictions={}, groundtruth={}, mode="map"
            )


class TestRunIdSafety(unittest.TestCase):

    def test_run_id_is_sanitised(self):
        self.assertEqual(
            benchmark_run._sanitize_run_id("my run/../x"),
            "my-run-..-x",
        )

    def test_traversal_ids_are_rejected(self):
        for value in ("", ".", "..", "/", "///"):
            with self.assertRaises(ValueError):
                benchmark_run._sanitize_run_id(value)


class TestBenchmarkCli(unittest.TestCase):
    """End-to-end precomputed runs and ledger command smoke tests."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.gt_path = self.root / "gt.json"
        self.predictions_path = self.root / "predictions.json"
        self.output_dir = self.root / "runs"
        self.ledger = self.root / "ledger.jsonl"

    def _run(
        self,
        *extra,
        groundtruth=None,
        predictions=None,
        run_id="run-1",
        status="development",
    ):
        groundtruth = groundtruth or _perfect_groundtruth(2)
        predictions = predictions or _perfect_predictions(groundtruth)
        _write_json(self.gt_path, groundtruth, bom=True)
        _write_json(self.predictions_path, predictions, bom=True)
        args = [
            "run",
            "--dataset",
            "visdrone",
            "--gt-json",
            str(self.gt_path),
            "--predictions",
            str(self.predictions_path),
            "--output-dir",
            str(self.output_dir),
            "--ledger",
            str(self.ledger),
            "--run-id",
            run_id,
            "--status",
            status,
            *extra,
        ]
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            code = benchmark_cli.main(args)
        return code, output.getvalue()

    def _write_protocol(self, **overrides):
        protocol = {
            "schema_version": "1.0",
            "name": "unit-protocol",
            "description": "Unit-test protocol; not a published claim.",
            "dataset": "visdrone",
            "split": "val",
            "official_split": True,
            "sample_size": 2,
            "seed": 42,
            "min_images": 2,
            "variant": "base",
            "preset": "campaign_v3",
            "model": "yolov8x.pt",
            "device": None,
            "confidence": 0.01,
            "iou_threshold": 0.65,
            "base_pass_iou": 0.25,
            "global_nms_threshold": 0.4,
            "gnms_mode": "pe_v2",
            "mode": "map",
            "eval_iou": 0.5,
            "size_metrics": True,
            "bootstrap": 25,
            "bootstrap_seed": 42,
            "confidence_level": 0.95,
            "warmup": 0,
            "params": {},
            "compute": {
                "max_patches_per_image": None,
                "max_pixel_amplification": None,
            },
            "caveats": ["Unit-test protocol."],
        }
        protocol.update(overrides)
        path = self.root / f"{protocol['name']}.json"
        _write_json(path, protocol)
        return path

    def test_precomputed_run_writes_auditable_artifacts(self):
        code, output = self._run()
        self.assertEqual(code, 0, output)

        run_dir = self.output_dir / "run-1"
        for name in (
            "manifest.json",
            "provenance.json",
            "predictions.json",
            "metrics.json",
            "summary.txt",
            "run.json",
        ):
            self.assertTrue((run_dir / name).is_file(), name)

        metrics = json.loads((run_dir / "metrics.json").read_text("utf-8"))
        self.assertAlmostEqual(metrics["mAP"], 1.0)
        self.assertEqual(metrics["num_images"], 2)
        self.assertEqual(metrics["num_groundtruth"], 2)
        self.assertIsNone(metrics["latency_ms"]["mean"])

        manifest = json.loads((run_dir / "manifest.json").read_text("utf-8"))
        self.assertEqual(manifest["sampling"]["method"], "groundtruth_keys")
        self.assertEqual(manifest["selected_count"], 2)

        provenance = json.loads(
            (run_dir / "provenance.json").read_text("utf-8")
        )
        self.assertEqual(provenance["run"]["run_id"], "run-1")
        self.assertNotIn("torch", provenance["environment"])
        self.assertNotIn("model", provenance)

        document = json.loads((run_dir / "run.json").read_text("utf-8"))
        self.assertEqual(document["run_id"], "run-1")
        self.assertEqual(document["ledger"]["sequence"], 1)
        self.assertIsNone(document["method"]["model"])

        report = verify_ledger(self.ledger)
        self.assertTrue(report["ok"], report["errors"])
        entries = read_entries(self.ledger)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["run_id"], "run-1")
        self.assertIn("summary.txt", entries[0]["artifacts"])
        self.assertIn("provenance.json", entries[0]["artifacts"])
        self.assertNotIn("run.json", entries[0]["artifacts"])

    def test_sampled_run_evaluates_only_sampled_groundtruth(self):
        groundtruth = _perfect_groundtruth(8)
        code, output = self._run(
            "--sample-size",
            "3",
            "--seed",
            "5",
            groundtruth=groundtruth,
            predictions=_perfect_predictions(groundtruth),
        )
        self.assertEqual(code, 0, output)

        run_dir = self.output_dir / "run-1"
        metrics = json.loads((run_dir / "metrics.json").read_text("utf-8"))
        self.assertEqual(metrics["num_images"], 3)
        self.assertEqual(metrics["num_groundtruth"], 3)
        self.assertAlmostEqual(metrics["mAP"], 1.0)

        manifest = json.loads((run_dir / "manifest.json").read_text("utf-8"))
        self.assertEqual(manifest["selected_count"], 3)
        self.assertEqual(manifest["population_size"], 8)

        document = json.loads((run_dir / "run.json").read_text("utf-8"))
        dataset = document["dataset"]
        self.assertEqual(dataset["groundtruth_images"], 3)
        self.assertEqual(dataset["groundtruth_source_images"], 8)
        self.assertEqual(dataset["groundtruth_outside_manifest"], 5)

    def test_duplicate_run_id_does_not_overwrite(self):
        code, output = self._run()
        self.assertEqual(code, 0, output)
        code, output = self._run()
        self.assertEqual(code, 2)
        self.assertIn("already exists", output.lower())
        self.assertEqual(len(read_entries(self.ledger)), 1)

    def test_no_ledger_mode(self):
        code, output = self._run("--no-ledger")
        self.assertEqual(code, 0, output)
        self.assertFalse(self.ledger.exists())
        document = json.loads(
            (self.output_dir / "run-1" / "run.json").read_text("utf-8")
        )
        self.assertIsNone(document["ledger"])

    def test_predictions_and_api_url_are_mutually_exclusive(self):
        _write_json(self.gt_path, _perfect_groundtruth(1))
        _write_json(self.predictions_path, _perfect_predictions(_perfect_groundtruth(1)))
        args = [
            "run",
            "--gt-json",
            str(self.gt_path),
            "--predictions",
            str(self.predictions_path),
            "--api-url",
            "http://127.0.0.1:8000",
            "--output-dir",
            str(self.output_dir),
            "--ledger",
            str(self.ledger),
        ]
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            code = benchmark_cli.main(args)
        self.assertEqual(code, 2)
        self.assertIn("mutually exclusive", output.getvalue())

    def test_current_protocol_run_is_citable(self):
        protocol_path = self._write_protocol()
        code, output = self._run(
            "--protocol", str(protocol_path), status="current"
        )
        self.assertEqual(code, 0, output)

        run_dir = self.output_dir / "run-1"
        document = json.loads((run_dir / "run.json").read_text("utf-8"))
        self.assertEqual(document["status"], "current")
        self.assertEqual(document["protocol"]["name"], "unit-protocol")
        self.assertEqual(document["protocol"]["overrides"], {})
        self.assertIsNone(document["method"]["model"])
        self.assertEqual(document["method"]["preset"], "campaign_v3")

        metrics = document["metrics"]
        uncertainty = metrics["uncertainty"]
        self.assertTrue(uncertainty["enabled"])
        self.assertEqual(uncertainty["unit"], "image")
        self.assertEqual(uncertainty["n_resamples"], 25)
        self.assertEqual(uncertainty["metrics"]["mAP"]["n_resamples"], 25)
        self.assertEqual(metrics["latency_ms"]["count"], 0)
        self.assertFalse(metrics["compute"]["available"])

        summary = (run_dir / "summary.txt").read_text("utf-8")
        self.assertIn("CI: [", summary)
        self.assertIn("Protocol", summary)

        entries = read_entries(self.ledger)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["status"], "current")
        self.assertEqual(
            entries[0]["protocol"]["sha256"], document["protocol"]["sha256"]
        )
        self.assertEqual(entries[0]["evaluation"]["bootstrap"], 25)
        self.assertTrue(verify_ledger(self.ledger)["ok"])

    def test_current_status_requires_a_protocol(self):
        code, output = self._run(status="current")
        self.assertEqual(code, 2)
        self.assertIn("requires --protocol", output)

    def test_current_status_rejects_a_non_official_split(self):
        protocol_path = self._write_protocol(official_split=False)
        code, output = self._run(
            "--protocol", str(protocol_path), status="current"
        )
        self.assertEqual(code, 2)
        self.assertIn("not an official split", output)

    def test_current_status_requires_a_frozen_model(self):
        protocol_path = self._write_protocol(model=None)
        code, output = self._run(
            "--protocol", str(protocol_path), status="current"
        )
        self.assertEqual(code, 2)
        self.assertIn("frozen model identifier", output)

    def test_current_status_requires_bootstrap(self):
        protocol_path = self._write_protocol(bootstrap=0)
        code, output = self._run(
            "--protocol", str(protocol_path), status="current"
        )
        self.assertEqual(code, 2)
        self.assertIn("positive bootstrap", output)

    def test_current_status_requires_ledger_and_hashing(self):
        protocol_path = self._write_protocol()
        code, output = self._run(
            "--protocol",
            str(protocol_path),
            "--no-ledger",
            status="current",
        )
        self.assertEqual(code, 2)
        self.assertIn("requires the result ledger", output)

        code, output = self._run(
            "--protocol",
            str(protocol_path),
            "--no-hash-images",
            status="current",
        )
        self.assertEqual(code, 2)
        self.assertIn("requires image hashing", output)

    def test_current_status_rejects_explicit_overrides(self):
        protocol_path = self._write_protocol()
        code, output = self._run(
            "--protocol",
            str(protocol_path),
            "--seed",
            "7",
            status="current",
        )
        self.assertEqual(code, 2)
        self.assertIn("contradict the protocol", output)
        self.assertIn("seed", output)
        self.assertFalse((self.output_dir / "run-1").exists())

    def test_current_status_rejects_too_few_images(self):
        protocol_path = self._write_protocol(sample_size=3, min_images=3)
        code, output = self._run(
            "--protocol", str(protocol_path), status="current"
        )
        self.assertEqual(code, 2)
        self.assertIn("requires at least 3", output)

    def test_current_status_rejects_undeclared_parameters(self):
        protocol_path = self._write_protocol()
        code, output = self._run(
            "--protocol",
            str(protocol_path),
            "--params",
            '{"frs": false}',
            status="current",
        )
        self.assertEqual(code, 2)
        self.assertIn("undeclared param frs", output)

    def test_development_run_records_protocol_overrides(self):
        protocol_path = self._write_protocol()
        code, output = self._run(
            "--protocol",
            str(protocol_path),
            "--seed",
            "7",
            "--params",
            '{"frs": false}',
        )
        self.assertEqual(code, 0, output)

        document = json.loads(
            (self.output_dir / "run-1" / "run.json").read_text("utf-8")
        )
        self.assertEqual(document["status"], "development")
        self.assertEqual(
            document["protocol"]["overrides"]["seed"],
            {"requested": 7, "protocol": 42},
        )
        self.assertEqual(
            document["protocol"]["unprotocoled_params"], ["frs"]
        )

    def test_compare_command_after_protocol_runs(self):
        protocol_path = self._write_protocol()
        for run_id in ("run-1", "run-2"):
            code, output = self._run(
                "--protocol",
                str(protocol_path),
                run_id=run_id,
                status="current",
            )
            self.assertEqual(code, 0, output)

        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            code = benchmark_cli.main(
                [
                    "compare",
                    "run-1",
                    "run-2",
                    "--ledger",
                    str(self.ledger),
                ]
            )
        self.assertEqual(code, 0, output.getvalue())
        text = output.getvalue()
        self.assertIn("COMPARABLE", text)
        self.assertIn("Comparison: run-1 vs run-2", text)
        self.assertIn("not a hypothesis test", text)

    def test_verify_list_and_show_commands(self):
        code, output = self._run()
        self.assertEqual(code, 0, output)

        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(
                benchmark_cli.main(["verify", "--ledger", str(self.ledger)]), 0
            )
        self.assertIn("Status: OK", out.getvalue())

        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(
                benchmark_cli.main(["list", "--ledger", str(self.ledger)]), 0
            )
        table = out.getvalue()
        self.assertIn("run-1", table)
        self.assertIn("development", table)

        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(
                benchmark_cli.main(
                    ["show", "run-1", "--ledger", str(self.ledger)]
                ),
                0,
            )
        shown = json.loads(out.getvalue())
        self.assertEqual(shown["run_id"], "run-1")

        with contextlib.redirect_stdout(
            io.StringIO()
        ), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(
                benchmark_cli.main(
                    ["show", "absent", "--ledger", str(self.ledger)]
                ),
                1,
            )

    def test_tampered_ledger_fails_verify(self):
        code, output = self._run()
        self.assertEqual(code, 0, output)
        entries = read_entries(self.ledger)
        entries[0]["metrics"]["mAP"] = 0.0
        self.ledger.write_text(
            json.dumps(entries[0], sort_keys=True) + "\n", encoding="utf-8"
        )
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(
                benchmark_cli.main(["verify", "--ledger", str(self.ledger)]), 1
            )
        self.assertIn("Status: FAILED", out.getvalue())


if __name__ == "__main__":
    unittest.main()
