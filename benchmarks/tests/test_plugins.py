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

"""Tests for user-supplied benchmark methods.

The harness must ship no competitor code while still allowing an external
method to be loaded, run, and recorded with provenance.  These tests exercise
the contract itself rather than any particular detector.
"""

import contextlib
import io
import json
import math
import tempfile
import textwrap
import unittest
from pathlib import Path

from benchmarks import __main__ as benchmark_cli
from benchmarks import plugins
from benchmarks.ledger import read_entries, verify_ledger
from benchmarks.provenance import sha256_file


def _write_plugin(root, body, name="unit_method.py"):
    path = Path(root) / name
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


def _write_json(path, value):
    Path(path).write_text(json.dumps(value), encoding="utf-8")


def _groundtruth(count):
    return {
        f"img{index}.jpg": [
            {
                "label": "car",
                "bbox": [10.0 + index, 20.0, 30.0, 40.0],
            }
        ]
        for index in range(count)
    }


PLUGIN_SOURCE = """
import os

NAME = "unit-plugin"

class UnitMethod:
    name = NAME
    model = None
    device = "cpu"

    def __init__(self, config):
        self.config = config

    def get_config(self):
        return {"score": self.config["method_args"].get("score", 0.9)}

    def predict(self, image_path):
        stem = os.path.splitext(os.path.basename(image_path))[0]
        if stem == "bad":
            return None
        index = int(stem.replace("img", ""))
        return {
            "bounding_boxes": [
                {
                    "label": "car",
                    "bbox": [10.0 + index, 20.0, 30.0, 40.0],
                    "score": self.config["method_args"].get("score", 0.9),
                }
            ],
            "stats": {"tiles_evaluated": 2},
            "metadata": {"seen": stem},
        }

def create_method(config):
    return UnitMethod(config)
"""


class TestPluginLoading(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_builtin_methods_are_not_plugins(self):
        self.assertTrue(plugins.is_builtin_method(None))
        self.assertTrue(plugins.is_builtin_method("yolf"))
        self.assertTrue(plugins.is_builtin_method(" SERVER "))
        self.assertFalse(plugins.is_builtin_method("unit_method"))
        for value in ("", "yolf", "server"):
            with self.assertRaises(plugins.PluginError):
                plugins.load_plugin(value)

    def test_missing_plugin_is_reported(self):
        with self.assertRaises(plugins.PluginError) as caught:
            plugins.load_plugin("definitely_not_a_real_benchmark_method")
        self.assertIn("benchmark method not found", str(caught.exception))

    def test_import_failure_is_wrapped(self):
        path = _write_plugin(
            self.root,
            """
            raise RuntimeError("import boom")
            """,
        )
        with self.assertRaises(plugins.PluginError) as caught:
            plugins.load_plugin(str(path))
        self.assertIn("failed to import", str(caught.exception))
        self.assertIn("import boom", str(caught.exception))

    def test_file_plugin_records_source_and_digest(self):
        path = _write_plugin(self.root, PLUGIN_SOURCE)
        loaded = plugins.load_plugin(str(path))

        self.assertEqual(loaded.factory_name, "create_method")
        self.assertEqual(loaded.name, "unit-plugin")
        self.assertEqual(loaded.source, str(path.resolve()))
        self.assertEqual(loaded.sha256, sha256_file(path))
        provenance = loaded.provenance()
        self.assertEqual(provenance["kind"], "plugin")
        self.assertEqual(provenance["spec"], str(path))
        self.assertEqual(provenance["factory"], "create_method")

    def test_explicit_factory_and_factory_object(self):
        factory_path = _write_plugin(
            self.root,
            """
            def build(config):
                class Method:
                    name = "built"

                    def predict(self, image_path):
                        return []

                return Method()
            """,
            name="factory_method.py",
        )
        loaded = plugins.load_plugin(f"{factory_path}:build")
        self.assertEqual(loaded.factory_name, "build")
        method = plugins.instantiate_plugin(loaded, {})
        self.assertEqual(method.name, "built")

        object_path = _write_plugin(
            self.root,
            """
            class Method:
                name = "object"

                def predict(self, image_path):
                    return []

            METHOD = Method()
            """,
            name="object_method.py",
        )
        loaded = plugins.load_plugin(str(object_path))
        self.assertEqual(loaded.factory_name, "METHOD")
        self.assertIs(plugins.instantiate_plugin(loaded, {}), loaded.factory)

    def test_missing_factory_is_reported(self):
        path = _write_plugin(
            self.root,
            """
            VALUE = 1
            """,
        )
        with self.assertRaises(plugins.PluginError) as caught:
            plugins.load_plugin(str(path))
        self.assertIn("must expose create_method", str(caught.exception))

    def test_factory_split_preserves_windows_drive_paths(self):
        self.assertEqual(
            plugins._factory_parts(r"C:\models\method.py"),
            (r"C:\models\method.py", "create_method"),
        )
        self.assertEqual(
            plugins._factory_parts(r"C:\models\method.py:build"),
            (r"C:\models\method.py", "build"),
        )
        self.assertEqual(
            plugins._factory_parts("my_package.methods:build"),
            ("my_package.methods", "build"),
        )

    def test_display_names(self):
        self.assertEqual(plugins.method_display_name("unit_method"), "unit_method")
        self.assertEqual(
            plugins.method_display_name("benchmarks.methods.unit_method"),
            "unit_method",
        )
        self.assertEqual(
            plugins.method_display_name("my_package.methods:build"),
            "methods",
        )
        self.assertEqual(
            plugins.method_display_name("path/to/unit_method.py"),
            "unit_method",
        )


class TestPluginInstantiation(unittest.TestCase):

    def _loaded(self, factory, name="create_method"):
        return plugins.LoadedPlugin(
            spec="unit",
            name="unit",
            source=None,
            sha256=None,
            factory_name=name,
            factory=factory,
        )

    def test_config_is_passed_to_the_factory(self):
        seen = {}

        def factory(config):
            seen.update(config)
            return lambda image_path: []

        method = plugins.instantiate_plugin(
            self._loaded(factory), {"confidence": 0.5, "method_args": {"x": 1}}
        )
        self.assertEqual(seen["confidence"], 0.5)
        self.assertEqual(seen["method_args"], {"x": 1})
        self.assertEqual(plugins.call_method(method, "image.jpg"), [])

    def test_factory_returning_none_is_rejected(self):
        with self.assertRaises(plugins.PluginError) as caught:
            plugins.instantiate_plugin(self._loaded(lambda config: None), {})
        self.assertIn("returned None", str(caught.exception))

    def test_method_without_predict_or_call_is_rejected(self):
        with self.assertRaises(plugins.PluginError) as caught:
            plugins.instantiate_plugin(self._loaded(lambda config: object()), {})
        self.assertIn("must expose predict", str(caught.exception))

        class BadPredict:
            predict = 1

        with self.assertRaises(plugins.PluginError):
            plugins.instantiate_plugin(self._loaded(lambda config: BadPredict()), {})

    def test_factory_exception_is_wrapped(self):
        def factory(config):
            raise RuntimeError("factory boom")

        with self.assertRaises(plugins.PluginError) as caught:
            plugins.instantiate_plugin(self._loaded(factory), {})
        self.assertIn("factory boom", str(caught.exception))


class TestResultNormalization(unittest.TestCase):

    def test_plain_list_with_bbox(self):
        boxes, stats, metadata, timings = plugins.normalize_method_result(
            [{"label": "car", "bbox": [1, 2, 3, 4], "score": 0.5}],
            image="a.jpg",
        )
        self.assertEqual(
            boxes,
            [{"label": "car", "bbox": [1.0, 2.0, 3.0, 4.0], "score": 0.5}],
        )
        self.assertEqual(stats, {})
        self.assertEqual(metadata, {})
        self.assertIsNone(timings)

    def test_mapping_aliases_and_optional_fields(self):
        for key in ("bounding_boxes", "detections", "boxes"):
            boxes, stats, metadata, timings = plugins.normalize_method_result(
                {
                    key: [{"label": "car", "bbox": [1, 2, 3, 4], "score": 0.5}],
                    "stats": {"tiles_evaluated": 3},
                    "metadata": {"name": "unit"},
                    "timings": {"inference_ms": 12.0},
                },
                image="a.jpg",
            )
            self.assertEqual(len(boxes), 1)
            self.assertEqual(stats, {"tiles_evaluated": 3})
            self.assertEqual(metadata, {"name": "unit"})
            self.assertEqual(timings, {"inference_ms": 12.0})

    def test_object_with_to_dict_and_telemetry(self):
        class Result:
            stats = {"zoom_crops": 1}
            metadata = {"source": "unit"}
            timings = {"inference_ms": 4.0}

            def to_dict(self):
                return [
                    {
                        "label": "car",
                        "box": [10, 20, 40, 60],
                        "score": 0.75,
                        "class_id": 2,
                    }
                ]

        boxes, stats, metadata, timings = plugins.normalize_method_result(
            Result(), image="a.jpg"
        )
        self.assertEqual(
            boxes,
            [
                {
                    "label": "car",
                    "bbox": [10.0, 20.0, 30.0, 40.0],
                    "score": 0.75,
                    "class_id": 2,
                }
            ],
        )
        self.assertEqual(stats, {"zoom_crops": 1})
        self.assertEqual(metadata, {"source": "unit"})
        self.assertEqual(timings, {"inference_ms": 4.0})

    def test_xyxy_box_is_converted_to_xywh(self):
        boxes, _, _, _ = plugins.normalize_method_result(
            [{"label": "car", "box": [10, 20, 40, 60], "score": 0.5}],
            image="a.jpg",
        )
        self.assertEqual(boxes[0]["bbox"], [10.0, 20.0, 30.0, 40.0])

    def test_confidence_and_class_name_aliases(self):
        boxes, _, _, _ = plugins.normalize_method_result(
            [{"class_name": "bus", "bbox": (1, 2, 3, 4), "confidence": 0.25}],
            image="a.jpg",
        )
        self.assertEqual(boxes[0]["label"], "bus")
        self.assertEqual(boxes[0]["score"], 0.25)

    def test_invalid_results_are_rejected(self):
        cases = [
            [object()],
            [{"label": "car", "bbox": [1, 2, 3, 4]}],
            [{"bbox": [1, 2, 3, 4], "score": 0.5}],
            [{"label": "car", "bbox": [1, 2, 3], "score": 0.5}],
            [{"label": "car", "bbox": [1, 2, -3, 4], "score": 0.5}],
            [{"label": "car", "bbox": [1, 2, 3, 4], "score": math.nan}],
            [{"label": "car", "bbox": ["x", 2, 3, 4], "score": 0.5}],
            {"no_boxes": []},
            "not a result",
        ]
        for value in cases:
            with self.assertRaises(plugins.PluginError):
                plugins.normalize_method_result(value, image="a.jpg")


class TestPluginRun(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.images = self.root / "images"
        self.images.mkdir()
        (self.images / "img0.jpg").write_bytes(b"0")
        (self.images / "img1.jpg").write_bytes(b"1")
        self.plugin = _write_plugin(self.root, PLUGIN_SOURCE)
        self.gt_path = self.root / "gt.json"
        self.output_dir = self.root / "runs"
        self.ledger = self.root / "ledger.jsonl"
        _write_json(self.gt_path, _groundtruth(2))

    def _run(self, *extra, run_id="plugin-run", status="development"):
        args = [
            "run",
            "--dataset",
            "visdrone",
            "--gt-json",
            str(self.gt_path),
            "--images-dir",
            str(self.images),
            "--output-dir",
            str(self.output_dir),
            "--ledger",
            str(self.ledger),
            "--run-id",
            run_id,
            "--status",
            status,
            "--method",
            str(self.plugin),
            *extra,
        ]
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            code = benchmark_cli.main(args)
        return code, output.getvalue()

    def test_plugin_run_writes_auditable_artifacts(self):
        code, output = self._run(
            "--method-args",
            '{"score": 0.8}',
            "--warmup",
            "1",
        )
        self.assertEqual(code, 0, output)

        run_dir = self.output_dir / "plugin-run"
        predictions = json.loads(
            (run_dir / "predictions.json").read_text("utf-8")
        )
        self.assertEqual(sorted(predictions), ["img0.jpg", "img1.jpg"])
        self.assertAlmostEqual(
            predictions["img0.jpg"]["bounding_boxes"][0]["score"], 0.8
        )
        self.assertEqual(
            predictions["img0.jpg"]["stats"], {"tiles_evaluated": 2}
        )

        document = json.loads((run_dir / "run.json").read_text("utf-8"))
        method = document["method"]
        self.assertEqual(method["mode"], "plugin")
        self.assertEqual(method["name"], "unit-plugin")
        self.assertEqual(method["plugin"]["source"], str(self.plugin.resolve()))
        self.assertEqual(method["plugin"]["sha256"], sha256_file(self.plugin))
        self.assertEqual(method["method_args"], {"score": 0.8})
        self.assertEqual(method["resolved_config"], {"score": 0.8})
        self.assertEqual(document["metrics"]["mAP"], 1.0)
        self.assertEqual(document["metrics"]["failures"], 0)
        self.assertTrue(document["metrics"]["compute"]["available"])
        self.assertEqual(document["metrics"]["compute"]["tiles_total"], 4)
        self.assertIsNone(
            document["metrics"]["compute"]["detector_patches_total"]
        )

        provenance = json.loads(
            (run_dir / "provenance.json").read_text("utf-8")
        )
        self.assertEqual(provenance["run"]["method_spec"], str(self.plugin))
        self.assertEqual(provenance["run"]["method_args"], {"score": 0.8})
        self.assertNotIn("model", provenance)

        summary = (run_dir / "summary.txt").read_text("utf-8")
        self.assertIn("Plugin      :", summary)
        self.assertIn("unit-plugin", summary)

        entries = read_entries(self.ledger)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["method"]["mode"], "plugin")
        self.assertTrue(verify_ledger(self.ledger)["ok"])

    def test_method_name_overrides_the_default_label(self):
        code, output = self._run("--method-name", "custom-label")
        self.assertEqual(code, 0, output)
        document = json.loads(
            (self.output_dir / "plugin-run" / "run.json").read_text("utf-8")
        )
        self.assertEqual(document["method"]["name"], "custom-label")

    def test_plugin_failure_is_recorded_and_the_run_continues(self):
        (self.images / "bad.jpg").write_bytes(b"bad")
        _write_json(
            self.gt_path,
            {
                **_groundtruth(2),
                "bad.jpg": [{"label": "car", "bbox": [1, 2, 3, 4]}],
            },
        )
        code, output = self._run()
        self.assertEqual(code, 0, output)

        run_dir = self.output_dir / "plugin-run"
        errors = json.loads((run_dir / "errors.json").read_text("utf-8"))
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["image"], "bad.jpg")
        self.assertIn("unsupported plugin result type NoneType", errors[0]["error"])
        metrics = json.loads((run_dir / "metrics.json").read_text("utf-8"))
        self.assertEqual(metrics["failures"], 1)

    def test_invalid_method_args_are_rejected(self):
        code, output = self._run("--method-args", "[1, 2]")
        self.assertEqual(code, 2)
        self.assertIn("--method-args must be a JSON object", output)

        code, output = self._run("--method-args", "{not json}")
        self.assertEqual(code, 2)
        self.assertIn("--method-args is not valid JSON", output)

    def test_plugin_cannot_be_combined_with_a_server(self):
        code, output = self._run("--api-url", "http://127.0.0.1:5000")
        self.assertEqual(code, 2)
        self.assertIn("cannot be combined with --api-url", output)

    def test_plugin_protocol_allows_a_current_run(self):
        protocol = {
            "schema_version": "1.0",
            "name": "plugin-protocol",
            "description": "Unit-test plugin protocol; not a published claim.",
            "dataset": "visdrone",
            "split": "val",
            "official_split": True,
            "sample_size": 2,
            "seed": 42,
            "min_images": 2,
            "method": str(self.plugin),
            "variant": None,
            "preset": None,
            "model": None,
            "device": None,
            "confidence": 0.25,
            "iou_threshold": 0.4,
            "base_pass_iou": 0.25,
            "global_nms_threshold": 0.4,
            "gnms_mode": None,
            "mode": "map",
            "eval_iou": 0.5,
            "size_metrics": False,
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
        protocol_path = self.root / "plugin-protocol.json"
        _write_json(protocol_path, protocol)

        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            code = benchmark_cli.main(
                [
                    "run",
                    "--protocol",
                    str(protocol_path),
                    "--gt-json",
                    str(self.gt_path),
                    "--images-dir",
                    str(self.images),
                    "--output-dir",
                    str(self.output_dir),
                    "--ledger",
                    str(self.ledger),
                    "--run-id",
                    "plugin-current",
                    "--status",
                    "current",
                ]
            )
        self.assertEqual(code, 0, output.getvalue())

        document = json.loads(
            (self.output_dir / "plugin-current" / "run.json").read_text("utf-8")
        )
        self.assertEqual(document["status"], "current")
        self.assertEqual(document["method"]["mode"], "plugin")
        self.assertEqual(document["protocol"]["method"], str(self.plugin))
        self.assertIsNone(document["method"]["model"])


if __name__ == "__main__":
    unittest.main()
