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

"""Tests for frozen benchmark protocols and their validation."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks import protocols
from benchmarks.provenance import sha256_json


class TestFrozenProtocols(unittest.TestCase):

    def setUp(self):
        self.protocol = protocols.load_protocol("visdrone-val-v3")

    def test_v3_declares_the_frozen_campaign_values(self):
        self.assertEqual(self.protocol["name"], "visdrone-val-v3")
        self.assertEqual(self.protocol["schema_version"], "1.0")
        self.assertEqual(self.protocol["dataset"], "visdrone")
        self.assertEqual(self.protocol["split"], "val")
        self.assertTrue(self.protocol["official_split"])
        self.assertEqual(self.protocol["sample_size"], 500)
        self.assertEqual(self.protocol["min_images"], 500)
        self.assertEqual(self.protocol["seed"], 42)
        self.assertEqual(self.protocol["variant"], "base")
        self.assertEqual(self.protocol["preset"], "campaign_v3")
        self.assertEqual(self.protocol["model"], "yolov8x.pt")
        self.assertAlmostEqual(self.protocol["confidence"], 0.01)
        self.assertAlmostEqual(self.protocol["iou_threshold"], 0.65)
        self.assertAlmostEqual(self.protocol["base_pass_iou"], 0.25)
        self.assertAlmostEqual(self.protocol["global_nms_threshold"], 0.4)
        self.assertEqual(self.protocol["gnms_mode"], "pe_v2")
        self.assertEqual(self.protocol["bootstrap"], 1000)
        self.assertEqual(self.protocol["bootstrap_seed"], 42)
        self.assertAlmostEqual(self.protocol["confidence_level"], 0.95)

    def test_protocol_contains_no_results(self):
        self.assertNotIn("metrics", self.protocol)
        self.assertNotIn("results", self.protocol)
        self.assertTrue(self.protocol["caveats"])

    def test_loading_is_stable(self):
        second = protocols.load_protocol("visdrone-val-v3")
        self.assertEqual(self.protocol, second)
        self.assertEqual(
            protocols.protocol_metadata(self.protocol)["sha256"],
            sha256_json(self.protocol),
        )

    def test_template_is_not_citable(self):
        template = protocols.load_protocol("template-development")
        self.assertFalse(template["official_split"])
        self.assertIsNone(template["model"])
        self.assertIsNone(template["preset"])

    def test_legacy_kernel_names_remain_runnable(self):
        # Frozen protocols keep their original gnms_mode values so their
        # SHA-256 does not change. The runtime must still canonicalise them.
        from yolf.common.centrality import canonical_centrality_mode

        self.assertEqual(
            canonical_centrality_mode(self.protocol["gnms_mode"]),
            "projection",
        )
        template = protocols.load_protocol("template-development")
        self.assertEqual(
            canonical_centrality_mode(template["gnms_mode"]),
            "gaussian",
        )

    def test_defaults_map_cli_destinations(self):
        defaults = protocols.protocol_defaults(self.protocol)
        self.assertEqual(defaults["dataset"], "visdrone")
        self.assertEqual(defaults["fusion_iou"], 0.4)
        self.assertEqual(defaults["bootstrap"], 1000)
        self.assertEqual(defaults["gnms_mode"], "pe_v2")
        self.assertEqual(defaults["method"], "yolf")
        # Null protocol fields do not override argparse defaults.
        self.assertNotIn("device", defaults)

    def test_metadata_has_no_result_fields(self):
        metadata = protocols.protocol_metadata(self.protocol)
        self.assertEqual(metadata["name"], "visdrone-val-v3")
        self.assertEqual(metadata["sha256"], sha256_json(self.protocol))
        self.assertEqual(metadata["method"], "yolf")
        self.assertTrue(metadata["official_split"])
        self.assertEqual(metadata["sample_size"], 500)
        self.assertEqual(metadata["params"], {})
        self.assertNotIn("metrics", metadata)
        self.assertNotIn("results", metadata)

    def test_legacy_protocol_sha_is_unchanged_by_the_method_default(self):
        # The optional method field must not be injected into the document:
        # doing so would change the protocol SHA of every existing campaign.
        self.assertNotIn("method", self.protocol)
        self.assertEqual(
            protocols.protocol_metadata(self.protocol)["sha256"],
            sha256_json(self.protocol),
        )

    def test_metadata_records_the_path_when_supplied(self):
        path = protocols.resolve_protocol_path("visdrone-val-v3")
        metadata = protocols.protocol_metadata(self.protocol, path)
        self.assertEqual(metadata["path"], str(path))

    def test_protocol_params_are_copied(self):
        params = protocols.protocol_params({"params": {"frs": False}})
        self.assertEqual(params, {"frs": False})
        params["frs"] = True
        source = {"params": {"frs": False}}
        self.assertFalse(protocols.protocol_params(source)["frs"])


class TestProtocolLoading(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.protocol = protocols.load_protocol("visdrone-val-v3")

    def _write(self, value, name="custom.json", *, bom=False, raw=None):
        path = self.root / name
        if raw is not None:
            path.write_text(raw, encoding="utf-8")
        else:
            path.write_text(
                json.dumps(value),
                encoding="utf-8-sig" if bom else "utf-8",
            )
        return path

    def test_name_resolves_to_the_bundled_protocol(self):
        path = protocols.resolve_protocol_path("visdrone-val-v3")
        self.assertTrue(path.is_file())
        self.assertEqual(path.parent, protocols.PROTOCOL_DIR)

    def test_suffix_is_optional(self):
        path = self._write(self.protocol, "suffixless.json")
        loaded = protocols.load_protocol(path.with_suffix(""))
        self.assertEqual(loaded["name"], self.protocol["name"])

    def test_utf8_bom_is_accepted(self):
        path = self._write(self.protocol, bom=True)
        loaded = protocols.load_protocol(path)
        self.assertEqual(loaded["name"], self.protocol["name"])

    def test_missing_protocol_is_reported(self):
        with self.assertRaises(protocols.ProtocolError):
            protocols.load_protocol(self.root / "absent.json")

    def test_invalid_json_is_reported(self):
        path = self._write(None, raw="{not json")
        with self.assertRaises(protocols.ProtocolError) as caught:
            protocols.load_protocol(path)
        self.assertIn("invalid JSON", str(caught.exception))

    def test_non_object_document_is_reported(self):
        path = self._write([1, 2, 3])
        with self.assertRaises(protocols.ProtocolError):
            protocols.load_protocol(path)


class TestProtocolValidation(unittest.TestCase):

    def setUp(self):
        self.protocol = copy.deepcopy(
            protocols.load_protocol("visdrone-val-v3")
        )

    def _assert_invalid(self, message_fragment, **overrides):
        protocol = dict(self.protocol)
        protocol.update(overrides)
        with self.assertRaises(protocols.ProtocolError) as caught:
            protocols.validate_protocol(protocol, source="test")
        self.assertIn(message_fragment, str(caught.exception))

    def test_valid_protocol_passes(self):
        protocols.validate_protocol(self.protocol)

    def test_missing_required_field(self):
        for field in protocols.REQUIRED_FIELDS:
            protocol = dict(self.protocol)
            protocol.pop(field)
            with self.assertRaises(protocols.ProtocolError, msg=field):
                protocols.validate_protocol(protocol)

    def test_schema_version(self):
        self._assert_invalid("schema_version", schema_version="2.0")

    def test_empty_name_or_description(self):
        self._assert_invalid("name must be a non-empty string", name="")
        self._assert_invalid(
            "description must be a non-empty string", description="   "
        )

    def test_official_split_must_be_boolean(self):
        self._assert_invalid("official_split must be a boolean", official_split=1)

    def test_integer_fields(self):
        self._assert_invalid("sample_size must be an integer", sample_size=1.5)
        self._assert_invalid("seed must be an integer", seed="42")
        self._assert_invalid("bootstrap must be an integer", bootstrap=1.5)
        self._assert_invalid("warmup must be >= 0", warmup=-1)

    def test_sample_size_and_min_images(self):
        self._assert_invalid("sample_size must be >= 1", sample_size=0)
        self._assert_invalid("min_images must be >= 1", min_images=0)
        self._assert_invalid(
            "min_images cannot exceed sample_size",
            sample_size=10,
            min_images=11,
        )

    def test_bootstrap_cannot_be_negative(self):
        self._assert_invalid("bootstrap must be >= 0", bootstrap=-1)

    def test_variant(self):
        self._assert_invalid("variant must be one of", variant="unknown")

    def test_method_must_be_a_non_empty_string(self):
        self._assert_invalid("method must be a non-empty string", method="")
        self._assert_invalid("method must be a non-empty string", method=1)

    def test_plugin_method_allows_a_null_variant(self):
        protocol = copy.deepcopy(self.protocol)
        protocol["method"] = "my_method"
        protocol["variant"] = None
        protocol["model"] = None
        protocols.validate_protocol(protocol)

    def test_plugin_method_rejects_an_unknown_variant(self):
        self._assert_invalid(
            "variant must be null, base, a, or s for plugin methods",
            method="my_method",
            variant="unknown",
        )

    def test_yolf_method_requires_a_concrete_variant(self):
        self._assert_invalid(
            "variant must be one of base, a, s for YOLF runs",
            method="yolf",
            variant=None,
        )

    def test_optional_string_fields(self):
        self._assert_invalid("model must be a string or null", model=1)
        self._assert_invalid("device must be a string or null", device=[])

    def test_confidence_range(self):
        self._assert_invalid("confidence must be between 0 and 1", confidence=1.5)
        self._assert_invalid("confidence must be between 0 and 1", confidence=-0.1)

    def test_iou_ranges(self):
        for field in (
            "iou_threshold",
            "base_pass_iou",
            "global_nms_threshold",
            "eval_iou",
        ):
            self._assert_invalid(
                f"{field} must be in (0, 1]", **{field: 0.0}
            )
            self._assert_invalid(
                f"{field} must be in (0, 1]", **{field: 1.5}
            )

    def test_mode(self):
        self._assert_invalid("mode must be map or ap", mode="iou")

    def test_size_metrics_must_be_boolean(self):
        self._assert_invalid("size_metrics must be a boolean", size_metrics=1)

    def test_confidence_level_range(self):
        self._assert_invalid(
            "confidence_level must be between 0 and 1",
            confidence_level=0.0,
        )
        self._assert_invalid(
            "confidence_level must be between 0 and 1",
            confidence_level=1.0,
        )

    def test_params_must_be_an_object(self):
        self._assert_invalid("params must be an object", params=[1, 2])

    def test_compute_must_be_an_object(self):
        self._assert_invalid("compute must be an object", compute=[])

    def test_compute_ceilings_must_be_positive(self):
        self._assert_invalid(
            "compute.max_patches_per_image",
            compute={"max_patches_per_image": 0},
        )
        self._assert_invalid(
            "compute.max_pixel_amplification",
            compute={"max_pixel_amplification": -1},
        )
        protocols.validate_protocol(
            dict(
                self.protocol,
                compute={
                    "max_patches_per_image": None,
                    "max_pixel_amplification": 4.5,
                },
            )
        )

    def test_caveats_must_be_strings(self):
        self._assert_invalid("caveats must be a list of strings", caveats=[1])


if __name__ == "__main__":
    unittest.main()
