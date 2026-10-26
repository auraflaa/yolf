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

"""Tests for provenance and hashing helpers."""

import sys
import tempfile
import unittest
from pathlib import Path

from benchmarks import provenance
from benchmarks.provenance import (
    artifact_descriptor,
    canonical_json,
    collect_provenance,
    dependency_versions,
    environment_provenance,
    git_provenance,
    model_provenance,
    sha256_bytes,
    sha256_file,
    sha256_json,
    sha256_text,
)

ABC_SHA256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
REPO_ROOT = Path(__file__).resolve().parents[2]


class TestCanonicalJson(unittest.TestCase):

    def test_sort_keys_and_separators(self):
        self.assertEqual(
            canonical_json({"b": 1, "a": [2, 3]}),
            '{"a":[2,3],"b":1}',
        )

    def test_unicode_is_not_escaped(self):
        self.assertEqual(canonical_json({"label": "caf\u00e9"}), '{"label":"caf\u00e9"}')

    def test_rejects_non_finite_floats(self):
        with self.assertRaises(ValueError):
            canonical_json({"mAP": float("nan")})
        with self.assertRaises(ValueError):
            canonical_json({"mAP": float("inf")})


class TestHashing(unittest.TestCase):

    def test_known_sha256(self):
        self.assertEqual(sha256_text("abc"), ABC_SHA256)
        self.assertEqual(sha256_bytes(b"abc"), ABC_SHA256)

    def test_sha256_json_matches_canonical_text(self):
        value = {"b": 2, "a": 1}
        self.assertEqual(sha256_json(value), sha256_text(canonical_json(value)))

    def test_sha256_file_known_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.bin"
            path.write_bytes(b"abc")
            self.assertEqual(sha256_file(path), ABC_SHA256)
            self.assertEqual(sha256_file(path, chunk_size=1), ABC_SHA256)


class TestGitProvenance(unittest.TestCase):

    def test_repository_identity(self):
        info = git_provenance(REPO_ROOT)
        if not info.get("available"):
            self.skipTest("test checkout is not a git worktree")
        self.assertRegex(info["commit"], r"^[0-9a-f]{40}$")
        self.assertTrue(info["branch"])
        self.assertIn("dirty", info)
        self.assertIn("worktree_diff_sha256", info)
        self.assertIn("staged_diff_sha256", info)

    def test_non_repository_is_reported_not_raised(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = git_provenance(tmp)
        self.assertEqual(info["available"], False)
        self.assertIn("reason", info)


class TestEnvironmentProvenance(unittest.TestCase):

    def test_torch_is_optional(self):
        info = environment_provenance(include_torch=False)
        self.assertEqual(
            info["python"]["version"].split(".")[0],
            str(sys.version_info.major),
        )
        self.assertIn("cpu", info)
        self.assertIn("memory_bytes", info)
        self.assertNotIn("torch", info)

    def test_dependency_versions_marks_missing_distributions(self):
        versions = dependency_versions(["numpy", "definitely-not-installed-yolf-test"])
        self.assertIn("numpy", versions)
        self.assertIsNone(versions["definitely-not-installed-yolf-test"])


class TestModelProvenance(unittest.TestCase):

    def test_existing_file_is_hashed(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "tiny.pt"
            weights.write_bytes(b"abc")
            info = model_provenance("tiny.pt", search_dirs=[tmp])
        self.assertEqual(info["kind"], "file")
        self.assertEqual(info["bytes"], 3)
        self.assertEqual(info["sha256"], ABC_SHA256)
        self.assertEqual(Path(info["path"]).name, "tiny.pt")

    def test_unknown_identifier_is_not_downloaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = model_provenance("missing.pt", search_dirs=[tmp])
        self.assertEqual(info["kind"], "identifier")
        self.assertIsNone(info["path"])
        self.assertNotIn("sha256", info)

    def test_object_is_described_by_type(self):
        info = model_provenance(object())
        self.assertEqual(info["kind"], "object")
        self.assertIn("object", info["identifier"])


class TestArtifactDescriptor(unittest.TestCase):

    def test_relative_path_and_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "metrics.json"
            path.parent.mkdir()
            path.write_bytes(b"abc")
            info = artifact_descriptor(path, relative_to=tmp)
        self.assertEqual(info["path"], "nested/metrics.json")
        self.assertEqual(info["bytes"], 3)
        self.assertEqual(info["sha256"], ABC_SHA256)
        self.assertTrue(info["exists"])

    def test_missing_file_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = artifact_descriptor(Path(tmp) / "absent.txt", relative_to=tmp)
        self.assertFalse(info["exists"])
        self.assertEqual(info["path"], "absent.txt")

    def test_path_outside_root_uses_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            elsewhere = Path(tmp) / "a"
            root = Path(tmp) / "b"
            elsewhere.mkdir()
            root.mkdir()
            path = elsewhere / "result.json"
            path.write_text("{}", encoding="utf-8")
            info = artifact_descriptor(path, relative_to=root)
        self.assertEqual(info["path"], "result.json")


class TestCollectProvenance(unittest.TestCase):

    def test_document_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "tiny.pt"
            weights.write_bytes(b"abc")
            document = collect_provenance(
                repo_root=REPO_ROOT,
                model=str(weights),
                include_torch=False,
                command=["yolf-bench", "run"],
            )
        self.assertEqual(document["schema_version"], "1.0")
        self.assertTrue(document["created_at"].endswith("Z"))
        self.assertIn("git", document)
        self.assertIn("dependencies", document)
        self.assertIn("environment", document)
        self.assertEqual(document["command"], ["yolf-bench", "run"])
        self.assertEqual(document["model"]["sha256"], ABC_SHA256)
        self.assertNotIn("torch", document["environment"])
        self.assertTrue(document["cwd"])

    def test_no_model_means_no_model_key(self):
        document = collect_provenance(
            repo_root=REPO_ROOT, include_torch=False
        )
        self.assertNotIn("model", document)

    def test_schema_version_is_stable(self):
        self.assertEqual(provenance.SCHEMA_VERSION, "1.0")


if __name__ == "__main__":
    unittest.main()
