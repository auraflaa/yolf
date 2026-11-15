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

"""Contract tests for the CPU, CUDA, and runtime-specific container surfaces."""

from __future__ import annotations

import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DOCKER = ROOT / "docker"


class DockerfileContractTests(unittest.TestCase):
    def test_cpu_image_is_explicitly_cpu(self):
        text = (DOCKER / "Dockerfile.cpu").read_text(encoding="utf-8")
        self.assertIn("FROM python:", text)
        self.assertIn("YOLF_DEVICE=cpu", text)
        self.assertIn("EXPOSE 5000", text)
        self.assertIn("HEALTHCHECK", text)

    def test_gpu_image_is_cuda_and_configurable(self):
        text = (DOCKER / "Dockerfile.gpu").read_text(encoding="utf-8")
        self.assertIn("ARG PYTORCH_IMAGE=", text)
        self.assertIn("FROM ${PYTORCH_IMAGE}", text)
        self.assertIn("YOLF_DEVICE=cuda", text)
        self.assertIn("NVIDIA_VISIBLE_DEVICES=all", text)
        self.assertIn("NVIDIA_DRIVER_CAPABILITIES=compute,utility", text)
        self.assertIn("torch.version.cuda", text)
        self.assertIn("EXPOSE 5000", text)
        self.assertIn("HEALTHCHECK", text)

    def test_rocm_image_is_explicitly_rocm(self):
        text = (DOCKER / "Dockerfile.rocm").read_text(encoding="utf-8")
        self.assertIn("ARG ROCM_PYTORCH_IMAGE=", text)
        self.assertIn("FROM ${ROCM_PYTORCH_IMAGE}", text)
        self.assertIn("YOLF_DEVICE=rocm", text)

    def test_images_require_model_at_runtime(self):
        for name in (
            "Dockerfile.cpu",
            "Dockerfile.gpu",
            "Dockerfile.rocm",
            "Dockerfile.openvino",
            "Dockerfile.xpu",
        ):
            text = (DOCKER / name).read_text(encoding="utf-8")
            self.assertNotIn("YOLF_MODEL=yolo26s.pt", text)
            self.assertIn("YOLF_MODEL is required at runtime", text)
        entrypoint = (DOCKER / "entrypoint.sh").read_text(encoding="utf-8")
        self.assertIn("YOLF_MODEL is required", entrypoint)

    def test_openvino_image_is_cpu_by_default(self):
        text = (DOCKER / "Dockerfile.openvino").read_text(encoding="utf-8")
        self.assertIn("FROM python:", text)
        self.assertIn("YOLF_DEVICE=intel:cpu", text)
        self.assertIn("openvino", text)
        self.assertIn("EXPOSE 5000", text)
        self.assertIn("HEALTHCHECK", text)

    def test_xpu_image_is_explicitly_xpu(self):
        text = (DOCKER / "Dockerfile.xpu").read_text(encoding="utf-8")
        self.assertIn("FROM python:", text)
        self.assertIn("YOLF_DEVICE=xpu", text)
        self.assertIn("whl/xpu", text)
        self.assertIn("EXPOSE 5000", text)
        self.assertIn("HEALTHCHECK", text)


class ComposeContractTests(unittest.TestCase):
    def test_compose_has_cpu_default_and_gpu_profile(self):
        compose = yaml.safe_load(
            (DOCKER / "docker-compose.yml").read_text(encoding="utf-8")
        )
        services = compose["services"]
        self.assertIn("yolf-cpu", services)
        self.assertEqual(services["yolf-cpu"].get("profiles"), ["cpu"])
        self.assertEqual(services["yolf-cpu"]["environment"]["YOLF_DEVICE"], "cpu")
        for service in ("yolf-base", "yolf-a", "yolf-s"):
            self.assertIn("gpu", services[service]["profiles"])
            self.assertEqual(services[service]["environment"]["YOLF_DEVICE"], "cuda")

    def test_compose_has_openvino_and_xpu_profiles(self):
        compose = yaml.safe_load(
            (DOCKER / "docker-compose.yml").read_text(encoding="utf-8")
        )
        services = compose["services"]
        self.assertEqual(services["yolf-openvino"]["profiles"], ["openvino"])
        self.assertEqual(
            services["yolf-openvino"]["environment"]["YOLF_DEVICE"], "intel:cpu"
        )
        self.assertIn("yolf-openvino-gpu", services)
        self.assertIn("openvino-gpu", services["yolf-openvino-gpu"]["profiles"])
        self.assertIn("yolf-xpu", services)
        self.assertEqual(services["yolf-xpu"]["profiles"], ["xpu"])
        self.assertEqual(services["yolf-xpu"]["environment"]["YOLF_DEVICE"], "xpu")
        required_model = (
            "${YOLF_MODEL:?set YOLF_MODEL to a checkpoint path or name}"
        )
        for service in services.values():
            self.assertEqual(service["environment"]["YOLF_MODEL"], required_model)


class ReleaseWorkflowContractTests(unittest.TestCase):
    def test_release_publishes_all_runtime_tags(self):
        workflow = yaml.safe_load(
            (ROOT / ".github" / "workflows" / "release.yml").read_text(
                encoding="utf-8"
            )
        )
        jobs = workflow["jobs"]
        for job in (
            "publish-docker-cpu",
            "publish-docker-gpu",
            "publish-docker-preview",
        ):
            self.assertIn(job, jobs)
        preview = jobs["publish-docker-preview"]["strategy"]["matrix"]["include"]
        self.assertEqual(
            {entry["tag"] for entry in preview},
            {"rocm", "openvino", "xpu"},
        )
        text = (ROOT / ".github" / "workflows" / "release.yml").read_text(
            encoding="utf-8"
        )
        for tag in (
            "${{ env.DOCKERHUB_IMAGE }}:latest",
            "${{ env.DOCKERHUB_IMAGE }}:cpu",
            "${{ env.DOCKERHUB_IMAGE }}:gpu",
            "${{ env.DOCKERHUB_IMAGE }}:cuda",
            "${{ env.DOCKERHUB_IMAGE }}:${{ matrix.tag }}",
        ):
            self.assertIn(tag, text)

    def test_release_is_tag_driven_and_defaults_to_docker(self):
        text = (ROOT / ".github" / "workflows" / "release.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn('tags:\n      - "v[0-9]+.[0-9]+.[0-9]+*"', text)
        self.assertNotIn("types: [published]", text)
        self.assertIn("vars.PUBLISH_DOCKER != 'false'", text)
        self.assertIn("pypa/gh-action-pypi-publish@release/v1", text)
        self.assertIn("id-token: write", text)
        self.assertIn("YOLF_BUILD_VERSION=${{ needs.build.outputs.version }}", text)

    def test_tests_workflow_builds_gpu_image(self):
        text = (ROOT / ".github" / "workflows" / "tests.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("docker-gpu", text)
        self.assertIn("docker/Dockerfile.gpu", text)
        self.assertIn("torch.version.cuda", text)


if __name__ == "__main__":
    unittest.main()
