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

"""Tests for the periodic CUDA cache-release policy."""

import os
import unittest
from unittest.mock import patch

from yolf.common import runtime


class TestEmptyCachePolicy(unittest.TestCase):
    def setUp(self):
        self._previous = os.environ.pop(runtime.EMPTY_CACHE_ENV, None)
        runtime.reset_empty_cache_counter()

    def tearDown(self):
        if self._previous is None:
            os.environ.pop(runtime.EMPTY_CACHE_ENV, None)
        else:
            os.environ[runtime.EMPTY_CACHE_ENV] = self._previous
        runtime.reset_empty_cache_counter()

    def test_default_releases_once_per_hundred_calls(self):
        os.environ[runtime.EMPTY_CACHE_ENV] = "100"
        with patch("torch.cuda.is_available", return_value=True), patch(
            "torch.cuda.empty_cache"
        ) as empty_cache:
            released = [runtime.maybe_empty_cuda_cache() for _ in range(200)]
        self.assertEqual(sum(released), 2)
        self.assertEqual(empty_cache.call_count, 2)
        self.assertTrue(released[99])
        self.assertTrue(released[199])
        self.assertFalse(released[0])

    def test_zero_disables_releases(self):
        os.environ[runtime.EMPTY_CACHE_ENV] = "0"
        with patch("torch.cuda.is_available", return_value=True), patch(
            "torch.cuda.empty_cache"
        ) as empty_cache:
            released = [runtime.maybe_empty_cuda_cache() for _ in range(10)]
        self.assertFalse(any(released))
        empty_cache.assert_not_called()

    def test_invalid_interval_falls_back_to_default(self):
        os.environ[runtime.EMPTY_CACHE_ENV] = "not-a-number"
        self.assertEqual(
            runtime.empty_cache_interval(), runtime.DEFAULT_EMPTY_CACHE_INTERVAL
        )

    def test_cpu_never_calls_empty_cache(self):
        os.environ[runtime.EMPTY_CACHE_ENV] = "1"
        with patch("torch.cuda.is_available", return_value=False), patch(
            "torch.cuda.empty_cache"
        ) as empty_cache:
            self.assertFalse(runtime.maybe_empty_cuda_cache())
        empty_cache.assert_not_called()


if __name__ == "__main__":
    unittest.main()
