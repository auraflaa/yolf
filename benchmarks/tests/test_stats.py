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

"""Tests for the image-level bootstrap uncertainty helpers."""

import statistics
import unittest

from benchmarks import stats


class TestPercentile(unittest.TestCase):

    def test_interpolates_between_ordered_values(self):
        self.assertAlmostEqual(stats.percentile([0.0, 10.0], 0.5), 5.0)
        self.assertAlmostEqual(stats.percentile([3.0, 1.0, 2.0], 0.25), 1.5)
        self.assertAlmostEqual(stats.percentile([3.0, 1.0, 2.0], 0.0), 1.0)
        self.assertAlmostEqual(stats.percentile([3.0, 1.0, 2.0], 1.0), 3.0)

    def test_single_value(self):
        self.assertEqual(stats.percentile([7.0], 0.95), 7.0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            stats.percentile([], 0.5)
        with self.assertRaises(ValueError):
            stats.percentile([1.0], -0.1)
        with self.assertRaises(ValueError):
            stats.percentile([1.0], 1.1)


class TestBootstrapSamples(unittest.TestCase):

    def test_samples_are_deterministic(self):
        first = list(stats.bootstrap_samples(5, 4, seed=7))
        second = list(stats.bootstrap_samples(5, 4, seed=7))
        self.assertEqual(first, second)
        self.assertEqual(len(first), 4)
        for sample in first:
            self.assertEqual(len(sample), 5)
            self.assertTrue(all(0 <= index < 5 for index in sample))

    def test_seed_changes_the_draw(self):
        first = list(stats.bootstrap_samples(20, 5, seed=1))
        second = list(stats.bootstrap_samples(20, 5, seed=2))
        self.assertNotEqual(first, second)

    def test_invalid_sizes(self):
        with self.assertRaises(ValueError):
            list(stats.bootstrap_samples(-1, 1, seed=0))
        with self.assertRaises(ValueError):
            list(stats.bootstrap_samples(3, -1, seed=0))


class TestBootstrapCi(unittest.TestCase):

    def test_mean_interval_contains_estimate(self):
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = stats.bootstrap_ci(
            values,
            statistic="mean",
            n_resamples=200,
            confidence=0.9,
            seed=11,
        )
        self.assertEqual(result["method"], "percentile")
        self.assertEqual(result["n_resamples"], 200)
        self.assertEqual(result["seed"], 11)
        self.assertAlmostEqual(result["estimate"], 3.0)
        self.assertLessEqual(result["lower"], result["estimate"])
        self.assertGreaterEqual(result["upper"], result["estimate"])
        self.assertAlmostEqual(result["confidence"], 0.9)

    def test_result_is_deterministic(self):
        values = [0.1, 0.4, 0.2, 0.9]
        first = stats.bootstrap_ci(values, n_resamples=100, seed=3)
        second = stats.bootstrap_ci(values, n_resamples=100, seed=3)
        self.assertEqual(first, second)

    def test_empty_values_have_no_interval(self):
        result = stats.bootstrap_ci([], n_resamples=100, seed=3)
        self.assertIsNone(result["estimate"])
        self.assertIsNone(result["lower"])
        self.assertIsNone(result["upper"])
        self.assertIn("no observations", result["reason"])

    def test_single_value_has_no_interval(self):
        result = stats.bootstrap_ci([1.0], n_resamples=100, seed=3)
        self.assertEqual(result["estimate"], 1.0)
        self.assertIsNone(result["lower"])
        self.assertIsNone(result["upper"])
        self.assertIn("at least two", result["reason"])

    def test_zero_resamples_have_no_interval(self):
        result = stats.bootstrap_ci([1.0, 2.0], n_resamples=0)
        self.assertIsNone(result["lower"])
        self.assertIn("at least two", result["reason"])

    def test_invalid_confidence(self):
        with self.assertRaises(ValueError):
            stats.bootstrap_ci([1.0, 2.0], confidence=1.0)
        with self.assertRaises(ValueError):
            stats.bootstrap_ci([1.0, 2.0], confidence=0.0)

    def test_invalid_statistic_name(self):
        with self.assertRaises(ValueError):
            stats.bootstrap_ci([1.0, 2.0], statistic="mode")

    def test_custom_callable_statistic(self):
        result = stats.bootstrap_ci(
            [1.0, 2.0, 3.0],
            statistic=lambda values: max(values),
            n_resamples=50,
            seed=1,
        )
        self.assertEqual(result["estimate"], 3.0)
        self.assertGreaterEqual(result["upper"], result["estimate"])

    def test_bootstrap_estimates_length_and_determinism(self):
        values = [1.0, 2.0, 3.0, 4.0]
        first = stats.bootstrap_estimates(values, n_resamples=30, seed=2)
        second = stats.bootstrap_estimates(values, n_resamples=30, seed=2)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 30)
        self.assertTrue(all(1.0 <= value <= 4.0 for value in first))
        self.assertAlmostEqual(
            first[0],
            statistics.mean([values[index] for index in next(
                stats.bootstrap_samples(len(values), 1, seed=2)
            )]),
        )


class TestCiFromEstimates(unittest.TestCase):

    def test_summarises_a_precomputed_distribution(self):
        estimates = [0.0, 1.0, 2.0, 3.0, 4.0]
        result = stats.ci_from_estimates(
            estimates, estimate=2.0, confidence=0.8, seed=9
        )
        self.assertEqual(result["estimate"], 2.0)
        self.assertEqual(result["n_resamples"], 5)
        self.assertLessEqual(result["lower"], 2.0)
        self.assertGreaterEqual(result["upper"], 2.0)
        self.assertEqual(result["method"], "percentile")

    def test_empty_distribution(self):
        result = stats.ci_from_estimates([], estimate=0.5)
        self.assertEqual(result["estimate"], 0.5)
        self.assertIsNone(result["lower"])
        self.assertEqual(result["n_resamples"], 0)
        self.assertIn("no bootstrap estimates", result["reason"])

    def test_explicit_resample_count_is_preserved(self):
        result = stats.ci_from_estimates(
            [0.0, 1.0], estimate=0.5, n_resamples=1000
        )
        self.assertEqual(result["n_resamples"], 1000)


class TestPairedBootstrap(unittest.TestCase):

    def test_identical_samples_have_zero_delta(self):
        values = [1.0, 2.0, 3.0, 4.0]
        result = stats.paired_bootstrap_delta(
            values, values, n_resamples=100, seed=1
        )
        self.assertEqual(result["estimate"], 0.0)
        self.assertEqual(result["lower"], 0.0)
        self.assertEqual(result["upper"], 0.0)

    def test_constant_offset_is_recovered(self):
        first = [2.0, 3.0, 4.0, 5.0]
        second = [1.0, 2.0, 3.0, 4.0]
        result = stats.paired_bootstrap_delta(
            first, second, n_resamples=100, seed=1
        )
        self.assertEqual(result["estimate"], 1.0)
        self.assertEqual(result["lower"], 1.0)
        self.assertEqual(result["upper"], 1.0)

    def test_misaligned_samples_are_rejected(self):
        with self.assertRaises(ValueError):
            stats.paired_bootstrap_delta([1.0, 2.0], [1.0])


class TestIntervalOverlap(unittest.TestCase):

    def test_overlapping_and_separated_intervals(self):
        self.assertTrue(
            stats.interval_overlaps(
                {"lower": 0.0, "upper": 1.0},
                {"lower": 0.5, "upper": 1.5},
            )
        )
        self.assertTrue(
            stats.interval_overlaps(
                {"lower": 0.0, "upper": 1.0},
                {"lower": 1.0, "upper": 2.0},
            )
        )
        self.assertFalse(
            stats.interval_overlaps(
                {"lower": 0.0, "upper": 0.4},
                {"lower": 0.5, "upper": 0.9},
            )
        )

    def test_missing_bounds_are_unknown(self):
        self.assertIsNone(
            stats.interval_overlaps({}, {"lower": 0.1, "upper": 0.2})
        )
        self.assertIsNone(
            stats.interval_overlaps(
                {"lower": None, "upper": 1.0},
                {"lower": 0.1, "upper": 0.2},
            )
        )


if __name__ == "__main__":
    unittest.main()
