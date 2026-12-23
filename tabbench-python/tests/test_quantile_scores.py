"""Analytic checks for TabCompass's regression distribution metrics."""
import unittest

import numpy as np
from sklearn.metrics import mean_pinball_loss

from tabcompass.distribution import LEVELS, QUANTILE_METRICS, crps_rows, quantile_scores


class QuantileScoresTest(unittest.TestCase):
    def test_asymmetry_and_median(self):
        scores, rows, _ = quantile_scores([2, -1], np.zeros((2, len(LEVELS))))
        self.assertEqual(set(scores), {"crps", *QUANTILE_METRICS})
        self.assertEqual(set(rows), set(scores) - {"quantile_calibration_error"})
        np.testing.assert_allclose(rows["pinball_p10"], [.2, .9])
        np.testing.assert_allclose(rows["pinball_p50"], [1, .5])
        np.testing.assert_allclose(rows["pinball_p90"], [1.8, .1])
        np.testing.assert_allclose(rows["pinball_loss"], [1, .5])
        np.testing.assert_allclose(rows["crps"], [1.98, .99])
        for key, values in rows.items():
            self.assertAlmostEqual(scores[key], values.mean())

    def test_all_levels_match_independent_pinball_reference(self):
        rng = np.random.default_rng(25)
        actual = rng.normal(size=37)
        raw = rng.normal(size=(len(actual), len(LEVELS)))
        before = raw.copy()
        scores, rows, ordered = quantile_scores(actual, raw)
        np.testing.assert_array_equal(raw, before)
        np.testing.assert_array_equal(ordered, np.sort(raw, axis=1))
        reference = [mean_pinball_loss(actual, col, alpha=t)
                     for t, col in zip(LEVELS, ordered.T)]
        for key, i in (("pinball_p10", 19), ("pinball_p50", 99), ("pinball_p90", 179)):
            self.assertAlmostEqual(scores[key], reference[i])
        self.assertAlmostEqual(scores["pinball_loss"], np.mean(reference))
        # Equal-weight averaging is different from CRPS's trapezoid integral.
        self.assertAlmostEqual(scores["crps"], np.sum(np.add(reference[1:], reference[:-1]) * np.diff(LEVELS)))
        legacy, legacy_order = crps_rows(actual, raw)
        np.testing.assert_array_equal(legacy, rows["crps"])
        np.testing.assert_array_equal(legacy_order, ordered)

    def test_calibration_counts_equal_values_and_pools_batches(self):
        # At level j/200, exactly j observations lie at or below that quantile.
        actual = np.tile(np.arange(1, 201) / 200, 21)
        grid = np.broadcast_to(LEVELS, (len(actual), len(LEVELS)))
        scores, _, _ = quantile_scores(actual, grid)
        self.assertEqual(scores["quantile_calibration_error"], 0)
        # Against a constant grid, exact ties produce zero loss but empirical CDF 1.
        scores, _, _ = quantile_scores([0], np.zeros((1, len(LEVELS))))
        self.assertEqual(scores["pinball_loss"], 0)
        self.assertAlmostEqual(scores["quantile_calibration_error"], .5)

    def test_never_construct_quantiles_from_point_predictions(self):
        for actual, grid in [([1], [1]), ([1], [[1]]), ([1], None), ([1], [[np.inf] * 199]),
                             ([np.nan], [[0] * 199]), ([], np.empty((0, 199))), ([[0]], [[0] * 199])]:
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                quantile_scores(actual, grid)


if __name__ == "__main__":
    unittest.main()
