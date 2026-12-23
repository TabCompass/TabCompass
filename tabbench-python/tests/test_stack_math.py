"""Independent optimization and prediction checks for the stacking layer."""
import json
import unittest

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, kron, vstack
from sklearn.metrics import log_loss

from tabcompass._stack_math import MIN_WEIGHT, combine, fit_weights
from tabcompass.distribution import LEVELS, quantile_scores


def _direct_quantile_lp(y, x):
    """One positive and negative deviation per row and level, for tiny examples."""
    n, m = x.shape
    k = len(LEVELS)
    # Order variables as member weights, k unconstrained intercepts, then
    # positive and negative deviations on the entire prediction grid.
    levels = np.tile(LEVELS, n)
    objective = np.r_[np.zeros(m + k), levels, 1 - levels] / (n * k)
    rows = hstack([csr_matrix(np.repeat(x, k, axis=0)), kron(np.ones((n, 1)), eye(k)), eye(n * k), -eye(n * k)])
    simplex = csr_matrix(np.r_[np.ones(m), np.zeros(k + 2 * n * k)][None, :])
    program = linprog(objective, A_eq=vstack((simplex, rows)), b_eq=np.r_[1., np.repeat(y, k)],
                      bounds=[(MIN_WEIGHT, None)] * m + [(None, None)] * k + [(0, None)] * (2 * n * k), method="highs")
    if not program.success:
        raise AssertionError(program.message)
    return program.fun


class StackingMathTest(unittest.TestCase):
    def checked(self, task, y, x):
        fit = fit_weights(task, y, x)
        self.assertEqual(fit, json.loads(json.dumps(fit, allow_nan=False)))
        self.assertEqual(fit["min_weight"], MIN_WEIGHT)
        self.assertTrue(all(w >= MIN_WEIGHT > 0 for w in fit["weights"]))
        self.assertAlmostEqual(sum(fit["weights"]), 1, places=9)
        self.assertGreaterEqual(fit["gap"], 0)
        return fit

    def test_multiclass_cross_entropy_mixture(self):
        # Member 1 is certain and correct on three rows, member 2 on one.
        y = np.array([0, 1, 2, 0])
        right, wrong = np.eye(3)[y], np.eye(3)[(y + 1) % 3]
        p = np.stack([right, wrong], axis=1)
        p[-1] = p[-1, ::-1].copy()
        true = p[np.arange(len(y)), :, y]
        fit = self.checked("classification", y, true)
        self.assertEqual(fit["objective"], "cross_entropy")
        self.assertEqual(fit["intercepts"], [])
        np.testing.assert_allclose(fit["weights"], [.75, .25], atol=1e-7)
        probs, grid = combine("classification", p, fit)
        self.assertIsNone(grid)
        np.testing.assert_allclose(probs.sum(axis=1), 1)
        self.assertAlmostEqual(log_loss(y, probs), fit["loss"], places=11)
        self.assertLess(fit["loss"], np.log(2))

    def test_zero_probabilities_and_duplicate_members(self):
        x = np.array([[.8, .8, .4], [1, 1, 0], [0, 0, 0]])
        fit = self.checked("classification", ["a", "a", "b"], x)
        self.assertAlmostEqual(fit["weights"][2], MIN_WEIGHT, places=9)
        expected = -np.log([.8 - .4 * MIN_WEIGHT, 1. - MIN_WEIGHT, np.finfo(float).eps]).mean()
        self.assertAlmostEqual(fit["loss"], expected, places=8)
        equal = self.checked("classification", ["a", "b"], [[0, 0], [0, 0]])
        np.testing.assert_allclose(equal["weights"], [.5, .5])

    def test_composite_loss_matches_direct_lp(self):
        rng = np.random.default_rng(31)
        for n, m, rounded in ((7, 3, False), (10, 4, True), (5, 2, False)):
            x = rng.normal(size=(n, m))
            y = rng.normal(size=n)
            if rounded:
                x, y = np.rint(x), np.rint(y)
            fit = self.checked("regression", y, x)
            self.assertEqual(fit["objective"], "quantile_risk")
            self.assertAlmostEqual(fit["loss"], _direct_quantile_lp(y, x), places=7)
            pred, grid = combine("regression", x, fit)
            self.assertTrue((np.diff(grid, axis=1) >= 0).all())
            np.testing.assert_array_equal(pred, grid[:, 99])
            reference, _, _ = quantile_scores(y, grid)
            self.assertAlmostEqual(reference["pinball_loss"], fit["loss"], places=12)
            np.testing.assert_allclose(np.diff(grid, axis=1), np.diff(np.tile(fit["intercepts"], (n, 1))),
                                       atol=1e-14)

    def test_same_fitted_location_shifts_for_new_rows(self):
        x = np.array([[1., 4.], [1., 2.], [4., 1.], [6., 7.], [1., 2.]])
        y = 3. + x @ [.25, .75]
        fit = self.checked("regression", y, x)
        np.testing.assert_allclose(fit["weights"], [.25, .75], atol=1e-7)
        self.assertLess(fit["loss"], 1e-8)
        pred, grid = combine("regression", [[0., 4.], [1., 1.]], fit, distribution=False)
        self.assertIsNone(grid)
        np.testing.assert_allclose(pred, [6., 4.], atol=1e-7)

    def test_ties_offsets_and_extreme_scale(self):
        x = np.zeros((4, 2))
        for unit in (1e-100, 1., 1e100):
            y = np.array([-1., 0., 2., 6.]) * unit
            fit = self.checked("regression", y, x)
            point, grid = combine("regression", x, fit)
            # Midpoint convention when n * tau is integral.
            np.testing.assert_allclose(point / unit, np.ones(4))
            np.testing.assert_allclose(grid[0, [0, 49, 99, 149, -1]] / unit, [-1, -.5, 1, 4, 6])
            reference, _, _ = quantile_scores(y, grid)
            self.assertAlmostEqual(fit["loss"] / unit, reference["pinball_loss"] / unit, places=12)
        exact = self.checked("regression", [2, 4, 6], [[1, 0], [3, 2], [5, 1]])
        np.testing.assert_allclose(exact["weights"], [1. - MIN_WEIGHT, MIN_WEIGHT])
        self.assertGreater(exact["loss"], 0)
        self.assertAlmostEqual(exact["loss"], _direct_quantile_lp(
            np.array([2, 4, 6]), np.array([[1, 0], [3, 2], [5, 1]])), places=9)

    def test_positive_floor_and_legacy_recipe(self):
        x = np.array([[.1, .2, .3, .9], [.1, .2, .3, .9]])
        fit = self.checked("classification", [0, 0], x)
        np.testing.assert_allclose(fit["weights"], [MIN_WEIGHT] * 3 + [1 - 3 * MIN_WEIGHT], atol=1e-11)
        self.assertAlmostEqual(fit["loss"], -np.log((x @ fit["weights"])[0]), places=11)
        old = dict(weights=[0., 1.], intercepts=[], objective="cross_entropy")
        p = [[[.9, .1], [.4, .6]]]
        np.testing.assert_allclose(combine("classification", p, old)[0], [[.4, .6]])
        with self.assertRaisesRegex(ValueError, "below"):
            combine("classification", p, dict(old, min_weight=MIN_WEIGHT))

    def test_four_regression_coefficients_and_common_offset(self):
        # A noiseless case with independent prediction columns and a known
        # intercept. Recover the four coefficients and apply them to new rows.
        rng = np.random.default_rng(681)
        train = rng.normal(size=(45, 4))
        truth = np.array([.37, .22, .31, .10])
        fit = self.checked("regression", 1.25 + train @ truth, train)
        np.testing.assert_allclose(fit["weights"], truth, atol=2e-7)
        np.testing.assert_allclose(fit["intercepts"], 1.25, atol=2e-7)
        test = rng.normal(size=(9, 4))
        output, _ = combine("regression", test, fit)
        np.testing.assert_allclose(output, 1.25 + test @ truth, atol=1e-6)

    def test_invalid_fit_and_prediction_inputs(self):
        for task, y, x in [("regression", [1], [[2, 3]]), ("classification", ["a", "b"], [[1], [0]]),
                           ("regression", [1, np.nan], [[0, 0], [1, 1]]),
                           ("classification", ["a", "b"], [[1.1, .5], [1, .5]]),
                           ("regression", [1, 2], [[1, np.inf], [0, 1]]),
                           ("survival", [1, 2], [[1, 0], [0, 1]])]:
            with self.subTest(task=task, x=x), self.assertRaises(ValueError):
                fit_weights(task, y, x)
        reg = dict(weights=[.5, .5], intercepts=LEVELS.tolist())
        for fit in (dict(reg, weights=[-.1, 1.1]), dict(reg, weights=[.1, .8]),
                    dict(reg, intercepts=LEVELS[::-1]), dict(reg, intercepts=[0]),
                    dict(reg, objective="cross_entropy"), {}):
            with self.assertRaises(ValueError):
                combine("regression", [[1, 2]], fit)
        with self.assertRaises(ValueError):
            combine("regression", [[1e308, 1e308]], dict(reg, intercepts=[1e308] * 199))
        with self.assertRaises(ValueError):
            combine("classification", [[[.1, .1], [.4, .6]]], dict(weights=[.5, .5], intercepts=[]))


if __name__ == "__main__":
    unittest.main()
