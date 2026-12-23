"""Training-only comparison baselines on the held-out rows."""
import unittest
import numpy as np
from tabcompass.benchmark import _reference_predictions, _reference_summary


class BaselineTest(unittest.TestCase):
    def test_training_mean_on_heldout_rows(self):
        y = np.array([1., 3., 5., 7., 2., 9.])
        scores = _reference_predictions(y, np.arange(4), np.array([4, 5]), "regression")
        self.assertEqual(set(scores), {"rmse", "mae"})
        self.assertAlmostEqual(scores["rmse"], np.sqrt(14.5))
        self.assertAlmostEqual(scores["mae"], 3.5)
        self.assertAlmostEqual(100 * (1 - 0.5 * np.sqrt(14.5) / scores["rmse"]), 50)

    def test_constant_targets_and_training_majority(self):
        s=_reference_predictions(np.array([1.,2.,8.,8.]),[0,1],[2,3],"regression")
        self.assertEqual(set(s), {"rmse", "mae"})
        s2=dict(s,rmse=.5)
        self.assertEqual(_reference_summary([{"baseline":s},{"baseline":s2}]),dict(rmse=3.5,mae=6.5))
        s=_reference_predictions(np.array(["x","y","y","x","x","y"]),[0,1,2],[3,4,5],"classification")
        self.assertAlmostEqual(s["accuracy"],1/3)
