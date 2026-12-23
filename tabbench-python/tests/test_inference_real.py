"""Real TabCUQ queries are held out and have no known ground-truth mean."""
import json
import unittest

import numpy as np
import pandas as pd

from tabcompass import run_tabcuq
from tabcompass._inference_worker import _estimate, predictor
from tabcompass._tables import SOURCE_INDEX
from tabcompass.inference import _real_split, validate_real_data


class RealTabCUQTest(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(dict(
            x=np.arange(30, dtype=float),
            group=["A", "B", "A", None, "B"] * 6,
            y=np.linspace(-5, 30, 30),
        ))
        self.data.loc[3, "x"] = np.nan
        self.data.loc[4, "y"] = np.nan

    def test_shared_queries_intervals_only_and_progress(self):
        events = []
        result = run_tabcuq(data=self.data, target="y", context_size=[10, 23], bootstrap=4, repetitions=5,
                            confidence=.90, progress_callback=events.append)
        self.assertEqual(result["query_size"], 6)
        self.assertEqual(result["nominal"], .90)
        self.assertEqual(result["scenario"], "real")
        for key in ("truth", "coverage", "covered_contexts", "width", "first_context", "estimate"):
            self.assertNotIn(key, json.dumps(result))
        self.assertEqual(events[-1]["completed"], 20)
        self.assertEqual(events[-1]["total"], 20)
        first, second = result["results"]
        queries = [row["row"] for row in first["curve"]]
        self.assertEqual(queries, [row["row"] for row in second["curve"]])
        self.assertEqual(len(set(queries)), 6)
        self.assertNotIn(5, queries)
        for row in first["curve"] + second["curve"]:
            self.assertEqual(set(row), {"row", "lower", "upper"})
            self.assertLessEqual(row["lower"], row["upper"])

    def test_no_held_out_target_leakage_or_query_dependent_preprocessing(self):
        args = dict(target="y", context_size=18, query_size=5, seed=29, bootstrap=4)
        initial = run_tabcuq(data=self.data, **args)["curve"]
        changed = self.data.copy()
        query = [r["row"] - 1 for r in initial]
        changed.loc[query, "y"] = 1e8
        self.assertEqual(initial, run_tabcuq(data=changed, **args)["curve"])
        changed.loc[query[-1], ["x", "group"]] = [1e6, "new"]
        self.assertEqual(initial[:-1], run_tabcuq(data=changed, **args)["curve"][:-1])

    def test_nested_contexts_preserve_source_row_numbers(self):
        self.data.index = pd.Index(np.arange(len(self.data)) * 10, name=SOURCE_INDEX)
        small, _, query, rows = _real_split(self.data, "y", "x", 10, 42, 5)
        large, _, _, other_rows = _real_split(self.data, "y", ["x"], [10, 18], 42, 5)
        pd.testing.assert_frame_equal(small, large.iloc[:10])
        self.assertTrue(large.index.intersection(query.index).empty)
        np.testing.assert_array_equal(query.index + 1, rows)
        np.testing.assert_array_equal(other_rows, rows)
        result = run_tabcuq(data=self.data, target="y", features="x", context_size=10, query_size=5, bootstrap=2)
        np.testing.assert_array_equal([r["row"] for r in result["curve"]], rows)

    def test_chosen_rows_are_disjoint_ordered_and_can_be_unlabelled(self):
        args = dict(target="y", context_size=[12, 26], bootstrap=3, query_size=1)
        selected = [29, 5, 7, 8]
        result = run_tabcuq(data=self.data, query_rows="29，5、7 – 8", **args)
        self.assertEqual(result["query_size"], 4)
        changed = self.data.copy()
        changed.loc[np.array(selected) - 1, "y"] = 1e9
        again = run_tabcuq(data=changed, query_rows=selected, **args)
        for before, after in zip(result["results"], again["results"]):
            self.assertEqual([r["row"] for r in before["curve"]], selected)
            self.assertEqual(before["curve"], after["curve"])
            self.assertEqual(before["query_rows"], selected)
        with self.assertRaisesRegex(ValueError, "26 labelled"):
            validate_real_data(self.data, "y", context_size=27, query_rows=selected)

    def test_source_row_mapping_and_manual_validation(self):
        self.data.index = pd.Index(np.arange(30) * 3, name=SOURCE_INDEX)
        selected = np.array([88, 4, 1])
        fit, _, query, rows = _real_split(self.data, "y", None, 15, 11, 20, selected)
        np.testing.assert_array_equal(rows, selected)
        np.testing.assert_array_equal(query.index + 1, selected)
        self.assertTrue(fit.index.intersection(query.index).empty)
        for bad in (2, [0], [-1], [1, 1], [True], [1.5], [np.nan], [], "1,4,4", "3.2", "9-2",
                    "1-999999999", "1-2001", "1,2-4,3", "n/a", "", [1, None], np.ones((3, 1))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_real_data(self.data, "y", context_size=10, query_rows=bad)
        self.assertEqual(validate_real_data(self.data, "y", context_size=10, query_rows=4), 1)
        with self.assertRaises(ValueError):
            run_tabcuq(query_rows=[1])

    def test_validation_before_queueing(self):
        valid = dict(data=self.data, target="y", features=None, context_size=12)
        self.assertEqual(validate_real_data(**valid), 17)
        for invalid in [dict(data=None), dict(target="group"), dict(target="absent"), dict(context_size=29),
                        dict(features=["y"]), dict(features=["bad"]), dict(features=[]), dict(features=["x", "x"]),
                        dict(query_size=0), dict(query_size=True), dict(query_size=2001)]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_real_data(**dict(valid, **invalid))
        with self.assertRaises(ValueError):
            run_tabcuq(scenario="real")

    def test_multivariate_kernel_matches_explicit_distances(self):
        rng = np.random.default_rng(3)
        x, q, y = rng.normal(size=(20, 3)), rng.normal(size=(7, 3)), rng.normal(size=20)
        h = len(x) ** (-1 / (4 + x.shape[1]))
        w = np.exp(-.5 * np.sum(((q[:, None] - x) / h) ** 2, axis=2))
        np.testing.assert_allclose(predictor(dict(model="kernel"))(x, y, q), (w @ y) / w.sum(axis=1))

    def test_online_real_intervals_match_original_bootstrap_formula(self):
        def fit(x, y, query):
            return np.full(len(query), y.mean())

        def estimate(x):
            return _estimate(x, np.arange(13.), x[:3], fit, lambda: None,
                             np.random.default_rng(3), np.random.default_rng(9), 50, .90)

        x = np.arange(13.)
        np.testing.assert_allclose(estimate(x)[1], estimate(x[:, None])[1])
