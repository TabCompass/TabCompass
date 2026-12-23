"""The ranking metric is squared Pearson correlation, including for saved predictions."""
from contextlib import closing
import json
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tabcompass import __version__, run_benchmark
from tabcompass.benchmark import _pearson_r2, _score_result, _summarize, _best_on_metric
from tabcompass.study import Experiments, export_script


class MetricTest(unittest.TestCase):
    def test_agrees_with_correlation_in_both_directions(self):
        y = [-1, 0, 1]
        for prediction, expected in [([9, 10, 11], 1), ([1, 0, -1], 1), ([1, -1, 1], 0),
                                     ([0, 2, 2], .75), ([100, 99, 99], .75)]:
            with self.subTest(prediction=prediction):
                _, scores, _ = _score_result(y, {"predictions": prediction}, "regression")
                self.assertAlmostEqual(scores["pearson_r2"], expected)
                self.assertEqual(set(scores), {"rmse", "mae", "pearson_r2"})
        for n in [2, 5, 50, 200]:
            rng = np.random.default_rng(n)
            y, p = rng.normal(size=(2, n))
            self.assertAlmostEqual(_pearson_r2(y, p), statistics.correlation(y, p)**2)
            self.assertAlmostEqual(_pearson_r2(y*1e220, p*1e-220), statistics.correlation(y, p)**2)
            self.assertTrue(0 <= _pearson_r2(y, y) <= 1)
        self.assertAlmostEqual(_pearson_r2([1e308, 0, -1e308], [-1, 0, 1]), 1)
        self.assertAlmostEqual(_pearson_r2(1e15+np.arange(3), [2, 1, 1]), .75)

    def test_undefined_metrics_excluded_even_if_only_one_fold_is_constant(self):
        for a, b in [([], []), ([1], [1]), ([1, 1], [2, 3]), ([2, 3], [1, 1]),
                     ([1, np.nan], [2, 3]), (np.arange(14), np.full(14, 0.1))]:
            self.assertTrue(np.isnan(_pearson_r2(a, b)))
        rows = [dict(model=m, fold=f, status="ok", message="", seconds=.1, pearson_r2=s)
                for m, values in [("tree", [.6, .8]), ("linear", [.7000000000001, .7]),
                                  ("knn", [1, np.nan]), ("boosting", [0, 0])]
                for f, s in enumerate(values, 1)]
        summary = _summarize(pd.DataFrame(rows), "pearson_r2", 2)
        ranked = summary.set_index("model")
        self.assertAlmostEqual(ranked.at["tree", "pearson_r2"], .7)
        self.assertEqual(ranked.at["tree", "rank"], 1)
        self.assertEqual(ranked.at["linear", "rank"], 1)
        self.assertAlmostEqual(ranked.at["tree", "win_rate"], .5)
        self.assertEqual(ranked.at["boosting", "rank"], 3)
        self.assertTrue(np.isnan(ranked.at["knn", "rank"]))
        best = _best_on_metric(summary, "pearson_r2")
        self.assertEqual(best["tied_models"], ["tree", "linear"])
        self.assertEqual(best["direction"], "max")

    def test_constant_prediction_does_not_win_or_fail_the_run(self):
        data = pd.DataFrame(dict(x=range(40), y=range(40)))
        with patch("tabcompass.benchmark._run_model", return_value=dict(predictions=[.1]*10, device="cpu")):
            out = run_benchmark(data, "y", "regression", "linear", primary_metric="pearson_r2")
        self.assertEqual(out["scores"].status.iloc[0], "ok")
        self.assertIsNone(out["recommendation"])
        self.assertTrue(pd.isna(out["scores"]["rank"].iloc[0]))
        self.assertIsNone(out["folds"][0]["scores"][0]["pearson_r2"])
        self.assertEqual(set(out["baseline"]), {"rmse", "mae"})
        with self.assertRaisesRegex(ValueError, "metric"):
            run_benchmark(data, "y", "regression", "tree", primary_metric="r_squared")

    def test_primary_metric_tuning_wins_and_recommendation(self):
        data = pd.DataFrame(dict(x=np.arange(72), y=np.arange(72)**2 + np.arange(72) % 4))
        out = run_benchmark(data, "y", "regression", ["tree", "linear"], primary_metric="pearson_r2",
                            split_mode="kfold", n_splits=2, tune="auto", device="cpu")
        self.assertTrue(out["scores"].status.eq("ok").all(), out["scores"].message)
        self.assertEqual(out["scores"].set_index("model").at["tree", "validation_metric"], "pearson_r2")
        self.assertEqual(out["recommendation"]["direction"], "max")
        self.assertAlmostEqual(out["recommendation"]["value"], out["scores"].pearson_r2.max())
        self.assertNotIn("r_squared", out["scores"])
        for row in out["scores"].itertuples():
            predicted = out["predictions"].loc[lambda q: q.model == row.model]
            checks = [statistics.correlation(f.actual, f.predicted)**2 for _, f in predicted.groupby("fold")]
            self.assertAlmostEqual(row.pearson_r2, statistics.fmean(checks))
            self.assertAlmostEqual(row.pearson_r2_std, statistics.stdev(checks))

    def test_old_history_recomputes_only_in_memory(self):
        cfg = dict(task="regression", target="y", split_mode="repeated",
                   primary_metric="r_squared", models=["linear", "tree"])
        scores = [dict(model=m, status="ok", r_squared=-.4, r_squared_std=.1, validation_metric="r_squared",
                       validation_score=.2, rank=1, win_rate=1., n_test=3) for m in cfg["models"]]
        folds = [dict(fold=f, scores=scores, baseline={"r_squared": -.1}) for f in (1, 2)]
        preds = [dict(model=m, fold=f, actual=y, predicted=p)
                 for m, f, values in [("linear", 1, [4, 3, 2]), ("linear", 2, [1, 3, 3]),
                                      ("tree", 1, [1, 1, 1]), ("tree", 2, [1, 2, 3])]
                 for y, p in enumerate(values)]
        old = dict(metric="r_squared", value=-.4, model="tree")
        output = dict(task="regression", scores=scores, predictions=preds, primary_metric="r_squared",
                      baseline={"r_squared": -.5}, folds=folds, n_splits=2, recommendation=old,
                      recommendations=dict(point=old))
        with TemporaryDirectory() as directory:
            history = Experiments(Path(directory))
            key = history.save(cfg, dict(dataset="warpbreaks", fingerprint="abc"), output)
            def data_on_disk():
                with closing(history.connection()) as db:
                    return db.execute("SELECT info, payload FROM runs WHERE id=?", (key,)).fetchone()
            original = data_on_disk()
            self.assertIsNone(history.listing()[0]["best"])
            rec = history.load(key)
            self.assertEqual(rec["version"], __version__)
            view = rec["result"]
            self.assertTrue(view["recomputed_primary"])
            self.assertEqual(view["recommendation"]["model"], "linear")
            self.assertAlmostEqual(view["recommendation"]["value"], .875)
            self.assertIsNone(view["scores"][1]["rank"])
            self.assertIsNone(view["scores"][1]["pearson_r2"])
            self.assertNotIn("r_squared", json.dumps(rec, allow_nan=False))
            for lang in ["R", "Python"]:
                self.assertIn("pearson_r2", export_script(rec, lang))
            self.assertEqual(data_on_disk(), original)
