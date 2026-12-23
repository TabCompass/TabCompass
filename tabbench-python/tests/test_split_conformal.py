"""Finite-sample checks for individual-outcome prediction intervals."""
from contextlib import redirect_stdout
import io
import json
import tempfile
import time
import unittest

import numpy as np
import pandas as pd

from tabcompass import run_split_conformal
from tabcompass._inference_worker import _conformal_bounds, _predict_intervals, _simulate_conformal
from tabcompass._tables import SOURCE_INDEX
from tabcompass.inference import _score_conformal, prepare_conformal
from tabcompass.web import create_app


def table(n):
    x = np.arange(n)
    return pd.DataFrame({"x": x, "cat": np.where(x % 2, "A", "B"), "y": 2*x + x % 5})


def options(**kwargs):
    args = dict(method="split_conformal", model="linear", context_size=10, seed=17,
                device="cpu", timeout_seconds=45, confidence=.95, repetitions=3,
                target="y", query_size=5)
    args.update(kwargs)
    return args


class ConformalMath(unittest.TestCase):
    def test_order_statistic_and_minimum_calibration(self):
        for p, m in ((.90, 9), (.95, 19), (.99, 99), (.95, 20), (.95, 100)):
            residual = np.arange(m, 0, -1, dtype=float)
            k = ((m+1)*round(100*p) + 99)//100
            lo, hi, radius, rank = _conformal_bounds(-residual, np.zeros(m), np.array([0., -2.]), p)
            self.assertEqual((radius, rank), (k, k))
            np.testing.assert_array_equal(lo, [-k, -2-k])
            np.testing.assert_array_equal(hi, [k, -2+k])
            if m in (9, 19, 99):
                with self.assertRaises(ValueError):
                    _conformal_bounds(residual[:-1], np.zeros(m-1), np.zeros(2), p)
                with self.assertRaises(ValueError):
                    run_split_conformal(confidence=p, calibration_size=m-1)

    def test_zero_width_nonfinite_and_wrong_shapes(self):
        a = np.ones(20)
        lo, hi, radius, _ = _conformal_bounds(a, a, a[:2], .95)
        np.testing.assert_array_equal(lo, hi)
        self.assertEqual(radius, 0.)
        for actual, fitted, pred in [(a, a[:1], a), (a, a, a[:, None]),
                                     (a*np.nan, a, a), (a, a, a*np.inf)]:
            with self.assertRaises(ValueError):
                _conformal_bounds(actual, fitted, pred, .95)

    def test_one_fit_and_query_permutation(self):
        ticks = []
        observed = []
        def predict(x, y, grid):
            observed.append((x.copy(), y.copy()))
            return grid.x.to_numpy()
        grid = pd.DataFrame({"x": np.arange(23)})
        preds, lo, hi, radius, k = _predict_intervals(
            np.arange(9), np.zeros(9), grid, np.arange(20)*2,
            predict, lambda: ticks.append(1), np.random.default_rng(8), .95)
        self.assertEqual((ticks, len(observed)), ([1], 1))
        self.assertEqual((radius, k), (19, 20))
        np.testing.assert_array_equal(observed[0][1], np.zeros(9))
        np.testing.assert_array_equal(preds, [20, 21, 22])
        np.testing.assert_array_equal(lo, [1, 2, 3])
        np.testing.assert_array_equal(hi, [39, 40, 41])

    def test_empirical_coverage_uses_fresh_responses(self):
        cfg = dict(context_size=12, query_size=30, calibration_size=99, seed=14,
                   confidence=.95, scenario="U1", repetitions=300)
        ticks = []
        result = _simulate_conformal(cfg, lambda x, y, q: q, lambda: ticks.append(1))
        self.assertEqual(len(ticks), 300)
        self.assertEqual(result["observation_count"], 9000)
        self.assertEqual(result["covered_count"]/9000, result["empirical_coverage"])
        self.assertAlmostEqual(result["empirical_coverage"], .95, delta=.02)
        self.assertTrue(3.4 < result["mean_width"] < 4.4)
        self.assertTrue(all(row["covered"] == (row["lower"] <= row["actual"] <= row["upper"])
                            for row in result["curve"]))


class ConformalTable(unittest.TestCase):
    def test_splits_disjoint_shared_and_no_query_labels(self):
        data = table(60)
        cfg, split = prepare_conformal(options(context_size=[5, 20]), data)
        self.assertEqual((len(split.train), len(split.calibration), len(split.query)), (20, 35, 5))
        ids = set(split.train.x) | set(split.calibration.x) | set(split.query.x)
        self.assertEqual(len(ids), 60)
        for frame in (split.train, split.calibration, split.query):
            self.assertEqual(frame.columns.tolist(), ["x", "cat"])
        self.assertEqual(cfg["calibration_size"], 35)
        _, another = prepare_conformal(options(context_size=20, model="tree"), data)
        np.testing.assert_array_equal(split.rows, another.rows)
        np.testing.assert_array_equal(split.calibration_y, another.calibration_y)
        np.testing.assert_array_equal(split.train_y, another.train_y)

    def test_source_rows_and_auto_reduction(self):
        data = table(30)
        data.index = pd.Index(np.arange(30)*2, name=SOURCE_INDEX)
        cfg, split = prepare_conformal(options(), data)
        self.assertEqual((cfg["query_size"], cfg["calibration_size"]), (1, 19))
        self.assertEqual(split.rows[0], split.query.index[0]+1)
        with self.assertRaises(ValueError):
            prepare_conformal(options(query_rows=[2]), data)
        with self.assertRaises(ValueError):
            prepare_conformal(options(), table(29))
        with self.assertRaises(ValueError):
            prepare_conformal(options(query_rows=[1, 3]), data)
        data.loc[0, "y"] = np.nan
        cfg, split = prepare_conformal(options(query_rows=[1]), data)
        self.assertEqual((cfg["query_rows"], split.rows.tolist()), ([1], [1]))

    def test_held_out_labels_cannot_change_intervals(self):
        data = table(54).astype({"y": float})
        rows = [50, 1, 5]
        kwargs = dict(model="linear", data=data, context_size=20, query_rows=rows,
                      target="y", calibration_size=25, confidence=.90, seed=44)
        events = []
        first = run_split_conformal(**kwargs, progress_callback=events.append)
        self.assertEqual(events[-1]["completed"], 1)
        self.assertEqual(events[-1]["total"], 1)
        hits = sum(pt["lower"] <= data.at[pt["row"] - 1, "y"] <= pt["upper"] for pt in first["curve"])
        data.loc[np.array(rows)-1, "y"] = [np.nan, 1.e10, -1.e10]
        second = run_split_conformal(**kwargs)
        self.assertEqual(first["curve"], second["curve"])
        self.assertEqual([pt["row"] for pt in second["curve"]], rows)
        for pt in first["curve"]:
            self.assertEqual(set(pt), {"row", "prediction", "lower", "upper"})
            self.assertAlmostEqual(pt["prediction"]-pt["lower"], first["radius"])
            self.assertAlmostEqual(pt["upper"]-pt["prediction"], first["radius"])
        self.assertEqual((first["observation_count"], first["covered_count"], first["empirical_coverage"]),
                         (3, hits, hits / 3))
        self.assertEqual((second["observation_count"], second["covered_count"], second["empirical_coverage"]),
                         (2, 0, 0.0))
        data.loc[np.array(rows)-1, "y"] = np.nan
        missing = run_split_conformal(**kwargs)
        self.assertEqual(first["curve"], missing["curve"])
        self.assertEqual(missing["observation_count"], 0)
        self.assertIsNone(missing["empirical_coverage"])

    def test_coverage_includes_endpoints_and_uses_source_row_order(self):
        data = table(60).astype({"y": float})
        data.index = pd.Index(np.arange(60)*2, name=SOURCE_INDEX)
        rows = [9, 1, 15, 3]
        data.loc[np.array(rows)-1, "y"] = [9, 7, np.nan, 12]
        _, split = prepare_conformal(options(query_rows=rows), data)
        curve = [dict(row=r, lower=7, upper=9) for r in rows]
        result = _score_conformal(dict(curve=curve), split)
        self.assertEqual((result["covered_count"], result["observation_count"]), (2, 3))
        self.assertEqual(result["empirical_coverage"], 2 / 3)
        self.assertEqual(result["outside_rows"], [3])
        self.assertEqual(result["missing_rows"], [15])
        with self.assertRaises(ValueError):
            _score_conformal(dict(curve=curve[::-1]), split)

    def test_demo_grid_shares_outcomes_and_reports_true_work(self):
        events = []
        output = run_split_conformal(model=["linear", "tree"], context_size=[10, 15],
                                     repetitions=2, calibration_size=19, query_size=6, progress_callback=events.append)
        self.assertEqual((output["succeeded"], events[-1]["total"], events[-1]["completed"]), (4, 8, 8))
        first = output["results"][0]["curve"]
        for setting in output["results"]:
            self.assertEqual(setting["observation_count"], 12)
            self.assertEqual([r["actual"] for r in setting["curve"]], [r["actual"] for r in first])
            self.assertNotIn("bootstrap", setting)


class ConformalWeb(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.client = create_app("R", history_dir=temp.name).test_client()

    def post(self, path, **data):
        return self.client.post(path, data=data, headers={"X-TabCompass":"1"})

    def test_upload_queue_and_export(self):
        raw = "x,note,y\n" + "".join(f"{i},DO_NOT_PERSIST,{i*i if i else ''}\n" for i in range(40))
        response = self.post("/inference/jobs", dataset="upload", scenario="real", target="y",
                             file=(io.BytesIO(raw.encode()), "values.csv"), context_size="10, 15",
                             method="split_conformal", column_roles=json.dumps({"note": "ignore"}),
                             inference_model="linear", query_rows="19, 1, 7-8", repetitions=100)
        self.assertEqual(response.status_code, 202, response.get_data())
        job = response.json
        self.assertEqual(job["total"], 2)
        self.assertIsNone(job["settings"]["calibration_size"])
        self.assertEqual(job["calibration_rows"], 21)
        self.assertEqual(job["settings"]["features"], ["x"])
        endpoint = "/inference/jobs/" + job["id"] + "/result"
        until = time.monotonic() + 30
        while time.monotonic() < until:
            response = self.client.get(endpoint)
            if response.status_code != 409 or response.json["error"] not in ("queued", "running"):
                break
            time.sleep(.05)
        self.assertEqual(response.status_code, 200, response.get_data())
        out = response.json
        self.assertEqual(out["method"], "split_conformal")
        self.assertEqual(out["observed_by_row"], {"19":324, "7":36, "8":49})
        self.assertNotIn(b"observed_by_row", self.client.get("/inference/jobs").data)
        for setting, summary in zip(out["results"], out["comparison"]):
            self.assertEqual([p["row"] for p in setting["curve"]], [19, 1, 7, 8])
            self.assertEqual(setting["missing_rows"], [1])
            self.assertEqual(setting["outside_rows"], [
                p["row"] for p in setting["curve"] if p["row"] != 1
                and not p["lower"] <= (p["row"] - 1)**2 <= p["upper"]])
            self.assertEqual(setting["calibration_size"], 21)
            expected = sum(p["lower"] <= (p["row"] - 1)**2 <= p["upper"]
                           for p in setting["curve"] if p["row"] != 1)
            for item in (setting, summary):
                self.assertEqual((item["observation_count"], item["covered_count"], item["empirical_coverage"]),
                                 (3, expected, expected/3))
        path = "/experiments/" + out["experiment_id"]
        self.assertNotIn(b"DO_NOT_PERSIST", self.post(path).data)
        self.assertNotIn(b"observed_by_row", self.post(path).data)
        for lang in ("Python", "R"):
            code = self.post(path + "/code", language=lang).json["code"]
            self.assertIn("run_split_conformal(", code)
            self.assertIn("query_rows=", code)
            self.assertNotIn("query_size=", code)
            self.assertNotIn("bootstrap", code)
            self.assertNotIn("method=", code)
            if lang == "Python":
                compile(code, "replay.py", "exec")

    def test_builtin_and_simulated_codes_reproduce_curves(self):
        for inputs in [dict(dataset="uci_165", target="Concrete compressive strength",
                            scenario="real", query_rows="3, 6, 9"), dict(scenario="U1", repetitions=2)]:
            resp = self.post("/run", **inputs, method="split_conformal", evaluation="inference",
                             context_size=12, calibration_size=25, inference_model="linear")
            self.assertEqual(resp.status_code, 200, resp.get_data())
            out = resp.json
            code = self.post("/experiments/" + out["experiment_id"] + "/code", language="Python").json["code"]
            namespace = {}
            with redirect_stdout(io.StringIO()):
                exec(compile(code, "replay.py", "exec"), namespace)
            self.assertEqual(namespace["result"]["curve"], out["curve"])
            self.assertEqual(namespace["result"]["empirical_coverage"], out["empirical_coverage"])

    def test_invalid_settings_never_queue(self):
        for bad in [dict(method="unrecognized"), dict(calibration_size="2.1"),
                    dict(calibration_size="18"), dict(confidence=".99", calibration_size=98)]:
            args = dict(method="split_conformal", context_size=12)
            args.update(bad)
            self.assertEqual(self.post("/inference/jobs", **args).status_code, 400)
        self.assertEqual(self.client.get("/inference/jobs").json, [])
