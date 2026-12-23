"""Incremental comparisons must preserve metrics without retaining fitted estimators."""
from contextlib import closing
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tabcompass import run_benchmark, tab_dataset
from tabcompass import _reuse
from tabcompass.study import Experiments
from tabcompass.web import create_app


def prediction(work, job, timeout):
    """Deterministic worker with real train/test arrays for each outer and inner fold."""
    if "oof_parts" in job:
        inner = {k: v for k, v in job.items() if k != "oof_parts"}
        return {"oof": [prediction(work / str(i), inner, timeout)
                        for i in range(len(job["oof_parts"]))]}
    with np.load(work / "data.npz", allow_pickle=False) as part:
        x, y = part["test"], part["y"]
    shift = {"tree": -.3, "linear": .15, "knn": .05, "random_forest": .2}.get(job["model"], 0.)
    if job["task"] == "classification":
        labels = np.unique(y)
        p = np.exp(np.outer(x[:, 0] + shift, np.linspace(-1, 1, len(labels))))
        p /= p.sum(axis=1, keepdims=True)
        return dict(device="cpu", classes=labels.tolist(), probabilities=p,
                    predictions=labels[np.argmax(p, axis=1)].tolist())
    center = np.mean(y) + x[:, 0] + shift
    return dict(device="cpu", predictions=center.tolist(),
                quantiles=center[:, None] + np.linspace(-2, 2, 199)[None, :])


class IncrementalTest(unittest.TestCase):
    def setUp(self):
        self.iris = tab_dataset("iris")
        self.data = pd.DataFrame(dict(x=np.arange(48), group=np.arange(48)//4,
                                      y=2 + np.sin(np.arange(48)) + np.arange(48)/7))
        self.models = ["linear", "tree"]
        self.more = self.models + ["knn"]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.hist = Experiments(tmp.name)
        self.folder = tmp.name

    def compare(self, old, new):
        pd.testing.assert_frame_equal(old["predictions"], new["predictions"])
        for field in ("recommendation", "recommendations", "interval_coverage", "calibration", "baseline"):
            self.assertEqual(old[field], new[field], field)
        keep = [k for k in new["scores"] if k not in ("seconds", "reused", "reused_folds")]
        pd.testing.assert_frame_equal(old["scores"][keep], new["scores"][keep])
        for a, b in zip(old["folds"], new["folds"]):
            self.assertEqual(a["stacking"], b["stacking"])

    @patch("tabcompass.benchmark._run_model", side_effect=prediction)
    def test_regression_multiple_folds_quantiles_and_stacks(self, worker):
        def evaluate(models, **kw):
            return run_benchmark(self.data, "y", "regression", models, stacking="auto", ensemble=True,
                                 split_mode="group_kfold", split_column="group", n_splits=2,
                                 primary_metric="pinball_p90", **kw)
        first = evaluate(self.models)
        self.assertTrue((first["scores"].status == "ok").all(), first["scores"].message)
        state = json.loads(json.dumps(first["reuse_state"]))
        worker.reset_mock()
        events = []
        extended = evaluate(self.more, previous_result=first, progress_callback=events.append)
        self.assertEqual(worker.call_count, 4)
        self.assertTrue(all(v.args[1]["model"] == "knn" for v in worker.call_args_list))
        self.assertEqual(extended["reuse"]["models"], self.models)
        self.assertEqual(extended["reuse"]["crossfits"], 4)
        self.assertEqual(state, first["reuse_state"])
        self.assertEqual(sum(e.get("reused",False) for e in events if e["type"] == "finished"), 8)
        self.assertTrue(np.isfinite(extended["scores"]["crps"]).all())
        self.compare(extended, evaluate(self.more))
        worker.reset_mock()
        more = evaluate(self.more[::-1], previous_result=extended)
        worker.assert_not_called()
        self.assertEqual(more["reuse"]["models"], self.more[::-1])

    @patch("tabcompass.benchmark._run_model", side_effect=prediction)
    def test_exact_previous_release_with_identical_fits(self, worker):
        def evaluate(models, **kw):
            return run_benchmark(self.iris, "Species", "classification", models, stacking="auto", **kw)
        with patch.object(_reuse, "VERSION", "0.16.0"), patch.object(
                _reuse, "release_info", return_value={"catalog_sha256": _reuse._CATALOG_016}):
            previous = dict(reuse_state=evaluate(self.models)["reuse_state"], _expected=self.models)
        worker.reset_mock()
        with patch.object(_reuse, "VERSION", "0.17.0"):
            extended = evaluate(self.more, previous_result=previous)
            self.assertEqual(extended["reuse"]["models"], self.models)
            self.assertTrue(all(v.args[1]["model"] == "knn" for v in worker.call_args_list))
            self.assertEqual(evaluate(self.more, previous_result=extended)["reuse"]["models"], self.more)
            with self.assertRaisesRegex(ValueError, "no longer match"):
                evaluate(self.models, previous_result=previous, seed=100)
        with patch.object(_reuse, "VERSION", "0.16.1"):
            with self.assertRaisesRegex(ValueError, "no longer match"):
                evaluate(self.models, previous_result=previous)

    @patch("tabcompass.benchmark._run_model", side_effect=prediction)
    def test_classification_probabilities_and_missing_inner_fits(self, worker):
        def evaluate(models, **kw):
            return run_benchmark(self.iris, "Species", "classification", models, tune="auto", **kw)
        first = evaluate(self.models)
        worker.reset_mock()
        updated = evaluate(self.more, previous_result=first, stacking="auto", ensemble=True)
        self.assertEqual([(x.args[1]["model"], "oof_parts" in x.args[1]) for x in worker.call_args_list],
                         [("knn", False), ("linear", True), ("tree", True), ("knn", True)])
        self.compare(updated, evaluate(self.more, stacking="auto", ensemble=True))
        self.assertTrue(np.isfinite(updated["scores"].brier).all())
        worker.reset_mock()
        changed = evaluate(self.more, previous_result=updated, primary_metric="accuracy")
        self.assertEqual(changed["reuse"]["models"], ["linear", "knn"])
        self.assertEqual([x.args[1]["model"] for x in worker.call_args_list], ["tree"])

    @patch("tabcompass.benchmark._run_model", side_effect=prediction)
    def test_changed_data_and_settings_are_misses(self, worker):
        def evaluate(data, **kw):
            return run_benchmark(data, "y", "regression", self.models, **kw)
        first = evaluate(self.data)
        altered = self.data.copy()
        altered.loc[0, "x"] += 1
        altered_label = self.data.copy()
        altered_label.loc[0, "y"] += .01
        for frame, options in [(altered, {}), (altered_label, {}), (self.data.iloc[::-1], {}),
                               (self.data, {"seed": 43}), (self.data, {"train_fraction": .8}),
                               (self.data, {"column_roles":{"group":"ignore"}}),
                               (self.data, {"device":"cpu"})]:
            with self.subTest(options=options):
                worker.reset_mock()
                new = evaluate(frame, previous_result=first, **options)
                self.assertFalse(new["reuse"]["models"])
                self.assertEqual(worker.call_count, len(self.models))
        worker.reset_mock()
        with patch("tabcompass._reuse._runtime_id", side_effect=lambda m,t,d: "updated" if m == "tree" else None):
            new = evaluate(self.data, previous_result=first)
        self.assertEqual(new["reuse"]["models"], ["linear"])
        self.assertEqual(worker.call_count, 1)
        # A missing entry in the programmatic interface never substitutes zeros.
        key = next(iter(first["reuse_state"]))
        first["reuse_state"][key] = "invalid"
        worker.reset_mock()
        repeat = evaluate(self.data, previous_result=first)
        self.assertEqual(len(repeat["reuse"]["models"]), 1)
        self.assertEqual(worker.call_count, 1)

    @patch("tabcompass.benchmark._run_model", side_effect=prediction)
    def test_same_weights_at_different_path_and_same_path_changed_contents(self, worker):
        def run(path, previous=None):
            return run_benchmark(self.data, "y", "regression", self.models,
                                 model_options={"tree":{"weights_path":path}}, previous_result=previous)
        path = Path(self.folder) / "example.weights"
        path.write_bytes(b"first")
        first = run(path)
        moved = path.with_name("renamed.weights")
        path.rename(moved)
        worker.reset_mock()
        self.assertEqual(run(moved, first)["reuse"]["models"], self.models)
        worker.assert_not_called()
        moved.write_bytes(b"other")
        self.assertEqual(run(moved, first)["reuse"]["models"], ["linear"])
        self.assertEqual(worker.call_count, 1)

    @patch("tabcompass.benchmark._run_model")
    def test_failures_are_retried_and_cache_is_bounded(self, worker):
        def flaky(work, job, timeout):
            if job["model"] == "tree":
                raise RuntimeError("model failed")
            return prediction(work, job, timeout)
        worker.side_effect = flaky
        run = lambda **kw: run_benchmark(self.data, "y", "regression", self.models, **kw)
        old = run()
        self.assertEqual(old["reuse"]["available"], ["linear"])
        worker.side_effect = prediction
        worker.reset_mock()
        new = run(previous_result=old)
        self.assertEqual(worker.call_count, 1)
        self.assertEqual(new["reuse"]["models"], ["linear"])
        with patch.object(_reuse, "MAX_STATE", 10):
            limited = run()
        self.assertTrue(limited["reuse"]["limited"])
        self.assertFalse(limited["reuse_state"])
        self.assertTrue((limited["scores"].status == "ok").all())
        raw = _reuse._pack("key", {"oof":np.arange(10.), "checkpoint":"/hidden", "data":"secret"}, 2.)
        self.assertIsNone(_reuse._unpack("other", raw))
        self.assertIsNone(_reuse._unpack("key", raw[:-5]))
        self.assertEqual(set(_reuse._unpack("key", raw)[0]), {"oof"})
        with patch.object(_reuse, "MAX_PART", 20):
            self.assertIsNone(_reuse._unpack("key", raw))

    def web(self, models, before=None, edition="Python", **options):
        client = create_app(edition, history_dir=self.folder).test_client()
        data = dict(dataset="upload", file=(BytesIO(self.data.to_csv(index=False).encode()), "demo.csv"),
                    target="y", task="regression", fraction=".75", seed="42", model=models, stacking="auto")
        if before:
            data["reuse_experiment"] = before
        response = client.post("/run/stream", data={**data, **options}, headers={"X-TabCompass":"1"})
        return json.loads(response.data.splitlines()[-1])

    @patch("tabcompass.benchmark._run_model", side_effect=prediction)
    def test_history_is_local_shared_by_both_interfaces_and_refcounted(self, worker):
        first = self.web(self.models)["result"]
        run_id = first["experiment_id"]
        self.assertNotIn("reuse_state", first)
        self.assertNotIn("reuse_state", self.hist.load(run_id)["result"])
        worker.reset_mock()
        second = self.web(self.more, run_id, "R")["result"]
        self.assertEqual(worker.call_count, 2)
        self.assertEqual(second["reuse"]["models"], self.models)
        self.assertEqual(first["scores"], self.hist.load(run_id)["result"]["scores"])
        with closing(self.hist.connection()) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM replay_parts").fetchone()[0], 6)
            self.assertEqual(db.execute("SELECT count(*) FROM replay_links").fetchone()[0], 10)
        self.hist.delete(run_id)
        worker.reset_mock()
        self.assertEqual(self.web(self.more, run_id)["type"], "error")
        new_id = second["experiment_id"]
        self.assertEqual(self.web(self.more, new_id, seed="17")["type"], "error")
        worker.assert_not_called()
        self.assertEqual(len(self.hist.reusable(new_id, self.more)["reuse_state"]), 6)
        self.hist.delete_many([new_id])
        with closing(self.hist.connection()) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM replay_parts").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT count(*) FROM replay_links").fetchone()[0], 0)

    @patch("tabcompass.benchmark._run_model", side_effect=prediction)
    def test_history_without_extra_cache_when_storage_fails(self, worker):
        with patch.object(Experiments, "_save_parts", side_effect=sqlite3.OperationalError("no room")):
            with self.assertLogs("tabcompass.web", "WARNING"):
                saved = self.web(self.models)["result"]
        self.assertTrue(saved["reuse"]["limited"])
        self.assertFalse(saved["reuse"]["available"])
        self.assertEqual(len(self.hist.listing()), 1)
        self.assertEqual(self.hist.load(saved["experiment_id"])["result"]["scores"], saved["scores"])

    @patch("tabcompass.benchmark._run_model", side_effect=prediction)
    def test_explicit_subset_after_tuning_change(self, worker):
        first = self.web(self.models, tune="auto")["result"]
        worker.reset_mock()
        updated = self.web(self.more, first["experiment_id"], reuse_model="linear")["result"]
        self.assertEqual(updated["reuse"]["models"], ["linear"])
        self.assertEqual(updated["reuse"]["crossfits"], 1)
        self.assertEqual(sorted(c.args[1]["model"] for c in worker.call_args_list),
                         ["knn", "knn", "tree", "tree"])

    @patch("tabcompass.benchmark._run_model", side_effect=prediction)
    def test_eviction_never_removes_the_score_or_triggers_a_full_web_rerun(self, worker):
        with patch.object(_reuse, "MAX_HISTORY", 1):
            original = self.web(self.models)["result"]
        key = original["experiment_id"]
        saved = self.hist.load(key)["result"]
        self.assertEqual(saved["scores"], original["scores"])
        self.assertEqual(saved["reuse"]["available"], [])
        self.assertTrue(saved["reuse"]["limited"])
        worker.reset_mock()
        self.assertEqual(self.web(self.more, key)["type"], "error")
        worker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
