"""Regression catalog parity, refitting, and held-out data isolation."""
import os
import sys
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tabcompass._inference_worker import CORE_MODELS, _estimate, predictor
from tabcompass.catalog_adapters import OPTIONAL, supports_task
from tabcompass.inference import CATALOG_MODELS, UQ_MODELS, validate_settings


class TestCatalogUQ(unittest.TestCase):
    def test_every_regression_entry_has_a_route(self):
        self.assertEqual(set(CATALOG_MODELS), {key for key in OPTIONAL if supports_task(key, "regression")})
        self.assertEqual(len(UQ_MODELS), len(set(CORE_MODELS) | set(CATALOG_MODELS)))
        for key in OPTIONAL:
            with self.subTest(key=key):
                args = (key, 50, 2, 1, 42, "auto", 60, "U1", .95)
                if supports_task(key, "regression"):
                    self.assertEqual(validate_settings(*args)["model"], key)
                else:
                    with self.assertRaisesRegex(ValueError, "regressor"):
                        validate_settings(*args)

    def test_catalog_worker_refits_folds_and_wild_labels(self):
        for key in CATALOG_MODELS:
            if key in ("kumo_medium", "kumo_large"):
                continue  # Kumo shares the in-memory checkpoint backend with Small.
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmp:
                calls = []
                def record(job, x, y, query, work):
                    self.assertEqual((job["model"], job["task"]), (key, "regression"))
                    self.assertFalse(job["distribution"])
                    self.assertEqual(work.resolve(), Path.cwd().resolve())
                    self.assertEqual(len(y), len(x))
                    self.assertNotIn("response", x)
                    self.assertFalse(set(x.row).intersection(query.row))
                    calls.append(y.copy())
                    (work / "fit.ckpt").touch()
                    return np.full(len(query), y.mean())

                data = pd.DataFrame(dict(row=np.arange(12), color=["a", "b"] * 6))
                y = np.arange(10, dtype=float)
                cfg = dict(model=key, target="response", device="cpu", seed=12, catalog_assets={})
                before = Path.cwd()
                with patch("tabcompass._catalog_estimators.predict", side_effect=record):
                    _estimate(data[:10], y, data[10:], predictor(cfg, tmp), lambda: None,
                              np.random.default_rng(1), np.random.default_rng(2), 3, .95)
                self.assertEqual(before, Path.cwd())
                self.assertEqual(os.listdir(tmp), [])
                self.assertEqual([len(c) for c in calls], [10] + [8] * 5 + [10] * 3)
                self.assertFalse(np.array_equal(calls[-1], calls[-2]))
                np.testing.assert_array_equal(y, np.arange(10))

    def test_tabpfn_returns_native_quantiles_in_row_order(self):
        from tabcompass._catalog_worker import run
        from tabcompass.catalog_adapters import GROUPS
        from tabcompass.distribution import QUANTILE_MODELS
        class Adapter:
            def __init__(self, **kwargs):
                pass
            def fit(self, train, y):
                return self
            def predict(self, test, output_type="mean", quantiles=None):
                mean = test[:, 0]
                if output_type == "mean":
                    return mean
                return {"mean": mean, "quantiles": [mean + q for q in quantiles]}
        api = SimpleNamespace(TabPFNRegressor=Adapter, TabPFNClassifier=Adapter)
        x = np.array([[1], [3], [2]])
        with patch.dict(sys.modules, tabpfn=api):
            for key in GROUPS["tabpfn"]:
                self.assertIn(key, QUANTILE_MODELS)
                job = dict(model=key, task="regression", device="cpu", seed=5,
                           assets={"file": "test"}, levels=[.25, .75])
                result = run(job, x, x[:, 0], x[:2], None)
                np.testing.assert_array_equal(result["predictions"], [1, 3])
                np.testing.assert_allclose(result["quantiles"], [[1.25, 1.75], [3.25, 3.75]])
                job["levels"] = []
                self.assertNotIn("quantiles", run(job, x, x[:, 0], x[:2], None))

    def test_cleanup_after_failed_fit(self):
        before = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp, patch("tabcompass._catalog_worker.run", side_effect=ValueError("bad fit")):
            cfg = dict(model="lightgbm", seed=12, device="cpu", catalog_assets={})
            with self.assertRaisesRegex(ValueError, "bad fit"):
                predictor(cfg, tmp)(np.arange(3), np.arange(3), np.arange(1))
            self.assertEqual(os.listdir(tmp), [])
            self.assertEqual(before, Path.cwd())
