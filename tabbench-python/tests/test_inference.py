import unittest

import numpy as np

from tabcompass import run_tabcuq
from tabcompass._inference_worker import interval, mean_curve, predictor, simulate


class TabCUQTest(unittest.TestCase):
    def test_paper_settings_and_confidence(self):
        cfg = dict(model="kernel", context_size=24, bootstrap=5, repetitions=2, seed=117)
        for i in range(1, 9):
            cfg["scenario"] = f"U{i}"
            out = simulate(cfg, predictor(cfg), lambda: None)
            x = np.linspace(-3, 3, 20)
            truth = [x, x*x, x, x, abs(x), np.sin(np.pi*x), np.sign(x), x*x][i-1]
            np.testing.assert_allclose([r["truth"] for r in out["curve"]], truth)
            rng = np.random.default_rng(np.random.SeedSequence(117).spawn(2)[0].spawn(3)[0])
            x = rng.normal(size=24)
            noise = rng.normal(size=24)
            if i == 3:
                noise += 1.5 * rng.choice([-1, 1], size=24)
            elif i in (4, 8):
                noise *= 1 + abs(x)
            np.testing.assert_allclose([r["y"] for r in out["first_context"]], mean_curve(x, cfg["scenario"]) + noise)
        self.assertEqual(mean_curve(np.array([0.]), "U7")[0], 1.)
        wider = simulate(dict(cfg, confidence=.99), predictor(cfg), lambda: None)
        self.assertEqual(wider["nominal"], .99)
        self.assertGreater(wider["mean_width"], out["mean_width"])
        for bad in [dict(confidence=1), dict(scenario="unknown")]:
            with self.assertRaises(ValueError):
                run_tabcuq(**bad)

    def test_interval_uses_sample_sd_and_deviation_from_original(self):
        lower, upper, se, cushion = interval(np.array([10.]), np.array([[8.], [12.], [14.]]))
        self.assertAlmostEqual(se[0], np.sqrt(28 / 3))
        self.assertEqual(cushion[0], 4.)
        self.assertAlmostEqual(upper[0], 10 + 1.959963984540054 * se[0] + 4)
        self.assertAlmostEqual(lower[0], 20 - upper[0])

    def test_oof_contexts_and_perturbations(self):
        calls = []
        def predict(x, y, query):
            calls.append((x.copy(), y.copy(), query.copy()))
            return np.full(len(query), y.mean())
        cfg = dict(context_size=13, bootstrap=3, repetitions=1, seed=19)
        result = simulate(cfg, predict, lambda: None)
        original, y, _ = calls[0]
        oof = np.zeros(len(y))
        held = []
        for x, train_y, q in calls[1:6]:
            self.assertFalse(np.isin(x, q).any())
            held.extend(q)
            oof[np.isin(original, q)] = train_y.mean()
        np.testing.assert_array_equal(np.sort(held), np.sort(original))
        residual = y - oof
        for x, perturbed, _ in calls[6:]:
            np.testing.assert_array_equal(x, original)
            np.testing.assert_allclose(np.abs(perturbed - oof), np.abs(residual - residual.mean()))
        self.assertEqual(len(calls), 9)
        for row in result["curve"]:
            self.assertEqual(row["coverage"], int(row["lower"] <= row["truth"] <= row["upper"]))

    def test_repeated_coverage_and_reproducibility(self):
        demo = run_tabcuq(context_size=30, bootstrap=7, repetitions=1)
        self.assertEqual(demo["scenario"], "U1")
        self.assertTrue(all(row["truth"] == row["x"] for row in demo["curve"]))
        args = dict(context_size=30, bootstrap=7, seed=123, scenario="sine_mean")
        first = run_tabcuq(repetitions=1, **args)
        events = []
        repeated = run_tabcuq(repetitions=4, progress_callback=events.append, **args)
        self.assertEqual(first["first_context"], repeated["first_context"])
        self.assertEqual(events[-1]["completed"], 4 * 13)
        for initial, row in zip(first["curve"], repeated["curve"]):
            self.assertEqual(initial["lower"], row["lower"])
            self.assertEqual(row["coverage"], row["covered_contexts"] / 4)
            self.assertAlmostEqual(row["truth"], np.sin(np.pi * row["x"]) + .5 * row["x"])
        self.assertAlmostEqual(repeated["mean_pointwise_coverage"], np.mean([r["coverage"] for r in repeated["curve"]]))
        with self.assertRaises(ValueError):
            run_tabcuq(bootstrap=1)
        with self.assertRaises(TimeoutError):
            run_tabcuq(timeout_seconds=.001)
