"""Exercise the isolated estimator protocol without fetching optional packages or checkpoints."""
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tabcompass import _catalog_estimators as estimators


class NewEstimatorTest(unittest.TestCase):
    root = Path("local checkpoint")
    x = np.arange(16, dtype=np.float32).reshape(8, 2)
    y = np.arange(8) % 2
    q = x[:2]
    proba = np.array([[0.2, 0.8], [0.9, 0.1]])
    prediction = np.array([2.5, 7.0])

    def run_model(self, model, task, filename="model.safetensors", device="cpu", levels=None):
        assets = dict(root=str(self.root), file=str(self.root / filename))
        job = dict(model=model, task=task, seed=24, device=device, assets=assets, levels=levels)
        return estimators.predict(job, self.x, self.y, self.q, Path("."))

    def test_local_estimators_route_task_checkpoints_and_preserve_class_order(self):
        for task, subdir in (("classification", "classifier"), ("regression", "regressor")):
            checkpoint = str(self.root / subdir)
            fast = "tabpfn-v3.5-fast-20260909.safetensors"
            cases = [
                ("lightpfn_2", "lightpfn", "LightPFN", subdir + "/config.json",
                 dict(checkpoint=checkpoint, local_files_only=True)),
                ("causilo_1_5", "causilo", "Causilo", subdir + "/config.json",
                 dict(checkpoint_path=checkpoint, model_version="1.5", mode="default")),
                ("tabsil_1_5", "tabsil", "TabSil", "config.json", dict(model=self.root)),
                ("tabpfn_3_5_fast", "tabpfn", "TabPFN", fast,
                 dict(model_path=str(self.root / fast), n_estimators=1)),
            ]
            for model, module, prefix, name, expected in cases:
                with self.subTest(model=model, task=task):
                    classifier, regressor = Mock(), Mock()
                    classifier.return_value.classes_ = np.array([1, 0])
                    classifier.return_value.predict_proba.return_value = self.proba[:, ::-1]
                    regressor.return_value.predict.return_value = self.prediction
                    library = SimpleNamespace(**{prefix + "Classifier": classifier, prefix + "Regressor": regressor})
                    with patch.dict(sys.modules, {module: library}):
                        result = self.run_model(model, task, name)
                    cls = task == "classification"
                    (classifier if cls else regressor).assert_called_once_with(
                        device="cpu", random_state=24, **expected)
                    (regressor if cls else classifier).assert_not_called()
                    np.testing.assert_array_equal(result, self.proba if cls else self.prediction)

    def test_firepfn_requires_supported_task_and_device(self):
        with self.assertRaisesRegex(ValueError, "classification only"):
            self.run_model("firepfn", "regression")
        with self.assertRaisesRegex(ValueError, "CUDA"):
            self.run_model("firepfn", "classification")
        classifier = Mock()
        classifier.return_value.classes_ = np.array([0, 1])
        classifier.return_value.predict_proba.return_value = self.proba
        with patch.object(sys, "platform", "linux"), patch.dict(
            sys.modules, firepfn=SimpleNamespace(FirePFNClassifier=classifier)
        ):
            result = self.run_model("firepfn", "classification", "fire-pfn.ckpt", "cuda")
        classifier.assert_called_once_with(model_path=str(self.root / "fire-pfn.ckpt"), device="cuda", random_state=24)
        np.testing.assert_array_equal(result, self.proba)

    def test_kumo_sizes_load_local_weights_and_reorder_probabilities_and_quantiles(self):
        class Tensor(np.ndarray):
            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return np.asarray(self)

        for size in ("medium", "large"):
            for task in ("classification", "regression"):
                with self.subTest(size=size, task=task):
                    cls = task == "classification"
                    filename = size + ("/classifier.pt" if cls else "/regressor.pt")
                    grid = np.column_stack((self.prediction - 1, self.prediction, self.prediction + 1))
                    names = ["1", "0"] if cls else ["q975", "q500", "q025"]
                    values = (self.proba if cls else grid)[:, ::-1].view(Tensor)
                    network, state = Mock(), Mock()
                    network.models = {task: state}
                    network.return_value = SimpleNamespace(columns={"numeric": names}, numerical=values)
                    constructor = Mock(return_value=network)
                    sdm = SimpleNamespace(TableTensor=Mock(), Stype=SimpleNamespace(numerical="numeric"),
                                          models=SimpleNamespace(KumoTabular=constructor))
                    torch = Mock(inference_mode=nullcontext, get_num_threads=Mock(return_value=1))
                    levels = [] if cls else [0.025, 0.5, 0.975]
                    with patch.dict(sys.modules, sdm=sdm, torch=torch):
                        result = self.run_model("kumo_" + size, task, filename, levels=levels)
                    constructor.assert_called_once_with(task=task, size=size, pretrained=False, device="meta")
                    torch.load.assert_called_once_with(str(self.root / filename), weights_only=True, map_location="cpu")
                    state.load_state_dict.assert_called_once_with(torch.load.return_value, assign=True)
                    if cls:
                        np.testing.assert_array_equal(result, self.proba)
                    else:
                        np.testing.assert_array_equal(result[0], self.prediction)
                        np.testing.assert_array_equal(result[1], grid)
