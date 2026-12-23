import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from importlib.util import find_spec

from tabcompass import run_benchmark, tab_dataset
from tabcompass.custom_fm import label_onnx
from tabcompass.web import create_app


class ComparisonTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("xgboost") and find_spec("catboost"), "Optional XGBoost and CatBoost")
    def test_stream_tuning_and_ensemble(self):
        client = create_app().test_client()
        response = client.post("/run/stream", headers={"X-TabCompass": "1"}, data={
            "model": ["xgboost", "catboost"], "dataset": "iris", "target": "Species",
            "task": "classification", "fraction": ".75", "seed": "42", "tune": "on", "ensemble": "on"})
        events = [json.loads(line) for line in response.data.splitlines()]
        self.assertEqual([e["completed"] for e in events if e["type"] == "finished"], [1, 2, 3])
        self.assertEqual([e["model"] for e in events if e["type"] == "running"], ["xgboost", "catboost", "ensemble"])
        payload = events[-1]["result"]
        scores = payload["scores"]
        self.assertEqual([s["status"] for s in scores], ["ok"] * 3, scores)
        self.assertIn(scores[0]["tuned_depth"], [2, 4, 6])
        self.assertEqual(scores[1]["validation_metric"], "log_loss")
        self.assertEqual(scores[2]["members"], "xgboost, catboost")

    @unittest.skipUnless(find_spec("xgboost") and find_spec("catboost"), "Optional XGBoost and CatBoost")
    def test_extrapolation_tuning_never_uses_test_targets(self):
        data = tab_dataset("uci_291").iloc[:90].copy()
        args = dict(target="scaled-sound-pressure", task="regression", models=["xgboost", "catboost"], tune=True,
                    ensemble=True, split_mode="extrapolation", split_column="frequency")
        initial = run_benchmark(data, **args)
        self.assertTrue(initial["scores"].status.eq("ok").all(), initial["scores"].message)
        output = initial["predictions"].pivot(index="row_id", columns="model", values="predicted")
        np.testing.assert_allclose(output.ensemble, (output.xgboost + output.catboost) / 2)
        data.loc[np.asarray(initial["test_rows"]) - 1, "scaled-sound-pressure"] += 10000
        changed = run_benchmark(data, **args)
        np.testing.assert_allclose(initial["predictions"].predicted, changed["predictions"].predicted)
        np.testing.assert_allclose(initial["scores"].validation_score.iloc[:2], changed["scores"].validation_score.iloc[:2])

    @unittest.skipUnless(find_spec("onnx") and find_spec("onnxruntime"), "Optional ONNX tools")
    def test_context_onnx_upload_and_inference(self):
        import onnx
        from onnx import TensorProto, helper
        # The graph predicts the mean context target. This makes any held-out label leakage observable.
        def matrix(name):
            return helper.make_tensor_value_info(name, TensorProto.FLOAT, [None, "features"])
        features = list(reversed(tab_dataset("uci_291").drop(columns="scaled-sound-pressure").columns))
        vector = lambda name: helper.make_tensor_value_info(name, TensorProto.FLOAT, [None])
        nodes = [helper.make_node("ReduceMean", ["y_train"], ["mean"], keepdims=0),
                 helper.make_node("Shape", ["x"], ["shape"]),
                 helper.make_node("Gather", ["shape", "first"], ["rows"], axis=0),
                 helper.make_node("Expand", ["mean", "rows"], ["predictions"])]
        graph = helper.make_graph(nodes, "context-example", [matrix("x"), matrix("x_train"), vector("y_train")],
                                  [vector("predictions")], [helper.make_tensor("first", TensorProto.INT64, [1], [0])])
        model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)])
        with tempfile.TemporaryDirectory() as folder, patch.dict("os.environ", TABBENCHR_CACHE_DIR=folder):
            src, dest = Path(folder) / "original.onnx", Path(folder) / "trained.onnx"
            onnx.save(model, src)
            label_onnx(src, dest, task="regression", features=features)
            client, headers = create_app().test_client(), {"X-TabCompass": "1"}
            upload = client.post("/weights?model=custom_fm", headers=headers,
                                 data={"weights": (io.BytesIO(dest.read_bytes()), "mine.onnx")})
            self.assertEqual(upload.status_code, 200, upload.data)
            data = tab_dataset("uci_291")
            args = dict(dataset="uci_291", task="regression", model="custom_fm", target="scaled-sound-pressure", fraction=".75",
                        seed="42", weight_custom_fm=upload.json["token"])
            response = client.post("/run", headers=headers, data=args).json
            self.assertEqual(response["scores"][0]["status"], "ok", response)
            held = [row["row_id"] - 1 for row in response["predictions"]]
            expected = data.drop(data.index[held])["scaled-sound-pressure"].mean()
            np.testing.assert_allclose([row["predicted"] for row in response["predictions"]], expected, rtol=1e-5)
            bad = client.post("/weights?model=custom_fm", headers=headers,
                              data={"weights": (io.BytesIO(src.read_bytes()), "unlabeled.onnx")})
            self.assertEqual(bad.status_code, 400)
            label_onnx(src, dest, task="regression")
            dynamic = run_benchmark(tab_dataset("uci_9"), "mpg", "regression", "custom_fm",
                                    model_options={"custom_fm": {"weights_path": dest}})
            self.assertEqual(dynamic["scores"].iloc[0].status, "ok", dynamic["scores"].iloc[0].message)
            train = tab_dataset("uci_9").iloc[np.asarray(dynamic["train_rows"]) - 1]
            np.testing.assert_allclose(dynamic["predictions"].predicted, train.mpg.mean(), rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
