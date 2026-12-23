import io
import json
import unittest

import numpy as np
import pandas as pd

from tabcompass import predict_new_data
from tabcompass.web import create_app


class PredictNewDataTest(unittest.TestCase):
    def test_unlabeled_regression_uses_all_observed_train_targets(self):
        train = pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": [3, 5, 7, 9, np.nan]})
        test = pd.DataFrame({"id": ["001", "004"], "x": [8, 1], "prediction_linear": ["keep", "this"]},
                            index=[12, 12])
        result = predict_new_data(train, test, "y", "regression", "linear")
        self.assertEqual(result["n_train"], 4)
        self.assertEqual(result["omitted"], 1)
        self.assertEqual(result["models"][0]["status"], "ok", result["models"])
        output = result["predictions"]
        pd.testing.assert_frame_equal(output[list(test)], test)
        np.testing.assert_allclose(output["prediction_linear_2"], [17, 3])
        with_target = predict_new_data(train, test.assign(y=-100000), "y", "regression", "linear")
        np.testing.assert_allclose(output.prediction_linear_2, with_target["predictions"].prediction_linear_2)

    def test_single_unlabeled_test_row_and_fit_statuses_over_http(self):
        client = create_app().test_client()
        headers = {"X-TabCompass": "1", "X-TabCompass-Language": "en"}
        def upload(text, name):
            return io.BytesIO(text.encode()), name
        preview = client.post("/predict/preview", headers=headers, data={
            "role": "test", "file": upload("x\n7\n", "single.txt")})
        self.assertEqual(preview.status_code, 200, preview.data)
        self.assertEqual(preview.json["n"], 1)
        data = {"train_file": upload("x,y\n0,a\n1,a\n2,b\n3,b\n", "train.csv"),
                "test_file": upload("id\tx\n0007\t2\n", "test.tsv"),
                "target": "y", "task": "classification", "model": ["linear", "lasso"]}
        response = client.post("/predict/stream", headers=headers, data=data)
        events = [json.loads(line) for line in response.data.splitlines()]
        self.assertEqual([e["type"] for e in events],
                         ["preparing", "running", "finished", "running", "finished", "result"])
        payload = events[-1]["result"]
        self.assertEqual([m["status"] for m in payload["models"]], ["ok", "unsupported"])
        self.assertEqual(payload["n_test"], 1)
        row, = payload["predictions"]
        self.assertEqual(row["id"], "0007")
        self.assertIn(row["prediction_linear"], ["a", "b"])
        self.assertAlmostEqual(row["probability_linear_a"] + row["probability_linear_b"], 1)

    def test_missing_feature_schema_reports_error(self):
        client = create_app().test_client()
        headers = {"X-TabCompass": "1", "X-TabCompass-Language": "en"}
        response = client.post("/predict", headers=headers, data={
            "train_file": (io.BytesIO(b"x,y\n2,4\n3,6\n"), "train.csv"),
            "test_file": (io.BytesIO(b'id\n1\n'), "test.csv"),
            "target": "y", "task": "regression", "model": "linear"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("missing training features: x", response.json["error"])

    def test_training_schema_and_column_order_are_independent_of_test_rows(self):
        train = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6], "section": ["a", "b"] * 3, "y": [4, 5, 6, 7, 8, 9]})
        test = pd.DataFrame({"section": ["unseen", "a"], "x": ["8", "10000"], "id": [9, 4]})
        a = predict_new_data(train, test, "y", "regression")
        b = predict_new_data(train, test.loc[[0], ["id", "x", "section"]], "y", "regression")
        self.assertEqual(a["models"][0]["status"], "ok", a["models"])
        self.assertAlmostEqual(a["predictions"].prediction_linear[0], b["predictions"].prediction_linear[0])


if __name__ == "__main__":
    unittest.main()
