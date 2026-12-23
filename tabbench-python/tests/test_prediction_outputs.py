"""Prediction outputs must use training labels only and keep original test positions."""
import io
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from tabcompass import predict_new_data
from tabcompass.web import create_app


class PredictionOutputsTest(unittest.TestCase):
    def setUp(self):
        x = np.arange(90)
        self.train = pd.DataFrame(dict(x=x, y=2*x+np.sin(x)))
        self.test = pd.DataFrame(dict(x=[5,1,10], y=[np.nan,0,200]), index=[55,43,81])

    def test_regression_is_invariant_to_test_targets(self):
        kwargs = dict(outputs=["interval","mean_ci","quantiles"], context_size=35, bootstrap=4,
                      query_rows="3,1", calibration_size=24, models="knn")
        a = predict_new_data(self.train,self.test,"y","regression",**kwargs)
        b = predict_new_data(self.train,self.test[["x"]],"y","regression",**kwargs)
        self.assertEqual((a["n_train"],a["calibration_size"],a["omitted"]),(66,24,0))
        self.assertEqual(a["models"][0]["known_count"],2)
        self.assertEqual(a["models"][0]["status"],"ok")
        d = a["predictions"]
        self.assertEqual(list(d.index),[55,43,81])
        for col in ["prediction_knn","pi_lower_knn_95pct","pi_upper_knn_95pct","p10_knn","p50_knn","p90_knn",
                    "p2.5_knn_95pct","p97.5_knn_95pct","mean_lower_knn_95pct","mean_upper_knn_95pct"]:
            np.testing.assert_allclose(d[col],b["predictions"][col],equal_nan=True)
        self.assertEqual(d.mean_lower_knn_95pct.isna().tolist(), [False,True,False])
        self.assertTrue(pd.isna(d.covered_knn_95pct.iloc[0]))
        self.assertFalse(d.covered_knn_95pct.iloc[2])
        self.assertNotIn("coverage",b["models"][0])
        self.assertTrue(((d.p10_knn<=d.p50_knn)&(d.p50_knn<=d.p90_knn)).all())

    def test_quantile_interval_tracks_level_without_calibration(self):
        grid = np.tile(np.arange(1,200)/200, (3,1))
        for level,lo,hi in [(90,"5","95"),(95,"2.5","97.5"),(99,"0.5","99.5")]:
            with self.subTest(level=level), patch("tabcompass.prediction._run_model", return_value=dict(
                    predictions=np.zeros(3), quantiles=grid, device="cpu")):
                res = predict_new_data(self.train,self.test,"y","regression",models="knn",
                                       outputs="quantiles",confidence=level/100)
                self.assertEqual(res["calibration_size"],0)
                model = res["models"][0]
                self.assertEqual(model["quantile_interval"], [lo,hi])
                self.assertEqual(set(model["quantile_columns"]), {lo,"10","50","90",hi})
                for q in (lo,hi):
                    name = model["quantile_columns"][q]
                    self.assertEqual(name,f"p{q}_knn_{level}pct")
                    np.testing.assert_allclose(res["predictions"][name],float(q)/100)

    def test_calibration_rank_and_row_order(self):
        def mock_fit(work,job,timeout):
            # Permuted query rows simulate a predictor that always returns zero.
            return dict(predictions=np.zeros(22),device="cpu")
        with patch("tabcompass.prediction._run_model", side_effect=mock_fit):
            result = predict_new_data(self.train,self.test,"y","regression",seed=24,
                                      outputs="interval",calibration_size=19)
        cal = np.random.default_rng(24).permutation(90)[:19]
        radius = self.train.y.iloc[cal].abs().max()
        self.assertEqual(result["models"][0]["radius"],radius)
        np.testing.assert_allclose(result["predictions"].pi_lower_linear_95pct,-radius)

    def test_binary_threshold_and_prediction_set_have_separate_meanings(self):
        train = self.train.assign(y=np.where(self.train.x%2, "A", "B"))
        test = self.test.assign(y=["A","B",None])
        def fit(work,job,timeout):
            return dict(predictions=["A"]*22, probabilities=[[.4,.6]]*22,classes=["B","A"],device="cpu")
        with patch("tabcompass.prediction._run_model", side_effect=fit):
            res = predict_new_data(train,test,"y","classification",threshold=.7,positive_class="A",
                                   outputs="prediction_set",calibration_size=19)
        d = res["predictions"]
        self.assertEqual(d.prediction_linear.tolist(), ["B"]*3)
        self.assertEqual(json.loads(d.prediction_set_linear_95pct.iloc[0]), ["A","B"])
        self.assertEqual(res["models"][0]["accuracy"],.5)
        self.assertEqual(res["models"][0]["coverage"],1)
        self.assertTrue(pd.isna(d.covered_linear_95pct.iloc[2]))

    def test_validation(self):
        for options in (dict(outputs="interval", calibration_size=18),
                        dict(outputs="mean_ci",query_rows="0"),
                        dict(outputs="mean_ci",query_rows="4"),
                        dict(outputs="mean_ci",context_size=91),
                        dict(outputs="mean_ci",bootstrap=0),
                        dict(outputs="prediction_set"), dict(threshold=.4)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                predict_new_data(self.train,self.test,"y","regression",**options)

    def test_numeric_class_labels_in_string_test_file(self):
        train = self.train.assign(y=np.where(self.train.x%2,1.,0.))
        test = self.test.assign(y=["1","0",None])
        with patch("tabcompass.prediction._run_model", return_value=dict(
                predictions=["1.0","0.0","1.0"],device="cpu")):
            output = predict_new_data(train,test,"y","classification",outputs="probabilities")
        self.assertEqual(output["models"][0]["accuracy"],1.)
        self.assertEqual(output["models"][0]["known_count"],2)
        self.assertIn("no_probabilities",output["models"][0]["output_notes"])

    def test_optional_failure_keeps_points_and_output_names(self):
        with patch("tabcompass._prediction_outputs._run_one",side_effect=TimeoutError("CI timeout")):
            out = predict_new_data(self.train,self.test.assign(prediction_linear="kept"),"y","regression",
                                   outputs=["mean_ci","quantiles"],query_rows=2)
        self.assertEqual(out["models"][0]["status"],"ok")
        self.assertEqual(out["models"][0]["ci_error"],"CI timeout")
        self.assertIn("no_quantiles",out["models"][0]["output_notes"])
        self.assertIn("prediction_linear_2",out["columns"])
        self.assertNotIn("coverage",out["models"][0])

    def test_excel_full_rows_and_no_formula_execution(self):
        with tempfile.TemporaryDirectory() as home:
            client=create_app(history_dir=home).test_client()
            headers={"X-TabCompass":"1"}
            test=pd.DataFrame(dict(x=[f"{i:04d}" for i in range(112)],note=["=1+1"]*112))
            def csv_file(frame):
                return io.BytesIO(frame.to_csv(index=False).encode()),"file.csv"
            response=client.post("/predict",headers=headers,data=dict(
                train_file=csv_file(self.train),test_file=csv_file(test),target="y",task="regression",
                model="linear",output="mean_ci",query_rows="111-112",context_size="30",
                bootstrap="3",preview_only="1",excel_export="1"))
            self.assertEqual(response.status_code,200,response.data[:250])
            data=response.get_json()
            self.assertEqual(len(data["preview_rows"]),100)
            self.assertEqual(data["preview_rows"][-2:],[111,112])
            route="/predict/export/"+data["download_token"]
            book=load_workbook(io.BytesIO(client.post(route+"?format=xlsx",headers=headers).data),read_only=True)
            rows=list(book.active.rows)
            book.close()
            self.assertEqual(len(rows),113)
            self.assertEqual(rows[1][1].value,"=1+1")
            self.assertEqual(rows[1][1].data_type,"s")
            self.assertEqual(rows[-1][0].value,"0111")  # Original test columns retain leading zeroes.
            self.assertTrue(all(len(r) <= 4 or r[4].value is None for r in rows[1:-2]))
            self.assertIsInstance(rows[-1][-1].value,float)
            frame=pd.read_csv(io.BytesIO(client.post(route,headers=headers).data))
            self.assertEqual(len(frame),112)
            np.testing.assert_allclose(frame.prediction_linear,[row[2].value for row in rows[1:]])


if __name__=="__main__":
    unittest.main()
