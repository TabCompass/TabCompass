import io
from pathlib import Path
import tempfile
import unittest
import warnings
from zipfile import ZipFile

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from tabcompass import run_benchmark, tab_dataset
from tabcompass.custom_mlp import export_custom_mlp, import_custom_mlp, predict_custom_mlp


class PortableModelTest(unittest.TestCase):
    def test_named_raw_pipeline_predictions_match_sklearn(self):
        data = tab_dataset("iris")
        reference = run_benchmark(data, "Species", "classification", "tree")
        train, test = np.array(reference["train_rows"]) - 1, np.array(reference["test_rows"]) - 1
        x, y = data.drop(columns="Species"), data.Species
        data.loc[::7, x.columns[0]] = np.nan
        x = data[x.columns]
        fitted = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               MLPClassifier(hidden_layer_sizes=(9, 4), solver="lbfgs", random_state=11))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted.fit(x.iloc[train], y.iloc[train])
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "network.npz"
            export_custom_mlp(fitted, file)
            stored = import_custom_mlp(file, cache_dir=folder)
            options = {"custom_mlp": {"weights_path": stored["path"]}}
            result = run_benchmark(data[data.columns[::-1]], "Species", "classification", "custom_mlp", model_options=options)
            self.assertEqual(result["scores"].iloc[0].status, "ok", result["scores"].iloc[0].message)
            self.assertEqual(result["scores"].iloc[0].fit_mode, "pretrained")
            np.testing.assert_allclose(result["probabilities"]["custom_mlp"]["values"], fitted.predict_proba(x.iloc[test]),
                                       rtol=1e-9, atol=1e-12)
            np.testing.assert_array_equal(result["predictions"].predicted, fitted.predict(x.iloc[test]))
            with self.assertRaisesRegex(ValueError, "names"):
                predict_custom_mlp(file, ["wrong"] + list(x.columns[1:]), x.iloc[test].to_numpy(), "classification")
            with self.assertRaisesRegex(ValueError, "task"):
                predict_custom_mlp(file, list(x.columns), x.iloc[test].to_numpy(), "regression")

    def test_linear_export_and_unsupported_transform(self):
        x = tab_dataset("iris").iloc[:, :4]
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "model.npz"
            est = LinearRegression(fit_intercept=False).fit(x, np.arange(len(x)))
            export_custom_mlp(est, file)
            result = predict_custom_mlp(file, list(x.columns), x.to_numpy(), "regression")
            np.testing.assert_allclose(result["predictions"], est.predict(x))
            est = LogisticRegression(fit_intercept=False).fit(x, np.arange(len(x)) % 2)
            export_custom_mlp(est, file)
            result = predict_custom_mlp(file, list(x.columns), x.to_numpy(), "classification")
            np.testing.assert_allclose(result["probabilities"], est.predict_proba(x))
            unsupported = make_pipeline(PolynomialFeatures(), LinearRegression()).fit(x, np.arange(len(x)))
            with self.assertRaisesRegex(ValueError, "preprocessing"):
                export_custom_mlp(unsupported, file)

    def test_rejects_executable_arrays_and_impossible_headers(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "unsafe.npz"
            np.savez(path, metadata=np.asarray([{}], dtype=object))
            with self.assertRaises(ValueError):
                import_custom_mlp(path, cache_dir=folder)
            header = io.BytesIO()
            np.lib.format.write_array_header_1_0(header, {
                "shape": (10**12,), "descr": "<f8", "fortran_order": False,
            })
            with ZipFile(path, "w") as zip_file:
                zip_file.writestr("W0.npy", header.getvalue())
            with self.assertRaisesRegex(ValueError, "dimensions"):
                import_custom_mlp(path, cache_dir=folder)


if __name__ == "__main__":
    unittest.main()
