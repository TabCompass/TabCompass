"""Both workbenches share the same upload, sampling and export endpoints."""
import io
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from tabcompass import read_table
from tabcompass._tables import MIB, read_stream
from tabcompass.web import create_app


def upload(raw, name="train.csv"):
    return io.BytesIO(raw), name


class TableLimitsTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.client = create_app(history_dir=self.folder.name).test_client()
        self.headers = {"X-TabCompass": "1", "X-TabCompass-Language": "en"}
        self.frame = pd.DataFrame({"x": range(120), "y": range(1, 121)})
        self.raw = self.frame.to_csv(index=False).encode()

    def post(self, url, **kwargs):
        response = self.client.post(url, headers=self.headers, data=kwargs)
        self.addCleanup(response.request.input_stream.close)
        self.assertEqual(response.status_code, 200, response.get_json(silent=True) if response.status_code != 200 else None)
        return response.get_json()

    def test_over_twenty_mib_per_file_and_bounds(self):
        raw = b"x,y\n" + (b"3," + 512 * b"Z" + b"\n") * 42000
        self.assertGreater(len(raw), 20 * MIB)
        out = self.post("/preview", dataset="upload", file=upload(raw))
        self.assertEqual((out["n"], out["file_limit_mib"]), (42000, 200))
        for limit in ["0", "1", "2049", "nan"]:
            self.headers["X-TabCompass-File-MiB"] = limit
            response = self.client.post("/preview", headers=self.headers, data=dict(dataset="upload", file=upload(raw)))
            self.addCleanup(response.request.input_stream.close)
            self.assertIn(response.status_code, (400, 413))
            self.assertIn("MiB", response.get_json()["error"])
        self.headers["X-TabCompass-File-MiB"] = "1"
        # Each file must fit its own limit even when the whole request is small enough.
        response = self.client.post("/predict/checks", headers=self.headers, data=dict(
            train_file=upload(self.raw), test_file=upload(b"x\n" + b"100000\n" * 160000), target="y"))
        self.addCleanup(response.request.input_stream.close)
        self.assertIn(response.status_code, (400, 413))

    def test_wide_table_and_model_caps(self):
        row = ",".join(str(i) for i in range(102)).encode() + b"\n"
        out = self.post("/preview", dataset="upload", file=upload(row + row * 10001))
        self.assertEqual((len(out["columns"]), out["n"]), (102, 10001))
        self.assertEqual(out["targets"]["0"]["class_counts"], [10001])
        caps = self.client.get("/models?task=classification&device=cpu", headers=self.headers).get_json()["limits"]
        self.assertIn("max_rows", caps["tabpfn_v2"])
        self.assertNotIn("max_rows", caps.get("xgboost", {}))

    def test_all_formats_and_sampling_order(self):
        f = self.frame.assign(note=["苹果"] * 120)
        book = io.BytesIO()
        f.to_excel(book, index=False, engine="openpyxl")
        for ext, raw in ((".csv", f.to_csv(index=False).encode("gb18030")),
                         (".txt", f.to_csv(index=False, sep="|").encode()),
                         (".tsv", f.to_csv(index=False, sep="\t").encode()),
                         (".xlsx", book.getvalue()), (".json", f.to_json(orient="records").encode())):
            with self.subTest(format=ext):
                path = Path(self.folder.name, "training" + ext)
                path.write_bytes(raw)
                data = read_table(path, sample_rows=30, sample_seed=0)
                self.assertEqual(data.attrs["original_n"], len(f))
                self.assertEqual(data.x.tolist(), data.index.tolist())
                self.assertTrue(data.index.is_monotonic_increasing)
                self.assertEqual(data.note.tolist(), ["苹果"] * 30)
                if ext == ".csv":
                    expected = data.x.tolist()
                self.assertEqual(data.x.tolist(), expected)
                self.assertNotEqual(read_table(path, sample_rows=30, sample_seed=1).x.tolist(), expected)

    def test_invalid_samples_and_malformed_non_sampled_records(self):
        for settings in [dict(sample_rows="2"), dict(sample_rows=10, sample_seed=-1), dict(sample_rows="3.5")]:
            with self.assertRaises(ValueError):
                read_stream(io.BytesIO(self.raw), "train.csv", **settings)
        for name, raw in [("a.csv", self.raw + b"oops\n"), ("a.json", b'[{"a":1,"a":2}]'),
                          ("a.json", b'[{"a":[1],"b":0}]'), ("a.json", b'[{"a":1,"b":0},]')]:
            with self.assertRaises(ValueError):
                read_stream(io.BytesIO(raw), name, sample_rows=5)
        raw = json.dumps([dict(a=i, b="x" * 4000) for i in range(55)]).encode()
        self.assertEqual(read_stream(io.BytesIO(raw), "a.json", sample_rows=8)[0].shape, (8, 2))

    def test_history_and_reuse_preserve_sample_and_source_rows(self):
        self.headers["X-TabCompass-File-MiB"] = "256"
        options = dict(dataset="upload", sample_rows="40", sample_seed="0")
        preview = self.post("/preview", file=upload(self.raw), **options)
        run = self.post("/run", file=upload(self.raw), **options, task="regression", model="linear",
                        fraction=".75", seed="7", target="y")
        self.assertEqual(run["source"]["fingerprint"], preview["fingerprint"])
        self.assertEqual((run["n_train"], run["n_test"], run["source"]["refit_rows"]), (30, 10, 40))
        for row in run["predictions"]:
            self.assertEqual(int(row["actual"]), row["row_id"])
        key = run["experiment_id"]
        for lang in ("Python", "R"):
            code = self.post("/experiments/" + key + "/code", language=lang)["code"]
            self.assertIn("file_limit_mib=256, sample_rows=40, sample_seed=0", code)
        recipe = dict(experiment_id=key, recipe_model="linear")
        prediction = self.post("/predict", file=upload(self.raw), **recipe, sample_rows="9",
                               test_file=upload(b"x\n1\n2\n3\n"))
        self.assertEqual((prediction["n_train"], prediction["n_test"]), (40, 3))
        info = self.post("/api/interpret", file=upload(self.raw), **recipe, repeats="1")
        self.assertEqual(sorted(info["sample_rows"]), sorted(r["row_id"] for r in run["predictions"]))
        # A modification outside the sample must not silently pass the reconnect check.
        selected = read_stream(io.BytesIO(self.raw), "train.csv", sample_rows=40, sample_seed=0)[0]
        self.frame.loc[next(i for i in range(120) if i not in selected.index), "y"] = -100
        other = self.frame.to_csv(index=False).encode()
        changed = self.client.post("/api/interpret", headers=self.headers, data=dict(file=upload(other), **recipe))
        self.assertEqual(changed.status_code, 400)
        self.assertIn("exact file", changed.get_json()["error"])

    def test_test_set_never_sampled_and_large_export(self):
        test = ("x,id\n" + "".join(f"{i},A{i:05d}\n" for i in range(1101))).encode()
        preview = self.post("/predict/preview", role="test", file=upload(test), sample_rows="8")
        self.assertEqual(preview["n"], 1101)
        result = self.post("/predict", train_file=upload(self.raw), test_file=upload(test), sample_rows="40",
                           preview_only="1", task="regression", target="y", model="linear")
        self.assertEqual((result["n_train"], result["n_test"], len(result["predictions"])), (40, 1101, 100))
        link = "/predict/export/" + result["download_token"]
        self.assertEqual(self.client.post(link).status_code, 403)
        self.assertEqual(self.client.post(link + "x", headers=self.headers).status_code, 404)
        for _ in range(2):
            response = self.client.post(link, headers=self.headers)
            self.assertEqual(response.status_code, 200)
            rows = pd.read_csv(io.BytesIO(response.data))
            self.assertEqual((len(rows), rows.iloc[-1].id), (1101, "A01100"))
            self.assertIn("prediction_linear", rows.columns)
            response.close()
