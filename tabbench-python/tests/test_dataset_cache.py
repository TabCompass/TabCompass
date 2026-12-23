"""Run offline. The only fixtures are synthetic tables in a private temporary cache."""
from hashlib import sha256
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from tabcompass import download_dataset, remove_dataset, tab_dataset, tab_datasets
from tabcompass import _dataset_cache as cache
from tabcompass import model_access
from tabcompass.web import create_app


class Response(io.BytesIO):
    status = 200

    def __init__(self, raw, url):
        super().__init__(raw)
        self.geturl = lambda: url


class LocalData(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, TABBENCHR_CACHE_DIR=str(self.root), TABBENCH_HOME="")
        env.start()
        self.addCleanup(env.stop)
        self.key = "uci_1"
        record = cache.RELEASES[self.key]
        self.payload = b"x,Rings\n" + b"1,2\n2,3\n3,4\n" * 1392 + b"4,5\n"
        self.record = (*record[:2],len(self.payload),sha256(self.payload).hexdigest(),record[4])
        releases = patch.dict(cache.RELEASES, {self.key:self.record})
        releases.start()
        self.addCleanup(releases.stop)
        opener = patch.object(cache, "build_opener")
        self.open = opener.start().return_value.open
        self.addCleanup(opener.stop)
        self.open.return_value = Response(self.payload, record[1])

    def test_transport_retry_discards_partial_bytes_and_verifies_release(self):
        broken = Response(self.payload, self.record[1])
        broken.read = unittest.mock.Mock(side_effect=[b"wrong prefix", ConnectionResetError()])
        self.open.side_effect = [broken, Response(self.payload, self.record[1])]
        with patch.object(cache, "sleep"):
            self.assertTrue(download_dataset(self.key))
        self.assertEqual(self.open.call_count, 2)
        self.assertEqual(cache._path(self.key, self.record).read_bytes(), self.payload)

    def test_certificate_errors_are_not_retried(self):
        self.open.side_effect = cache.URLError(cache.SSLCertVerificationError())
        with self.assertRaises(ValueError):
            download_dataset(self.key)
        self.open.assert_called_once()

    def test_only_approved_ids_and_sources(self):
        self.assertEqual(tab_datasets(True).can_download.sum(),63)
        for key in ("iris","../uci_1","https://example.org/data.csv","uci_0"):
            with self.assertRaises(ValueError):
                download_dataset(key)
        row = next(d for d in tab_datasets(True).itertuples() if d.id == self.key)
        for fields in (dict(license="unknown"),dict(license_url=""),dict(download="https://example.org/"),
                       dict(source="https://example.org/"),dict(access="bundled")):
            self.assertIsNone(cache.approved(row._replace(**fields)))
        with patch.dict(cache.RELEASES, {}, clear=True):
            with self.assertRaises(ValueError):
                download_dataset(self.key)
        self.open.assert_not_called()

    def test_fetch_once_reproducible_sample_delete_only_own_copy(self):
        original = self.root/"my-data.csv"
        original.write_bytes(self.payload)
        with self.assertRaises(ValueError):
            tab_dataset(self.key)
        self.open.assert_not_called()
        self.assertTrue(download_dataset(self.key))
        self.assertTrue(download_dataset(self.key))
        self.open.assert_called_once()
        self.assertIn(self.key,tab_datasets().id.values)
        a = tab_dataset(self.key,sample_rows=40,sample_seed=321)
        b = tab_dataset(self.key,sample_rows=40,sample_seed=321)
        self.assertTrue(a.equals(b))
        self.assertEqual((len(a),a.attrs["original_n"]),(40,4177))
        remove_dataset(self.key)
        remove_dataset(self.key)
        self.assertNotIn(self.key,tab_datasets().id.values)
        self.assertEqual(original.read_bytes(),self.payload)
        self.open.assert_called_once()

    def test_reject_short_corrupt_oversize_redirected_and_interrupted_files(self):
        for raw in (self.payload[:-1],self.payload+b"x",b"X"+self.payload[1:]):
            self.open.return_value=Response(raw,self.record[1])
            with self.assertRaises(ValueError):
                download_dataset(self.key)
        self.open.return_value=Response(self.payload,"https://example.org/other.csv")
        with self.assertRaises(ValueError):
            download_dataset(self.key)
        self.open.side_effect=TimeoutError()
        with self.assertRaises(ValueError):
            download_dataset(self.key)
        self.assertFalse(cache.cached(self.key,self.record))
        self.assertFalse(list(self.root.rglob(".uci-*")))

    def test_modified_cache_never_overwritten_or_removed(self):
        download_dataset(self.key)
        path=cache._path(self.key,self.record)
        changed=b"Z"+self.payload[1:]
        path.write_bytes(changed)
        for operation in (tab_dataset,download_dataset,remove_dataset):
            with self.assertRaises(ValueError):
                operation(self.key)
            self.assertEqual(path.read_bytes(),changed)
        self.open.assert_called_once()

    def test_explicit_web_action_and_confirmation(self):
        client=create_app(history_dir=self.root/"history").test_client()
        headers={"X-TabCompass":"1"}
        path="/datasets/uci_1/"
        self.assertEqual(client.post(path+"download").status_code,403)
        self.assertEqual(client.post(path+"download",headers={**headers,"Origin":"https://example.org"}).status_code,403)
        self.assertEqual(client.get(path+"download").status_code,405)
        self.open.assert_not_called()
        self.assertEqual(client.post(path+"download",headers=headers).get_json()["cached"],[self.key])
        preview=client.post("/preview",headers=headers,data=dict(dataset=self.key,sample_rows=30,sample_seed=42))
        self.assertEqual(preview.get_json()["n"],30)
        self.assertEqual(client.post(path+"remove",headers=headers).status_code,400)
        self.assertEqual(client.get("/datasets/status").get_json()["cached"],[self.key])
        self.assertEqual(client.post(path+"remove",headers=headers,data=dict(confirm=self.key)).get_json()["cached"],[])

    def test_only_expected_archive_members_are_read(self):
        data=io.BytesIO()
        with zipfile.ZipFile(data,"w") as z:
            z.writestr("../../unsafe",b"not a table")
            z.writestr("train.csv",b"x,y\n1,2\n")
        target=io.BytesIO()
        with zipfile.ZipFile(data) as archive:
            cache._convert(archive,"uci_464",target)
        self.assertEqual(target.getvalue(),b"x,y\n1,2\n")

    def test_weight_permissions_pin_revision_and_publisher(self):
        for name in model_access.OPEN:
            for repo,rev in model_access._APPROVED[name]:
                self.assertTrue(model_access.approved_checkpoint(name,repo,rev))
                self.assertFalse(model_access.approved_checkpoint(name,repo,"main"))
                self.assertFalse(model_access.approved_checkpoint(name,"different/release",rev))
                self.assertFalse(model_access.approved_checkpoint("tabpfn_v2",repo,rev))
        self.assertFalse(model_access.approved_checkpoint("future_release","new/publisher","new"))
