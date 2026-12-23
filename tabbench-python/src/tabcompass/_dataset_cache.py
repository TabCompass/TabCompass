"""One private, immutable copy of each approved UCI release. No arbitrary URLs or paths."""
from contextlib import contextmanager
import csv
import hashlib
from http.client import HTTPException
import io
from pathlib import Path
import shutil
import stat
import tempfile
from ssl import SSLError, SSLCertVerificationError
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zipfile import ZipFile

from ._model_lock import model_access, ModelBusy
from ._storage_home import storage_home, model_cache
from ._tables import _text, read_stream
from ._uci_releases import RELEASES


def approved(row):
    record = RELEASES.get(row.id)
    if (not record or row.access != "external" or row.license != "CC-BY-4.0"
            or row.license_url != "https://creativecommons.org/licenses/by/4.0/"):
        return None
    source, url, size, digest, doi = record
    number = row.id.removeprefix("uci_")
    if (source != row.source or not number.isdecimal() or not source.startswith(
            f"https://archive.ics.uci.edu/dataset/{number}/") or not url.startswith(
            f"https://archive.ics.uci.edu/static/public/{number}/")
            or not url.endswith((".csv", ".zip"))
            or (isinstance(row.download, str) and row.download and row.download != url)):
        return None
    return record


def _root():
    return (storage_home() or model_cache()) / "datasets-v1"


def _path(key, record):
    return _root() / (key + "-" + record[3] + Path(record[1]).suffix)


def _plain(path):
    try:
        st = path.lstat()
    except FileNotFoundError:
        return True
    return not (stat.S_ISLNK(st.st_mode) or getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _safe(path):
    return (_plain(path.parent) and _plain(path) and
            (not path.exists() or (path.is_file() and path.stat().st_nlink == 1)))


def _matches(stream, record):
    sha = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        sha.update(block)
    size = stream.tell()
    stream.seek(0)
    return size == record[2] and sha.hexdigest() == record[3]


def cached(key, record):
    if not record:
        return False
    path = _path(key, record)
    try:
        return _safe(path) and path.is_file() and path.stat().st_size == record[2]
    except OSError:
        return False


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _fetch(record, output):
    _, url, size, _, _ = record
    req = Request(url, headers={"User-Agent": "TabCompass/1.0 (user-selected UCI dataset)"})
    for attempt in range(3):
        output.seek(0)
        output.truncate()
        try:
            with build_opener(_NoRedirect()).open(req, timeout=60) as response:
                if response.status != 200 or response.geturl() != url:
                    raise ValueError(_text("下载地址已变更，请查看来源。", "Download location changed. Check the source."))
                while block := response.read(256 * 1024):
                    if output.tell() + len(block) > size:
                        raise ValueError(_text("官方文件已变更，请查看来源。", "File size changed. Check the source."))
                    output.write(block)
            break
        except (URLError, HTTPException, ConnectionError, TimeoutError, SSLError) as err:
            cause = getattr(err, "reason", err)
            retry = (err.code in (408, 500, 502, 503, 504) if isinstance(err, HTTPError)
                     else not isinstance(cause, SSLCertVerificationError))
            if isinstance(err, HTTPError):
                err.close()
            if attempt == 2 or not retry:
                raise ValueError(_text("无法完整下载 UCI 文件。请检查网络后重试，或从来源页手动导入。",
                                       "Could not download from UCI. Check connectivity and retry or import from the source page.")) from err
            sleep(0.5 * (attempt + 1))
    output.seek(0)
    if not _matches(output, record):
        raise ValueError(_text("下载文件与已核验版本不符，未保存。请重试或查看来源。",
                               "Download differs from the verified release. Nothing was saved. Retry or check the source."))


def _changed():
    return ValueError(_text("缓存文件或目录已变更。为保护本机文件，未读取、覆盖或删除。请检查缓存或手动导入。",
                            "Cache file or directory changed. No local file was read into the app, overwritten or deleted. Check storage or import manually."))


@contextmanager
def _locked(path, write):
    try:
        if not _safe(path) or not _plain(path.parent / ".model-access.lock"):
            raise _changed()
        with model_access(path.parent, exclusive=write):
            if not _safe(path):
                raise _changed()
            yield
    except ModelBusy as err:
        raise ValueError(_text("数据集正在使用中，请稍后再试。", "Dataset cache is in use. Try again shortly.")) from err
    except OSError as err:
        raise ValueError(_text("无法访问数据缓存，请检查网络、磁盘空间及文件权限。",
                               "Could not access dataset cache. Check connectivity, disk space and file permissions.")) from err


def manage(row, remove=False):
    record = approved(row)
    if not record:
        raise ValueError(_text("该条目未获自动下载授权。请查看来源页并导入获准使用的文件。",
                               "Automatic download is not approved. Check the source and import authorized files."))
    path = _path(row.id, record)
    with _locked(path, True):
        if path.exists():
            with path.open("rb") as stored:
                if not _matches(stored, record):
                    raise _changed()
            if remove:
                path.unlink()
            return not remove
        if remove:
            return False
        # Same-filesystem staging. An interrupted transfer never becomes a usable entry.
        with tempfile.TemporaryDirectory(dir=path.parent, prefix=".uci-") as folder:
            stage = Path(folder) / "download"
            with stage.open("w+b") as out:
                _fetch(record, out)
            if path.exists() or not _safe(path):
                raise _changed()
            stage.replace(path)
    return True


# Read only named members of a hash-pinned archive. No archive paths are extracted.
_SINGLE = {"uci_182": "slump_test.data", "uci_265": "CASP.csv", "uci_440": "sgemm_product.csv",
           "uci_464": "train.csv"}


def _convert(archive, key, dest):
    if key in _SINGLE:
        with archive.open(_SINGLE[key]) as src:
            shutil.copyfileobj(src, dest)
    elif key == "uci_158":
        dest.write(b"S1,C1,S2,C2,S3,C3,S4,C4,S5,C5,CLASS\n")
        for part in ("poker-hand-training-true.data", "poker-hand-testing.data"):
            with archive.open(part) as src:
                shutil.copyfileobj(src, dest)
            dest.write(b"\n")
    elif key == "uci_243":
        dest.write(b"longitudinal_position,prismatic_coefficient,length_displacement,beam_draught,length_beam,Froude,residuary_resistance\n")
        with archive.open("yacht_hydrodynamics.data") as src:
            for line in src:
                if line.strip():
                    dest.write(b",".join(line.split()) + b"\n")
    elif key == "uci_274":
        for i in (1, 2):
            with archive.open(f"NEW-DATA-{i}.T15.txt") as src:
                names = [item.split(b":", 1)[1] for item in next(src).split()[1:]]
                if i == 1:
                    header = names
                    dest.write(b",".join(names) + b"\n")
                elif header != names:
                    raise ValueError("Incompatible SML2010 headers.")
                for line in src:
                    values = line.split()
                    if values:
                        values[0] = b"-".join(reversed(values[0].split(b"/")))
                        dest.write(b",".join(values) + b"\n")
    elif key == "uci_437":
        from openpyxl import load_workbook
        book = load_workbook(io.BytesIO(archive.read("Residential-Building-Data-Set.xlsx")),
                             read_only=True, data_only=True, keep_links=False)
        text = io.TextIOWrapper(dest, encoding="utf-8", newline="")
        try:
            rows = book.active.values
            next(rows)
            labels = list(next(rows))
            for j in range(12, 107):
                labels[j] += "_lag" + str(1 + (j - 12) // 19)
            writer = csv.writer(text)
            writer.writerow(labels)
            writer.writerows(rows)
        finally:
            text.detach()
            book.close()
    else:
        raise ValueError("No verified reader for this archive.")


def load(row, sample_rows=None, sample_seed=42):
    record = approved(row)
    if not record or not cached(row.id, record):
        raise ValueError(_text("请先在资源库下载数据集，或从来源页获取后导入。", "Download in Library first or import from the source. ") + row.source)
    path = _path(row.id, record)
    settings = dict(sample_rows=sample_rows, sample_seed=sample_seed)
    with _locked(path, False), path.open("rb") as raw:
        if not _matches(raw, record):
            raise _changed()
        if path.suffix == ".zip":
            with ZipFile(raw) as archive, tempfile.SpooledTemporaryFile(max_size=4*1024**2) as table:
                _convert(archive, row.id, table)
                frame = read_stream(table, "data.csv", **settings)[0]
        else:
            frame = read_stream(raw, "data.csv", **settings)[0]
    if frame.attrs["original_n"] != int(row.n) or row.target not in frame:
        raise ValueError(_text("行数或目标列与目录不符，请检查来源。", "Row count or target differs from the catalog. Check the source."))
    frame.attrs.update(catalog_source=row.id, source=row.source, license_url=row.license_url, doi=record[4])
    return frame
