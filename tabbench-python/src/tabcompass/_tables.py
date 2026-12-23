"""Bounded uploads and reproducible row sampling for both local workbenches."""
import csv
import hashlib
import io
import json
from pathlib import Path
from random import Random
import zipfile

import pandas as pd
from flask import has_request_context, request

MIB = 1024 ** 2
DEFAULT_FILE_MIB = 200
MAX_FILE_MIB = 2048
SOURCE_INDEX = "__tabbench_source__"


def _language():
    return "zh" if has_request_context() and request.headers.get("X-TabCompass-Language") == "zh" else "en"


def _text(zh, en):
    return en if _language() == "en" else zh


def _integer(value, lower, upper, zh, en):
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    raw = str(value).strip()
    if not raw.isdecimal() or len(raw) > 10 or not lower <= int(raw) <= upper:
        raise ValueError(_text(f"{zh}须为 {lower} 至 {upper} 之间的整数。",
                               f"{en} must be an integer between {lower} and {upper}."))
    return int(raw)


def file_limit(value):
    return _integer(value, 1, MAX_FILE_MIB, "文件上限（MiB）", "File limit (MiB)")


def _check_columns(names, minimum):
    if len(set(names)) != len(names) or any(not isinstance(s, str) or not s.strip() for s in names):
        raise ValueError(_text("请为每一列填写非空且唯一的列名。", "Each column needs a unique, nonempty name."))
    if len(names) < minimum:
        raise ValueError(_text(f"数据至少需要 {minimum} 列。", f"Provide at least {minimum} column(s)."))


def _collect(rows, size, seed):
    """Uniform reservoir sampling, followed by restoring the original record order."""
    rng = Random(seed)
    selected, count = [], 0
    for count, row in enumerate(rows, 1):
        if count <= size:
            selected.append((count - 1, row))
        else:
            slot = rng.randrange(count)
            if slot < size:
                selected[slot] = (count - 1, row)
    selected.sort(key=lambda pair: pair[0])
    return [pair[1] for pair in selected], [pair[0] for pair in selected], count


def _from_records(rows, fields, size, seed):
    if size is not None:
        records, positions, count = _collect(rows, size, seed)
        return pd.DataFrame.from_records(records, columns=fields), positions, count
    # Release the individual strings and Python dictionaries as each chunk is built.
    parts, batch = [], []
    for record in rows:
        batch.append(record)
        if len(batch) >= 8192:
            parts.append(pd.DataFrame.from_records(batch, columns=fields))
            batch.clear()
    if batch or not parts:
        parts.append(pd.DataFrame.from_records(batch, columns=fields))
    frame = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    return frame, None, len(frame)


def _json_rows(stream, fields):
    def unique_keys(pairs):
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError(_text("JSON 对象含重复键。", "A JSON record contains duplicate keys."))
        return values

    decoder = json.JSONDecoder(object_pairs_hook=unique_keys)
    error = _text("JSON 需为非空对象数组，每个对象代表一行。", "Use a nonempty JSON array of objects, one per row.")
    # Parse one array item at a time so that a sample does not first build the full table.
    text = io.TextIOWrapper(stream, encoding="utf-8-sig")
    buf, pos = "", 0

    def peek():
        nonlocal buf, pos
        while True:
            while pos < len(buf) and buf[pos] in " \r\t\n":
                pos += 1
            if pos < len(buf):
                return buf[pos]
            buf, pos = text.read(65536), 0
            if not buf:
                return ""

    try:
        if peek() != "[":
            raise ValueError(error)
        pos += 1
        while True:
            if peek() != "{":
                raise ValueError(error)
            while True:
                try:
                    row, pos = decoder.raw_decode(buf, pos)
                    break
                except json.JSONDecodeError:
                    # A record may span chunks, including a split UTF-8 character.
                    more = text.read(max(65536, len(buf) - pos))
                    if not more:
                        raise ValueError(error) from None
                    buf, pos = buf[pos:] + more, 0
            if any(isinstance(v, (list, dict)) for v in row.values()):
                raise ValueError(_text("JSON 字段不能嵌套数组或对象。", "Use scalar values in each JSON field."))
            fields.update(dict.fromkeys(row))
            yield row
            delimiter = peek()
            pos += 1
            if delimiter == "]":
                if peek():
                    raise ValueError(error)
                break
            if delimiter != ",":
                raise ValueError(error)
    finally:
        text.detach()


def _workbook(stream, sheet, minimum, list_first, limit, size, seed):
    from openpyxl import load_workbook
    from openpyxl.utils.exceptions import InvalidFileException

    unpacked_limit = min(MAX_FILE_MIB, max(100, 5 * limit))
    with zipfile.ZipFile(stream) as archive:
        if sum(m.file_size for m in archive.infolist()) > unpacked_limit * MIB:
            raise ValueError(_text(f"工作簿解压后超过 {unpacked_limit} MiB。请只保留需要的数据或另存为 CSV。",
                                   f"Workbook exceeds {unpacked_limit} MiB uncompressed. Keep only needed data or save as CSV."))
    stream.seek(0)
    try:
        book = load_workbook(stream, read_only=True, data_only=True, keep_links=False)
    except (InvalidFileException, KeyError, IndexError) as exc:
        raise ValueError(_text("无法读取此工作簿。", "Unable to read this workbook.")) from exc
    try:
        sheets = book.sheetnames
        if not sheets:
            raise ValueError(_text("工作簿中没有工作表。", "No worksheets were found."))
        if list_first and len(sheets) > 1 and not sheet:
            return None, sheets, None
        if sheet and sheet not in sheets:
            raise ValueError(_text("找不到指定工作表。", "Worksheet not found."))
        name = sheet or sheets[0]
        rows = book[name].values
        head = list(next(rows, ()))
        _check_columns(head, minimum)

        def checked():
            for row in rows:
                if len(row) > len(head) and any(v is not None for v in row[len(head):]):
                    raise ValueError(_text("工作表中存在无列名的数据。", "Some worksheet values have no column header."))
                yield row[:len(head)]

        return _from_records(checked(), head, size, seed), sheets, name
    finally:
        book.close()


# Exact originals from the catalog's UCI data.csv links. Size is only a
# fast filter. Never infer a repair from a filename or an ambiguous header.
_UCI_ORIGINALS = {
    246165: ("a324da057b4eefd5a42203531d7a90dba11c476fddea42e6cf7c2810a1e0c16b", "uci_22"),
    5913: ("9a2a457505e8a7dbe15872209da84d919de6b085a996802b2bdc98899a69d266", "uci_63"),
    28440: ("bf5e08597a5e18780fdaa1f24bc79587e16405bd1c0ee302f21aa70753dd7e37", "uci_90"),
    56340: ("49e7a61b5b39575fa5570b029b5a33be6732d6824e11e94247f2d333b51a4d53", "uci_149"),
    40673: ("fe8112d21cb03471d467181cbfe4ab09a0a5b3a9f17cd2e0c9ebe3ef538ce413", "uci_174"),
    132960755: ("f275fd13e31e919d2318c2e3d87d1244add8704f507416b5af5849d5cf2cece0", "uci_235"),
    45092: ("0eeea8d17f5ad8792d854999d6ddf1602ec4e116616f6ccdfdaef0ba8109e694", "uci_336"),
    21474003: ("afbfbed015d20f8421c32c62db37367c018eb6e92b00ea62a23354af8f84c44e", "uci_365"),
    42498: ("a6ebd135c7870d083520fcb99a76d8477ae42700b72db374e3efbfd103dfbdfd", "uci_571"),
    96194: ("2cd10add9f5a0f0ff79aec7a71e1a2f19c69a571b471c3b5a09189c6881321e1", "uci_597"),
}


def _file_digest(stream):
    digest = hashlib.sha256()
    stream.seek(0)
    for part in iter(lambda: stream.read(MIB), b""):
        digest.update(part)
    stream.seek(0)
    return digest.hexdigest()


def _delimited(stream, ext, minimum, role, size, seed, encoding, original=None):
    stream.seek(0)
    text = io.TextIOWrapper(stream, encoding=encoding, newline="")
    try:
        sep = {".csv": ",", ".tsv": "\t"}.get(ext)
        if sep is None:
            sample = text.read(8192)
            text.seek(0)
            sep = (csv.Sniffer().sniff(sample, delimiters=",\t;|").delimiter
                   if any(d in sample.partition("\n")[0] for d in ",\t;|") else ",")
        reader = csv.reader(text, delimiter=sep)
        header = next(reader, [])
        if original == "uci_22":
            header.append("class")  # the final field is won/nowin
        elif original == "uci_63":
            del header[14]  # an extra repeated header, no corresponding data column
        elif original == "uci_174":
            for index in (5, 10):
                header[index] += "_2"
        _check_columns(header, minimum)

        def checked():
            for number, row in enumerate(reader, 2):
                if not row:
                    continue
                if len(row) != len(header):
                    raise ValueError(_text(f"文件第 {number} 行的字段数与列名不符。",
                                           f"Record {number} has a different field count than the header."))
                yield row

        positions = None
        if size is not None:
            records, positions, count = _collect(checked(), size, seed)
            selected = io.StringIO(newline="")
            writer = csv.writer(selected, delimiter=sep)
            writer.writerow(header)
            writer.writerows(records)
            del records
            selected.seek(0)
        else:
            for _ in checked():
                pass
            text.seek(0)
            selected = text
        reading = dict(keep_default_na=False)
        if original in {"uci_22", "uci_63", "uci_174"}:
            reading.update(header=0, names=header)
        if role == "test":
            reading.update(dtype=str)
        else:
            reading.update(na_values=[""])
        if original in {"uci_336", "uci_365", "uci_571", "uci_597", "uci_235", "uci_90"}:
            markers = ["?", "NaN"] if original == "uci_90" else ["?" if original == "uci_235" else "NaN"]
            reading["na_values"] = ["", *markers]
        frame = pd.read_csv(selected, sep=sep, **reading)
        if original == "uci_336":
            frame["class"] = frame["class"].str.strip()
        if original:
            frame.attrs["catalog_source"] = original
        return frame, positions, len(frame) if positions is None else count
    finally:
        text.detach()


def read_stream(stream, filename, requested_sheet=None, role="evaluation", list_first=False, *,
                file_limit_mib=DEFAULT_FILE_MIB, sample_rows=None, sample_seed=42):
    limit = file_limit(file_limit_mib)
    stream.seek(0, 2)
    if stream.tell() > limit * MIB:
        raise ValueError(_text(f"文件超过 {limit} MiB，请调整文件上限或缩小文件。",
                               f"File exceeds {limit} MiB. Adjust the file limit or use a smaller file."))
    candidate = _UCI_ORIGINALS.get(stream.tell()) if Path(filename).suffix.lower() == ".csv" else None
    digest = _file_digest(stream) if candidate else None
    original = candidate[1] if candidate and digest == candidate[0] else None
    stream.seek(0)
    if original == "uci_149":
        # SHA-256 above pins the complete official CSV. In record 753 all 18
        # features shifted right. UCI's original archive xai.dat:1 gives "bus".
        # Repair only the in-memory parse, before sampling, keeping row numbers.
        lines = stream.readlines()
        row = lines[753].rstrip(b"\r\n")
        if not row.startswith(b",") or not row.endswith(b",204"):
            raise ValueError("Unexpected UCI 149 record.")
        lines[753] = row[1:] + b",bus\n"
        stream = io.BytesIO(b"".join(lines))
    minimum = 1 if role in ("test", "inspect") else 2
    min_rows = {"train": 2, "test": 1, "inspect": 1, "evaluation": 4}[role]
    size = None if role == "test" or sample_rows in ("", None) else _integer(
        sample_rows, min_rows, 2147483647, "抽样行数", "Sample size")
    seed = _integer(sample_seed, 0, 2147483647, "抽样种子", "Sample seed") if size is not None else 42
    ext = Path(filename).suffix.lower()
    sheets, sheet = [], None
    try:
        if ext == ".xlsx":
            parsed, sheets, sheet = _workbook(stream, requested_sheet, minimum, list_first, limit, size, seed)
            if parsed is None:
                return None, sheets, sheet
            data, positions, count = parsed
        elif ext == ".json":
            fields = {}
            data, positions, count = _from_records(_json_rows(stream, fields), None, size, seed)
            data = data.reindex(columns=list(fields))
        elif ext in (".csv", ".tsv", ".txt"):
            try:
                data, positions, count = _delimited(stream, ext, minimum, role, size, seed, "utf-8-sig", original)
            except UnicodeDecodeError:
                data, positions, count = _delimited(stream, ext, minimum, role, size, seed, "gb18030")
        else:
            raise ValueError(_text("支持 CSV、TSV、TXT、XLSX 和 JSON。", "Supported formats: CSV, TSV, TXT, XLSX and JSON."))
    except (UnicodeError, zipfile.BadZipFile, csv.Error, json.JSONDecodeError, pd.errors.ParserError) as exc:
        raise ValueError(_text("文件解析失败，请检查格式与编码。", "Check the file format and text encoding.")) from exc
    _check_columns(list(data.columns), minimum)
    if len(data) < min_rows:
        raise ValueError(_text(f"数据至少需要 {min_rows} 行。", f"Provide at least {min_rows} data row(s)."))
    for column in data.select_dtypes(include=["datetime", "datetimetz"]):
        data[column] = data[column].astype("string")
    if positions is not None and count > len(data):
        data.index = pd.Index(positions, name=SOURCE_INDEX)
        # A change outside the sampled rows must also invalidate a history reconnect.
        data.attrs["file_sha256"] = digest or _file_digest(stream)
    data.attrs.update(original_n=count, sample_rows=size, sample_seed=seed, file_limit_mib=limit)
    return data, sheets, sheet


def read_table(path, sheet=None, *, file_limit_mib=DEFAULT_FILE_MIB, sample_rows=None, sample_seed=42):
    """Read a local evaluation file. Optional uniform sampling retains source order."""
    with Path(path).open("rb") as stream:
        return read_stream(stream, Path(path).name, sheet, file_limit_mib=file_limit_mib,
                           sample_rows=sample_rows, sample_seed=sample_seed)[0]
