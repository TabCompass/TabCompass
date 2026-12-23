"""Command-line entry points for local analysis, using the same engines as the UI."""
import json
from pathlib import Path
import sys


def _output(args, report, text):
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
        print(f"Saved {args.output}", file=sys.stderr)
    print(payload if args.json else text)


def _records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=15))


def _datasets(args):
    from .datasets import tab_datasets
    frame = tab_datasets(include_external=args.all)
    if args.task:
        frame = frame[frame.task == args.task]
    cols = ["id", "title_en", "task", "target", "n", "p", "available", "can_download"]
    _output(args, _records(frame[cols]), frame[cols].to_string(index=False))


def _download(args):
    from .datasets import _entry, download_dataset
    row = _entry(args.dataset)
    if not row.available:
        if not row.can_download:
            raise ValueError("No managed download for this dataset. Obtain it from the publisher and use --file.")
        download_dataset(row.id)
    print(f"{row.id} is available locally.")


def _inspect(args):
    from ._tables import read_stream
    with args.file.open("rb") as stream:
        frame, _, _ = read_stream(stream, args.file.name, args.sheet, role="inspect")
    columns = [{"name": str(col), "type": str(dtype), "missing": int(count)}
               for col, dtype, count in zip(frame.columns, frame.dtypes, frame.isna().sum())]
    text = [f"{len(frame)} rows, {len(columns)} columns", "Column\tType\tMissing"]
    text.extend("{name}\t{type}\t{missing}".format(**item) for item in columns)
    _output(args, dict(rows=len(frame), columns=columns), "\n".join(text))


def _input(args, regression=False):
    from .datasets import _entry, tab_dataset
    from ._tables import read_table
    if args.file is not None:
        if not args.target or (not regression and not args.task):
            raise ValueError("For --file supply --target" + ("." if regression else " and --task."))
        target, task = args.target, "regression" if regression else args.task
        data = read_table(args.file, sheet=args.sheet)
    else:
        if args.sheet is not None:
            raise ValueError("--sheet requires --file.")
        row = _entry(args.dataset)
        if not row.available:
            raise ValueError(f"{row.id} is not local. " + (f"Run tabcompass download {row.id} first."
                             if row.can_download else "Use --file with data from the publisher."))
        if regression and row.task != "regression":
            raise ValueError("Choose a regression dataset. Run tabcompass datasets --task regression.")
        data = tab_dataset(row.id)
        target, task = row.target, row.task
        if (args.target and args.target != target) or (not regression and args.task and args.task != task):
            raise ValueError("Catalog datasets use their listed target and task. Use --file for custom settings.")
    if target not in data or target in args.ignore:
        raise ValueError("Choose an existing target column and do not include it in --ignore.")
    unknown = set(args.ignore) - set(data.columns)
    if unknown:
        raise ValueError("Unknown column(s) in --ignore: " + ", ".join(sorted(unknown)))
    return data.drop(columns=args.ignore), target, task


def _evaluate(args):
    from .benchmark import run_benchmark
    from ._model_plan import _key
    data, target, task = _input(args)
    if args.predictions and not (args.output or args.json):
        raise ValueError("Use --predictions with --json or --output FILE.")
    result = run_benchmark(data, target, task, models=[_key(m) for m in args.models], train_fraction=args.train_fraction,
                           seed=args.seed, device=args.device, timeout_seconds=args.timeout,
                           tune=args.tune, stacking=args.stacking)
    scores, best = result["scores"], result["recommendation"]
    report = dict(task=task, target=target, seed=args.seed, n_train=len(result["train_rows"]),
                  n_test=len(result["test_rows"]), omitted_rows=result["omitted_rows"],
                  recommendation=best, scores=_records(scores))
    if args.predictions:
        report["predictions"] = _records(result["predictions"])
    text = [f"{task} | {target} | train {report['n_train']} | test {report['n_test']}",
            scores.dropna(axis=1, how="all").to_string(index=False)]
    if best:
        text.append(f"Recommended: {best['model']} ({best['metric']} = {best['value']:.6g})")
    _output(args, report, "\n".join(text))
    return 0 if not scores.empty and scores.status.eq("ok").all() else 1


def _predict(args):
    from ._model_plan import _key
    from ._tables import read_stream
    from .prediction import predict_new_data
    if args.train.samefile(args.test):
        raise ValueError("Choose separate training and test files.")
    if args.target in args.ignore:
        raise ValueError("Do not include the target in --ignore.")
    with args.train.open("rb") as stream:
        train, _, _ = read_stream(stream, args.train.name, args.train_sheet, role="train")
    with args.test.open("rb") as stream:
        test, _, _ = read_stream(stream, args.test.name, args.test_sheet, role="test")
    result = predict_new_data(train, test, args.target, args.task, models=[_key(m) for m in args.models],
                              column_roles={col: "ignore" for col in args.ignore}, seed=args.seed,
                              device=args.device, timeout_seconds=args.timeout, outputs=args.outputs)
    # Keep the input columns (and any identifiers) out of logs and machine-readable output.
    predictions = result.pop("predictions").iloc[:, len(test.columns):].copy()
    predictions.insert(0, "row", range(1, len(test) + 1))
    result.update(columns=list(predictions), predictions=_records(predictions))
    failures = [r for r in result["models"] if r["status"] != "ok"]
    text = [predictions.to_string(index=False, max_rows=30)]
    text.extend(f"{r['model']}: {r.get('message') or r['status']}" for r in failures)
    _output(args, result, "\n".join(text))
    return 1 if failures else 0


def _uq(args):
    from .inference import run_split_conformal, run_tabcuq
    from ._model_plan import _key
    data, target, _ = _input(args, regression=True)
    options = dict(data=data, target=target, model=_key(args.model), context_size=args.context_size,
                   seed=args.seed, device=args.device, timeout_seconds=args.timeout,
                   confidence=args.confidence, query_rows=args.rows, query_size=args.query_size)
    if args.method == "tabcuq":
        if args.calibration_size is not None:
            raise ValueError("--calibration-size applies to split-conformal only.")
        result = run_tabcuq(**options, bootstrap=20 if args.bootstrap is None else args.bootstrap)
        label = "Pointwise confidence intervals for the conditional mean"
    else:
        if args.bootstrap is not None:
            raise ValueError("--bootstrap applies to tabcuq only.")
        result = run_split_conformal(**options, calibration_size=args.calibration_size)
        label = "Prediction intervals for individual outcomes"
    rows = result["curve"]
    text = [f"{label} | {target} | {args.confidence:.0%}", "Row\tLower\tUpper"]
    text.extend("{row}\t{lower:.6g}\t{upper:.6g}".format(**row) for row in rows)
    if result.get("empirical_coverage") is not None:
        text.append(f"Observed coverage: {result['empirical_coverage']:.1%}")
    _output(args, dict(result, method=args.method, target=target), "\n".join(text))


def _history(args):
    import sqlite3
    from .study import Experiments
    try:
        items = Experiments().listing(limit=args.limit)
    except sqlite3.Error as exc:
        raise RuntimeError(f"Cannot read experiment history: {exc}") from exc
    fields = ("id", "created", "task", "target", "models", "version")
    entries = [{k: rec.get(k) for k in fields} for rec in items]
    lines = ["\t".join(fields)] if entries else ["No saved experiments."]
    lines.extend("\t".join(str(rec[k]) for k in fields) for rec in entries)
    _output(args, entries, "\n".join(lines))


def register(sub):
    def command(name, action, caption):
        parser = sub.add_parser(name, help=caption, description=caption)
        parser.set_defaults(action=action)
        if action != _download:
            parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
            parser.add_argument("--output", type=Path, help="Write JSON to a new file, without overwriting")
        return parser

    tasks = ("classification", "regression")
    catalog = command("datasets", _datasets, "List local datasets without downloading")
    catalog.add_argument("--all", action="store_true", help="Include external datasets")
    catalog.add_argument("--task", choices=tasks)
    command("download", _download, "Cache one supported dataset by ID").add_argument("dataset")
    inspect = command("inspect", _inspect, "Check file columns, data types and missing counts")
    inspect.add_argument("file", type=Path)
    inspect.add_argument("--sheet", help="Excel worksheet name")
    history = command("history", _history, "List recently saved workbench experiments (read-only)")
    history.add_argument("--limit", type=int, default=20, help="Number of records, newest first (default 20)")
    evaluate = command("evaluate", _evaluate, "Compare models on a held-out test set")
    uq = command("uq", _uq, "Compute regression intervals for held-out rows")
    predict = command("predict", _predict, "Fit on one file and predict a separate test file")
    predict.add_argument("--train", type=Path, required=True)
    predict.add_argument("--test", type=Path, required=True)
    predict.add_argument("--train-sheet", help="Excel training worksheet name")
    predict.add_argument("--test-sheet", help="Excel test worksheet name")
    predict.add_argument("--task", choices=tasks, required=True)
    predict.add_argument("--target", required=True)
    predict.add_argument("--models", nargs="+", default=["linear"], metavar="ID")
    predict.add_argument("--outputs", nargs="+", choices=("probabilities", "prediction_set", "interval",
                                                          "quantiles", "mean_ci"))
    for parser in (evaluate, uq):
        source = parser.add_mutually_exclusive_group(required=True)
        source.add_argument("dataset", nargs="?", help="Local dataset ID from tabcompass datasets")
        source.add_argument("--file", type=Path, help="Your own local data file")
        parser.add_argument("--sheet", help="Excel worksheet name")
        parser.add_argument("--target", help="Target column (required for --file)")
    for parser in (evaluate, predict, uq):
        parser.add_argument("--ignore", action="append", default=[], metavar="COLUMN",
                            help="Exclude a column, e.g. an ID or future information. Repeat as needed")
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
        parser.add_argument("--timeout", type=float, default=120, help="Seconds per model (default 120)")
    evaluate.add_argument("--task", choices=tasks, help="Required for --file")
    evaluate.add_argument("--models", nargs="+", default=["linear", "tree", "knn"], metavar="ID",
                          help="Model IDs from tabcompass models (default linear tree knn)")
    evaluate.add_argument("--train-fraction", type=float, default=.75)
    evaluate.add_argument("--tune", action="store_true")
    evaluate.add_argument("--stacking", action="store_true")
    evaluate.add_argument("--predictions", action="store_true", help="Include held-out predictions in JSON")
    uq.add_argument("--method", choices=("split-conformal", "tabcuq"), default="split-conformal")
    uq.add_argument("--model", default="linear")
    uq.add_argument("--context-size", type=int, default=50)
    uq.add_argument("--confidence", type=float, choices=(.9, .95, .99), default=.95)
    select = uq.add_mutually_exclusive_group()
    select.add_argument("--rows", help="One-based row numbers, e.g. 2,5,8-10")
    select.add_argument("--query-size", type=int, default=20, help="Number of random query rows (default 20)")
    uq.add_argument("--bootstrap", type=int, help="Wild bootstrap repetitions for TabCUQ (default 20)")
    uq.add_argument("--calibration-size", type=int, help="Calibration rows for split conformal")
