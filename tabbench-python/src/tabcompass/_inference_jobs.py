"""One FIFO interval worker per local web application."""
from collections import deque
from math import isfinite
from secrets import token_hex
from threading import Lock, Thread
from time import monotonic

from ._release import VERSION
from .inference import (_choices, _evaluate_settings, _failure_reason, _real_split, combination_count, model_calls,
                        prepare_conformal, run_inference, validate_settings)


def _previous_intervals(record, settings, source, split):
    """Use only locally archived results on the identical deterministic split.

    A time budget does not change a completed fit. The selected model list
    can change, but all other inputs, including the calibration plan, must match.
    """
    old, output = record["settings"], record["result"]
    def inputs(cfg):
        return {k: v for k, v in cfg.items() if k not in ("model", "timeout_seconds", "context_size")}

    if (not source or not source.get("fingerprint") or record["version"] != VERSION
            or output.get("evaluation") != "inference" or settings["scenario"] != "real"
            or any(record["source"].get(k) != source.get(k) for k in ("dataset", "fingerprint", "sheet"))
            or inputs(settings) != inputs(old)
            or set(_choices(old["context_size"])) != set(_choices(settings["context_size"]))):
        raise ValueError("区间设置或数据已改变，请取消复用。 / Data or settings changed. Turn off interval reuse.")

    selected = set(_choices(settings["model"]))
    adding = bool(selected.difference(_choices(old["model"])))
    ids = split[-1].tolist()
    retained = {}
    for item in output.get("results") or [output]:
        name, n = item["model"], item["context_size"]
        if name not in selected or n not in _choices(settings["context_size"]):
            continue
        if item.get("status", "ok") == "ok":
            if ([pt["row"] for pt in item.get("curve", [])] != ids
                    or (settings.get("method") == "split_conformal"
                        and item.get("calibration_size") != len(split.calibration))):
                raise ValueError("预测行或校准集不一致。 / Query rows or calibration split changed.")
        elif not adding:
            # A resubmission without new models retries only previously failed cells.
            continue
        retained[name, n] = dict(item, status=item.get("status", "ok"), retained=True)
    if not retained or len(retained) == combination_count(settings):
        raise ValueError("没有可补算的组合，请检查模型选择或取消复用。 / Check the models or turn off interval reuse.")
    return retained


class _Cancelled(Exception):
    pass


class InferenceJobs:
    def __init__(self, evaluate=run_inference, on_result=None, load_result=None):
        self.load_result = load_result
        self.evaluate = evaluate
        self.on_result = on_result
        self.lock = Lock()
        self.jobs = {}
        self.pending = deque()
        self.working = False

    @staticmethod
    def summary(job, *, include_result=False):
        # A queued job has no run time. Both durations stop on termination,
        # even if it was cancelled before acquiring the worker.
        end = job["_finished"] if "_finished" in job else monotonic()
        start = job.get("_started", end)
        snapshot = {k: v for k, v in job.items()
                    if not k.startswith("_") and (include_result or k != "result")}
        snapshot.update(queue_seconds=start - job["_queued"], elapsed_seconds=end - start)
        return snapshot

    def submit(self, settings, *, data=None, source=None, previous=None):
        settings = settings.copy()
        real = settings.get("scenario") == "real"
        calibration_rows = None
        if settings.get("method") == "split_conformal":
            # Keep the user's auto setting and requested query limit when
            # restoring a job on another table. Only this run owns the counts.
            requested = settings
            settings, split = prepare_conformal(settings, data)
            calibration_rows = settings["calibration_size"]
            settings["calibration_size"] = requested.get("calibration_size")
            if settings.get("query_rows") is not None:
                settings.pop("query_size", None)
            else:
                settings["query_size"] = requested.get("query_size", 20)
            real = split is not None
            if real:
                settings["features"] = list(split.train.columns)
        else:
            extra = {key: settings.pop(key) for key in ("target", "features", "query_size", "query_rows")
                     if real and key in settings}
            settings = validate_settings(**settings)
            if real:
                split = _real_split(data, extra.get("target"), extra.get("features"), settings["context_size"],
                                    settings["seed"], extra.get("query_size", 20), extra.get("query_rows"))
                settings.update(extra)
        job = dict(id=token_hex(12), settings=settings, state="queued", completed=0,
                   total=combination_count(settings) * model_calls(settings))
        if previous is not None:
            if not real or self.evaluate is not run_inference:
                raise ValueError("Interval reuse requires a regression table.")
            retained = _previous_intervals(previous, settings, source, split)
            skipped = sum(row["status"] != "ok" for row in retained.values())
            job["_retained"] = retained
            job["interval_reuse"] = dict(experiment_id=previous["id"], reused=len(retained) - skipped,
                                         skipped=skipped, runs=combination_count(settings) - len(retained))
            job["total"] = job["interval_reuse"]["runs"] * model_calls(settings)
        if calibration_rows is not None:
            job["calibration_rows"] = calibration_rows
        if real:
            # Avoid retaining whole uploaded frames and unused columns while queued.
            if self.evaluate is run_inference:
                job["_split"] = split
            else:
                job["_data"] = data
            job["source"] = source
        with self.lock:
            job["_queued"] = monotonic()
            self.jobs[job["id"]] = job
            self.pending.append(job)
            if not self.working:
                self.working = True
                Thread(target=self._drain, daemon=True, name="TabCompass-UQ").start()
            return self.summary(job)

    def list(self):
        with self.lock:
            return [self.summary(job) for job in reversed(self.jobs.values())]

    def get(self, id):
        with self.lock:
            job = self.jobs[id]
            snapshot = self.summary(job, include_result=True)
            saved = job.get("_experiment_id")
        if saved:
            result = self.load_result(saved)
            snapshot["result"] = dict(result, experiment_id=saved)
        if "_observed" in job and "result" in snapshot:
            snapshot["result"] = dict(snapshot["result"], observed_by_row=job["_observed"])
        return snapshot

    def forget(self, key):
        with self.lock:
            for id, job in list(self.jobs.items()):
                if job.get("_experiment_id") == key:
                    del self.jobs[id]

    def _trim(self):
        finished = [i for i, j in self.jobs.items() if "_finished" in j]
        for i in finished[:-32]:
            del self.jobs[i]

    def cancel(self, id):
        with self.lock:
            job = self.jobs[id]
            if job["state"] == "queued":
                job.update(state="cancelled", _finished=monotonic())
                job.pop("_data", None)
                job.pop("_split", None)
                job.pop("_retained", None)
                self.pending.remove(job)
                self._trim()
            elif job["state"] == "running":
                job["state"] = "cancelling"
            return self.summary(job)

    def _drain(self):
        while True:
            with self.lock:
                if not self.pending:
                    self.working = False
                    return
                job = self.pending.popleft()
                if job["state"] == "cancelled":
                    continue
                job.update(state="running", _started=monotonic())
            self._run(job)

    def _run(self, job):
        def progress(event):
            with self.lock:
                if job["state"] == "cancelling":
                    raise _Cancelled()
                job["completed"] = event["completed"]
                if "combinations" in event:
                    job["current"] = {key: event[key] for key in ("model", "context_size", "index", "combinations")}

        observed = None
        try:
            kwargs = job["settings"].copy()
            with self.lock:
                if "_data" in job:
                    kwargs["data"] = job.pop("_data")
                split = job.pop("_split", None)
                retained = job.pop("_retained", None)
            if split is not None:
                kwargs.pop("features", None)
                if "calibration_rows" in job:
                    kwargs["calibration_size"] = job["calibration_rows"]
                kwargs["query_size"] = len(split[-1])
                if kwargs.get("query_rows") is not None:
                    kwargs["query_rows"] = split[-1].tolist()
                result = _evaluate_settings(kwargs, progress, split, retained=retained)
                # Share one small set of measurements across models in this session.
                # Never send them to the estimator, job list or persistent archive.
                if kwargs.get("method") == "split_conformal":
                    observed = {str(int(row)): float(y) for row, y in zip(split.rows, split.query_y) if isfinite(y)}
                if retained:
                    result["interval_reuse"] = job["interval_reuse"]
                del split, retained
            else:
                result = self.evaluate(**kwargs, progress_callback=progress)
            if job.get("source"):
                result["source"] = job["source"]
            rows = (result.get("results") or [result]) if isinstance(result, dict) else []
            failures = [r for r in rows if r.get("status", "ok") != "ok"]
            outcome = dict(state="partial" if failures else "completed", result=result, completed=job["total"])
            if rows:
                outcome.update(succeeded=len(rows) - len(failures), failed=len(failures),
                               retries=sum(r.get("fallback") in ("cuda_to_cpu", "mps_to_cpu") for r in rows if not r.get("retained")))
            if failures:
                outcome["error"] = " | ".join(f"{r['model']} (n={r['context_size']}): {r.get('error', '')}"
                                              for r in failures)
                # Progress counts only work dispatched in this job, never archived calls.
                new_failures = sum(not r.get("retained") for r in failures)
                outcome["completed"] = job["total"] - new_failures * model_calls(job["settings"])
                if len(failures) == len(rows):
                    outcome.update(state="failed")
                    outcome.pop("result")
        except _Cancelled:
            outcome = dict(state="cancelled")
        except Exception as exc:
            outcome = dict(state="timeout" if isinstance(exc, TimeoutError) else "failed", error=_failure_reason(exc))
        with self.lock:
            job["_finished"] = monotonic()
            if job["state"] == "cancelling":
                outcome = dict(state="cancelled")
            if outcome["state"] in ("completed", "partial") and self.on_result:
                try:
                    self.on_result(job["settings"].copy(), outcome["result"])
                    # The archive owns the heavy curves; fetch them only when opened.
                    if self.load_result and outcome["result"].get("experiment_id"):
                        outcome["_experiment_id"] = outcome.pop("result")["experiment_id"]
                    elif self.load_result and outcome["result"].get("history_error"):
                        outcome["archive_error"] = "Could not save this result to experiment history."
                except Exception as exc:
                    # A storage failure must not discard a completed simulation.
                    outcome["archive_error"] = str(exc)
            if observed is not None and outcome["state"] in ("completed", "partial"):
                outcome["_observed"] = observed
            job.update(outcome)
            self._trim()
