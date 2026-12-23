"""Deterministic queue and execution clocks for the TabCUQ job panel."""
import unittest
from unittest.mock import patch

from tabcompass._inference_jobs import InferenceJobs


SETTINGS = dict(model="kernel", context_size=15, bootstrap=3, repetitions=2, seed=42,
                device="auto", timeout_seconds=60, scenario="U1", confidence=.95)


class JobTimingTest(unittest.TestCase):
    def setUp(self):
        # Start the worker on demand so the assertions never depend on CPU load.
        clock = patch("tabcompass._inference_jobs.monotonic", return_value=0.0)
        thread = patch("tabcompass._inference_jobs.Thread")
        self.clock = clock.start()
        self.thread = thread.start()
        self.addCleanup(clock.stop)
        self.addCleanup(thread.stop)

    def drain(self):
        self.thread.call_args.kwargs["target"]()

    def check(self, job, state, wait, elapsed):
        self.assertEqual(job["state"], state)
        self.assertEqual(job["queue_seconds"], wait)
        self.assertEqual(job["elapsed_seconds"], elapsed)
        self.assertFalse(any(key.startswith("_") for key in job))

    def test_separate_queue_and_run_times_survive_polling_and_archive(self):
        snapshots, archive = [], []

        def evaluate(seed, progress_callback, **kwargs):
            if seed == 1:
                self.clock.return_value = 3.5
                progress_callback(dict(completed=2))
                snapshots.extend(jobs.list())
                self.clock.return_value = 5.0
            else:
                self.clock.return_value = 8.0
            return dict(seed=seed)

        def save(settings, result):
            archive.append(result.copy())
            self.clock.return_value += .5

        jobs = InferenceJobs(evaluate, on_result=save)
        first = jobs.submit(dict(SETTINGS, seed=1))
        self.check(first, "queued", 0.0, 0.0)
        self.clock.return_value = 1.0
        second = jobs.submit(dict(SETTINGS, seed=2))
        self.clock.return_value = 2.0
        self.drain()
        self.check(snapshots[0], "queued", 2.5, 0.0)
        self.check(snapshots[1], "running", 2.0, 1.5)
        self.clock.return_value = 100.0
        self.check(jobs.get(first["id"]), "completed", 2.0, 3.0)
        self.check(jobs.get(second["id"]), "completed", 4.5, 2.5)
        self.assertEqual(archive, [dict(seed=1), dict(seed=2)])
        self.assertEqual(jobs.get(first["id"])["result"], archive[0])
        self.assertTrue(all("result" not in job for job in jobs.list()))

    def test_queued_and_running_cancellation(self):
        snapshots = []

        def evaluate(progress_callback, **kwargs):
            self.clock.return_value = 7.0
            snapshots.append(jobs.cancel(first))
            self.clock.return_value = 7.5
            progress_callback(dict(completed=1))

        jobs = InferenceJobs(evaluate)
        first = jobs.submit(SETTINGS)["id"]
        second = jobs.submit(SETTINGS)["id"]
        self.clock.return_value = 1.25
        self.check(jobs.cancel(second), "cancelled", 1.25, 0.0)
        self.clock.return_value = 2.0
        self.drain()
        self.check(snapshots[0], "cancelling", 2.0, 5.0)
        self.clock.return_value = 100.0
        self.check(jobs.cancel(first), "cancelled", 2.0, 5.5)
        self.check(jobs.get(second), "cancelled", 1.25, 0.0)

    def test_timeout_and_failure_freeze_elapsed_time(self):
        def evaluate(seed, **kwargs):
            self.clock.return_value += 2.25
            if seed == 1:
                raise TimeoutError("budget")
            raise ValueError("invalid")

        jobs = InferenceJobs(evaluate)
        jobs.submit(dict(SETTINGS, seed=1))
        jobs.submit(dict(SETTINGS, seed=2))
        self.drain()
        self.clock.return_value = 100.0
        failed, timeout = jobs.list()
        self.check(timeout, "timeout", 0.0, 2.25)
        self.check(failed, "failed", 2.25, 2.25)
