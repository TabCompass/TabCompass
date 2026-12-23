import unittest

from tabcompass._process import worker_failure


class WorkerMessageTest(unittest.TestCase):
    def test_cuda_exception_precedes_debug_advice(self):
        advice = "\nCompile with TORCH_USE_CUDA_DSA to enable device-side assertions."
        for line in ("RuntimeError: CUDA error: out of memory", "torch.OutOfMemoryError: CUDA out of memory."):
            result = worker_failure(line + advice, "failed")
            self.assertIn("GPU memory", result)
            self.assertNotIn("TORCH_USE", result)
        result = worker_failure("RuntimeError: CUDA error: initialization error" + advice, "failed")
        self.assertIn("initialization error", result)
        self.assertIn("CPU", result)

    def test_metal_error_before_exit_warning(self):
        line = "NotImplementedError: operator not available on MPS"
        log = line + "\nresource_tracker: warning about leaked semaphores"
        self.assertEqual(worker_failure(log, "failed"), line)

    def test_closing_quote_is_not_the_failure_reason(self):
        for log in ("RuntimeError: '\nMPS kernel failed\n'", "RuntimeError: MPS kernel failed\n'"):
            self.assertIn("MPS kernel failed", worker_failure(log, "failed"))
        self.assertEqual(worker_failure("'", "worker exited"), "worker exited")
        self.assertEqual(worker_failure("OpenMP initialization failed\n'", "failed"), "OpenMP initialization failed")

    def test_keep_other_exceptions(self):
        self.assertIn("virtual memory", worker_failure("OSError: [WinError 1455] test", "failed"))
        self.assertEqual("failed", worker_failure("", "failed"))
        self.assertEqual("ValueError: invalid", worker_failure("Traceback\nValueError: invalid\n", "failed"))
