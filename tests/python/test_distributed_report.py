import os
import signal
import subprocess
import sys
import unittest

from benchmarks.compare_distributed import Arm, _run_launcher, markdown, summarize


class DistributedReportTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "POSIX signal handlers required")
    def test_comparison_launcher_restores_sigterm_handler_after_normal_exit(self):
        def custom_handler(_signal, _frame):
            pass

        previous = signal.getsignal(signal.SIGTERM)
        try:
            for handler in (signal.SIG_DFL, custom_handler):
                with self.subTest(handler=handler):
                    signal.signal(signal.SIGTERM, handler)
                    command = [sys.executable, "-c", "raise SystemExit(7)"]
                    self.assertEqual(_run_launcher(command, subprocess.DEVNULL, os.environ.copy()), 7)
                    self.assertIs(signal.getsignal(signal.SIGTERM), handler)
        finally:
            signal.signal(signal.SIGTERM, previous)

    def test_direct_comparisons_and_strong_scaling(self):
        runs = {}
        for world in (1, 2):
            for engine, speed in (("ddp", 100), ("zero2", 125)):
                for flag, multiplier in (("off", 1), ("on", 1.1)):
                    throughput = speed * multiplier * (1.8 if world == 2 else 1)
                    runs[Arm(world, engine, flag)] = {
                        101: dict(tokens_s=throughput, target_s=100 / throughput,
                                  validation_loss=2.4, peak_bytes=100)}
        report = summarize(runs, [101], 2, "cuda", {})
        delta = report["comparisons"]["2x-ddp-on vs 2x-zero2-off"]
        self.assertAlmostEqual(delta["throughput_change"]["percent"], -12)
        self.assertAlmostEqual(report["strong_scaling_efficiency_pct"]["2x-ddp-on"], 90)
        self.assertEqual(report["complete_configurations"]["2x-zero2-off"]["tokens_per_gpu_s"], 112.5)
        self.assertIn("2x-ddp-on vs 2x-zero2-off", markdown(report))

    def test_partial_results_keep_only_complete_pairs(self):
        off, on = (Arm(2, "ddp", flag) for flag in ("off", "on"))
        row = dict(tokens_s=20, target_s=None, validation_loss=3., peak_bytes=None)
        result = summarize({off: {101: row, 102: row}, on: {101: row}}, [101, 102], 2, "cpu",
                           {on: "failed for seed 102"})
        self.assertEqual(set(result["complete_configurations"]), {off.name})
        self.assertIsNone(result["complete_configurations"][off.name]["tokens_per_gpu_s"])
        self.assertFalse(result["comparisons"])
        self.assertIn("failed for seed 102", markdown(result))
