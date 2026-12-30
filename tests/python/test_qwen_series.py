"""Check job boundaries without loading a model."""
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks import qwen_series as series


class SeriesWorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)
        self.report = path / "series.json"
        self.options = ["--model-dir", str(path), "--train", str(path / "train"),
                        "--validation", str(path / "valid"), "--output", str(self.report)]
        for file in ("train", "valid"):
            (path / file).write_text(file)
        self.jobs = ["--job", "8", "16", "--job", "9", "32"]

    def test_budgets_and_seeds_passed_in_order(self):
        with patch.object(series, "run", return_value={"contract": {"frozen_sha256": "same"}}) as run:
            series.main(self.options + self.jobs)
        report = json.loads(self.report.read_bytes())
        self.assertEqual(report["base_loads"], 2)
        self.assertEqual([r["seed"] for r in report["jobs"]], [8, 9])
        self.assertLessEqual(report["jobs"][0]["end_s"], report["jobs"][1]["start_s"])
        self.assertEqual([(call.args[0].seed, call.args[0].steps) for call in run.call_args_list], [(8, 16), (9, 32)])
        self.assertTrue(all(call.kwargs == dict(inline=True, factory=None) for call in run.call_args_list))
        with self.assertRaises(FileExistsError):
            series.main(self.options + self.jobs)

    def test_failed_second_job_and_changed_base_leave_no_result(self):
        for second in (RuntimeError("failure"), {"contract": {"frozen_sha256": "other"}}):
            with patch.object(series, "run", side_effect=[{"contract": {"frozen_sha256": "same"}}, second]), \
                    self.assertRaises((RuntimeError, ValueError)):
                series.main(self.options + self.jobs)
            self.assertFalse(self.report.exists())

    def test_check_all_jobs_before_first_launch(self):
        with patch.object(series, "run", side_effect=AssertionError), redirect_stderr(StringIO()):
            for seed, steps in (("8", "9"), ("-1", "2"), ("9", "0")):
                with self.assertRaises((ValueError, SystemExit)):
                    series.main(self.options + self.jobs[:4] + [seed, steps])
            self.assertFalse(self.report.exists())
