"""Drive the actual Qwen session protocol using a standard-library-only child."""
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks import qwen_session


_STUB = """
import json, os, sys, time
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
from benchmarks import qwen_cluster, qwen_session
from benchmarks.report import write_json_atomic
config = json.loads(sys.argv[2])
mode = config["label"]
assert "torch" not in sys.modules
assert os.environ["HF_HUB_OFFLINE"] == "1"
assert os.environ["OMP_NUM_THREADS"] == "4"
if mode == "stall":
    time.sleep(30)
def train(job, *, inline):
    assert inline
    if mode == "crash" and job.seed == 302:
        sys.exit(7)
    if mode == "timeout":
        time.sleep(30)
    report = dict(pid=os.getpid(), steps=job.steps, contract=dict(seed=job.seed, devices=job.devices,
                  frozen_sha256="other" if mode == "swap" and job.seed == 302 else "same"))
    write_json_atomic(job.output, {} if mode == "bad" else report, overwrite=False)
    return report
def eligible(row, seed, device, name):
    assert row["start_s"] < row["end_s"]
    assert row["seed"] == seed
    assert row["report"]["contract"]["devices"] == [device]
    return mode != "reject"
sys.modules["benchmarks.run_qwen_queue"] = SimpleNamespace(STEPS={"first":16, "second":32}, eligible=eligible)
qwen_cluster.run = train
qwen_session._worker(config)
if mode == "late":
    sys.exit(3)
"""


class QwenSessionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        for name in ("train.txt", "validation.txt"):
            (self.folder / name).write_text("data")
        self.args = SimpleNamespace(output=self.folder, model_dir=self.folder, cpu_threads=4)
        self.tasks = {"first": 301, "second": 302}

    @contextmanager
    def launch(self, label, *, tasks=None, device="cpu", timeout=5):
        def command(config):
            return [sys.executable, "-B", "-S", "-c", _STUB,
                    str(Path(__file__).resolve().parents[2]), json.dumps(config)]

        with patch.object(qwen_session, "_command", command):
            with qwen_session.session(self.args, self.tasks if tasks is None else tasks, device, label,
                                      timeout=timeout) as run:
                yield run

    def test_one_child_fresh_jobs_complete_reports_and_independent_session(self):
        with self.launch("one") as run:
            results = [run(name, ("cpu",), 1) for name in self.tasks]
        first, second = [r["run"] for r in results]
        self.assertEqual(first["report"]["pid"], second["report"]["pid"])
        self.assertLessEqual(first["end_s"], second["start_s"])
        for result, seed, steps in zip(results, (301, 302), (16, 32), strict=True):
            self.assertTrue(result["quality_ok"])
            self.assertGreater(result["peak_rss_bytes"], 0)
            row = result["run"]
            self.assertEqual((row["device"], row["status"], row["seed"]), ("cpu", 0, seed))
            self.assertEqual(row["file"], f"one-{seed}.json")
            self.assertEqual(row["report"], json.loads((self.folder / row["file"]).read_bytes()))
            self.assertEqual(row["report"]["steps"], steps)
        with self.launch("single", tasks={"second": 302}, device="mps") as run:
            self.assertEqual(run("second", ("mps",), 1)["run"]["device"], "accelerator")

    def test_assignment_order_and_early_stop(self):
        with self.launch("order") as run:
            for task, device, attempt in (("second", "cpu", 1), ("first", "mps", 1), ("first", "cpu", 2)):
                with self.assertRaises(ValueError):
                    run(task, (device,), attempt)
            run("first", ("cpu",), 1)
            with self.assertRaises(ValueError):
                run("first", ("cpu",), 1)
        self.assertFalse((self.folder / "order-302.json").exists())

    def test_reject_preexisting_second_report_before_worker_starts(self):
        target = self.folder / "old-302.json"
        target.write_bytes(b"previous")
        with self.assertRaises(FileExistsError), self.launch("old"):
            self.fail()
        self.assertEqual(target.read_bytes(), b"previous")
        self.assertFalse((self.folder / "old-301.log").exists())
        for tasks in ({}, {"other": 9}, {"first": True}, {"first": 1, "second": 1}):
            with self.assertRaises(ValueError), self.launch("jobs", tasks=tasks):
                self.fail()
        with self.assertRaises(ValueError), self.launch("../path"):
            self.fail()

    def test_failure_does_not_resubmit_or_erase_first_job(self):
        for label, error in (("crash", RuntimeError), ("swap", ValueError)):
            with self.subTest(label=label), self.assertRaises(error), self.launch(label) as run:
                run("first", ("cpu",), 1)
                run("second", ("cpu",), 1)
            self.assertTrue((self.folder / f"{label}-301.json").is_file())
        with self.launch("reject") as run:
            self.assertFalse(run("first", ("cpu",), 1)["quality_ok"])
            with self.assertRaises(ValueError):
                run("second", ("cpu",), 1)
        self.assertFalse((self.folder / "reject-302.json").exists())

    def test_invalid_receipt_and_nonzero_cleanup_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "receipt"), self.launch("bad") as run:
            run("first", ("cpu",), 1)
        with self.assertRaisesRegex(RuntimeError, "status 3"), self.launch("late") as run:
            run("first", ("cpu",), 1)

    def test_timeouts_reap_worker_and_keep_its_log(self):
        children = []
        popen = subprocess.Popen

        def launch(*args, **kwargs):
            children.append(popen(*args, **kwargs))
            return children[-1]

        with patch.object(qwen_session.subprocess, "Popen", launch):
            for label, signal in (("stall", "ready"), ("timeout", "first")):
                with self.subTest(label=label), self.assertRaisesRegex(TimeoutError, signal), \
                        self.launch(label, timeout=.7) as run:
                    run("first", ("cpu",), 1)
                self.assertIsNotNone(children[-1].poll())
                self.assertTrue((self.folder / f"{label}-301.log").exists())
                self.assertFalse((self.folder / f"{label}-301.json").exists())
