"""Check the series runner without model loads, subprocesses or CPU competition."""
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from io import StringIO
from itertools import count, permutations
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from benchmarks import run_qwen_series as study


class SeriesLauncherTests(unittest.TestCase):
    def test_balanced_orders_and_distinct_seeds(self):
        seeds, conditions, orders = zip(*study.GROUPS)
        self.assertEqual([s for group in seeds for s in group], list(range(53001, 53009)))
        self.assertEqual(conditions, (False, True, True, False))
        arms = {"fresh", "parallel", "inline", "reuse"}
        for row in (*orders, *zip(*orders, strict=True)):
            self.assertEqual(set(row), arms)
        self.assertEqual(orders[0], orders[3][::-1])
        self.assertEqual(orders[1], orders[2][::-1])
        self.assertCountEqual([p for row in orders for p in zip(row, row[1:])], permutations(arms, 2))

    def test_launch_times_paths_and_failures(self):
        for status, body in ((0, '{"ok":true}'), (0, "bad"), (3, '{"ok":false}')):
            with self.subTest(status=status, body=body), TemporaryDirectory() as path:
                args = SimpleNamespace(cpu_threads=4, model_dir=Path("qwen"), output=Path(path))
                target = Path(path) / "00-inline-1.json"
                cmd = study._command(args, [(1, 16), (2, 32)], "mps", False, target)
                self.assertEqual(cmd[:2], [sys.executable, "-B"])
                self.assertEqual(Path(cmd[2]).name, "qwen_series.py")
                self.assertEqual(cmd[-6:], ["--job", "1", "16", "--job", "2", "32"])
                self.assertEqual(cmd[cmd.index("--output") + 1], str(target))
                self.assertNotIn("--reuse", cmd)
                target.write_text(body)
                proc, active = dict(file=target.name), [None]

                def wait():
                    self.assertEqual(active, [125])
                    return status

                child = SimpleNamespace(pid=125, wait=wait)
                with patch.object(subprocess, "Popen") as popen, \
                        patch.object(study, "time", SimpleNamespace(perf_counter=iter([10., 15.]).__next__)):
                    popen.return_value.__enter__.return_value = child
                    if status or body == "bad":
                        with self.assertRaises(ValueError):
                            study._launch(args, proc, cmd, 9., active, 0)
                    else:
                        study._launch(args, proc, cmd, 9., active, 0)
                        self.assertTrue(proc["report"]["ok"])
                    env = popen.call_args.kwargs["env"]
                    self.assertEqual((env["HF_HUB_OFFLINE"], env["OMP_NUM_THREADS"]), ("1", "4"))
                self.assertEqual((proc["status"], proc["start_s"], proc["end_s"]), (status, 1., 6.))
                self.assertEqual(active, [None])

    def simulate(self, failure=None):
        self.snapshots, self.pressure, self.commands, self.checked = [], False, [], []
        self.slots, self.polled = [], False
        args = SimpleNamespace(model_dir=Path("model"), output=Path("target"), cpu_threads=4,
                               corpus=Path("data"), workers=6, accelerator="mps")

        @contextmanager
        def pressure(*, workers):
            self.assertFalse(self.pressure)
            self.pressure = True
            try:
                yield SimpleNamespace(snapshot=iter(["begin", "finish"]).__next__)
            finally:
                self.pressure = False

        def launch(args, proc, cmd, origin, active, slot):
            batch = [(int(cmd[i + 1]), int(cmd[i + 2])) for i, k in enumerate(cmd) if k == "--job"]
            device = cmd[cmd.index("--device") + 1]
            self.commands.append((proc["file"], batch, device, "--reuse" in cmd, self.pressure))
            self.slots.append(active)
            active[slot] = 100 + slot
            jobs = [dict(seed=s, start_s=i * 2 + .1, end_s=i * 2 + 1.9, report={"steps": steps})
                    for i, (s, steps) in enumerate(batch)]
            start = 1. + slot * (1. if "parallel" in proc["file"] and failure != "overlap" else 4.)
            proc.update(start_s=start, end_s=start + 3., status=0,
                        report=dict(protocol="qwen-series-worker-v1", device=device, jobs=jobs,
                                    reuse="--reuse" in cmd))
            if failure == "seed":
                jobs[0]["seed"] += 1

        def wait(futures, timeout):
            self.assertEqual(timeout, .05)
            # Force one simultaneous sample, then let all workers leave.
            for future in futures:
                future.result()
            if self.polled:
                for slots in self.slots:
                    slots[:] = [None] * len(slots)
                self.slots.clear()
            self.polled = not self.polled
            return SimpleNamespace(not_done=self.polled)

        def eligible(run, seed, device, task):
            self.assertEqual(run["seed"], seed)
            self.assertEqual(run["report"]["steps"], 16 if task == "first" else 32)
            self.assertEqual(run["device"], "cpu" if device == "cpu" else "accelerator")
            self.checked.append((seed, device, task))
            return failure != "eligibility"

        def compare(a, b):
            self.assertEqual(a["seed"], b["seed"])
            self.assertNotEqual(a["file"], b["file"])
            return dict(quality_ok=failure != "quality")

        def rss(pid):
            return SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=0 if failure == "rss" else pid))

        with patch.dict(sys.modules, psutil=SimpleNamespace(Process=rss)), \
                patch.object(study, "time", SimpleNamespace(perf_counter=count(0, 10).__next__)), \
                patch.object(study, "_launch", launch), patch.object(study, "wait", wait), \
                patch.object(study, "cpu_competition", pressure), patch.object(study, "eligible", eligible), \
                patch.object(study, "compare_runs", compare), patch.object(study, "_progress") as progress, \
                patch.object(study, "model_digest", return_value="digest"), patch.object(study.os, "cpu_count", return_value=10), \
                patch.object(study, "prepare", return_value={}), patch.object(study, "write_json_atomic",
                     side_effect=lambda path, data, **k: self.snapshots.append(deepcopy(data))), redirect_stdout(StringIO()):
            data = study.measure(args)
            self.assertEqual(progress.call_count, 8)
            for call in progress.call_args_list:
                self.assertEqual(call.args, ("begin", "finish", 10, 6))
        return data

    def test_four_arms_and_pairwise_checks(self):
        data = self.simulate()
        self.assertTrue(data["complete"])
        self.assertEqual(self.snapshots[-1], data)
        self.assertEqual(data["errors"], [])
        self.assertEqual(len(data["records"]), 16)
        self.assertEqual(len(self.checked), 32)
        self.assertEqual(sum(len(q) for q in data["quality"].values()), 48)
        self.assertEqual(len(self.commands), 24)
        for label, jobs, device, reuse, pressure in self.commands:
            self.assertEqual(len(jobs), 2 if "inline" in label or "reuse" in label else 1)
            self.assertEqual(device, "cpu" if "parallel" in label and jobs[0][1] == 16 else "mps")
            self.assertEqual(reuse, "reuse" in label)
            self.assertEqual(pressure, 53003 <= jobs[0][0] <= 53006)
        for row in data["records"]:
            self.assertEqual("pressure" in row, row["index"] in (1, 2))
            self.assertEqual(row["sampled_peak_rss_bytes"], dict(fresh=101, parallel=201, inline=100, reuse=100)[row["arm"]])
            self.assertEqual(row["rss_samples"], 2 if row["arm"] == "fresh" else 1)
            runs = study.flatten(row)
            self.assertEqual([r["seed"] for r in runs], row["seeds"])
            self.assertEqual(len(set(r["file"] for r in runs)), 1 if row["arm"] in ("reuse", "inline") else 2)
            self.assertEqual(runs[0]["start_s"], .1)
            self.assertEqual(runs[0]["end_s"], 1.9)
        self.assertFalse(self.pressure)

    def test_failed_inputs_cannot_complete_the_series(self):
        for failure in ("eligibility", "seed", "overlap", "rss", "quality"):
            with self.subTest(failure=failure):
                with self.assertRaises(ValueError):
                    self.simulate(failure)
                final = self.snapshots[-1]
                self.assertFalse(final["complete"])
                self.assertEqual(final["errors"], ["ValueError"])
                self.assertEqual(final["records"][-1]["wall_s"], 10)
                self.assertTrue(final["records"][-1]["processes"])
                if failure == "quality":
                    self.assertFalse(final["quality"]["53001"][0]["quality_ok"])
                self.assertFalse(self.pressure)

    def test_worker_limits_precede_model_and_corpus_access(self):
        with patch.object(study.os, "cpu_count", return_value=8), patch.object(study, "model_digest", Mock(side_effect=AssertionError)):
            for workers in (0, 5, 7, True):
                with self.subTest(workers=workers), self.assertRaises(ValueError):
                    study.measure(SimpleNamespace(workers=workers))
