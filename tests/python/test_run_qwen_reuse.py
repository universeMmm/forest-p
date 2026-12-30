"""Check the two accumulating scheduling histories with synthetic Qwen callbacks."""
from contextlib import nullcontext
from importlib.util import find_spec
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks import run_qwen_history, run_qwen_recency as shared
from benchmarks import run_qwen_reuse as study, run_qwen_scheduling as scheduling
from forest_p import _cpu_load, _experiment_execution, _series_execution


class ReuseProtocolTests(unittest.TestCase):
    def test_common_prefix_one_probe_and_balanced_holdouts(self):
        self.assertEqual(len(study.ORDER), 8 + 1 + 30)
        prefix, probe, held = study.ORDER[:8], study.ORDER[8], study.ORDER[9:]
        self.assertEqual([arm for _, arm, _ in prefix],
                         ["scheduled_fresh", "scheduled_series", "scheduled_parallel", "scheduled_fresh",
                          "scheduled_series", "scheduled_parallel", "scheduled_series", "scheduled_parallel"])
        self.assertEqual([seed for index, _, seeds in prefix if index == 0 for seed in seeds],
                         list(range(53601, 53617)))
        self.assertEqual(probe, (0, "probe_cpu", (53617,)))
        orders = []
        for i in range(1, 7):
            group = [(arm, seeds) for index, arm, seeds in held if index == i]
            self.assertEqual([seeds for _, seeds in group], [(53616 + 2*i, 53617 + 2*i)] * 5)
            order = [arm for arm, _ in group]
            self.assertCountEqual(order, ["fresh", "series", "parallel", "reuse", "dedicated"])
            self.assertEqual(abs(order.index("reuse") - order.index("dedicated")), 2)
            orders.append(order)
        self.assertEqual(orders[3:], [order[::-1] for order in orders[:3]])
        for first, second in combinations(orders[0], 2):
            self.assertEqual(sum(o.index(first) < o.index(second) for o in orders), 3)


@unittest.skipUnless(find_spec("sqlite3"), "SQLite unavailable")
class ReuseRunnerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "study"
        self.launches = []
        self.origin, self.elapsed = 1000., 0.

    def advance(self, seconds):
        self.elapsed += seconds

    def measure(self, *, fail_at=None, change_profile=False):
        # Fresh and series cost 14 and 10 seconds per pair. Only a genuine
        # overlap can give a time of 8. The extra CPU probe costs 12.
        together = Barrier(2, action=lambda: self.advance(8.), timeout=5)

        def session(args, tasks, device, label):
            def run(task, resources, attempt):
                self.launches.append((label, tasks[task], attempt))
                arm = label.split("-", 1)[1]
                if len(tasks) == 2:
                    self.advance(5.)
                elif arm == "probe_cpu":
                    self.advance(12.)
                elif arm.endswith("fresh"):
                    self.advance(7.)
                else:
                    together.wait()
                return dict(quality_ok=True, run=dict(seed=tasks[task], device=device, label=label))
            return nullcontext(run)

        def fixture(_, folder):
            folder.mkdir()
            return {}

        def compare(a, b):
            return dict(quality_ok=a["seed"] == b["seed"] and b["label"] != fail_at)

        def observe():
            self.advance(.125)
            clear = change_profile and len(self.launches) >= 17
            return dict(status="clear" if clear else "busy", busy_fractions=[.1 if clear else .6] * 3,
                        logical_cpus=10, seconds=.125)

        args = SimpleNamespace(output=self.folder, model_dir=None, accelerator="mps", corpus=None, cpu_threads=4)
        pressure = SimpleNamespace(snapshot=lambda: {})
        with (patch.object(shared, "prepare", fixture), patch.object(shared, "model_digest", return_value="a"*64),
              patch.object(shared, "eligible", return_value=True), patch.object(run_qwen_history, "compare_runs", compare),
              patch.object(shared, "cpu_competition", return_value=nullcontext(pressure)),
              patch.object(shared, "_progress"), patch.object(scheduling, "session", session),
              patch("time.time", lambda: self.origin + self.elapsed), patch("time.perf_counter", lambda: self.elapsed),
              patch.object(_experiment_execution, "perf_counter", lambda: self.elapsed),
              patch.object(_series_execution, "perf_counter", lambda: self.elapsed),
              patch("os.cpu_count", return_value=10), patch.object(_cpu_load, "observe", observe),
              patch("builtins.print"), patch("subprocess.Popen", side_effect=AssertionError)):
            return study.measure(args)

    def snapshot(self, name):
        return shared._snapshot(self.folder / name, self.origin)

    def archive(self):
        data = json.loads((self.folder / "measurements.json").read_bytes())
        self.assertCountEqual(self.launches, [(r["label"], seed, 1) for r in data["records"] for seed in r["seeds"]])
        return data

    def test_identical_prefix_then_independent_writes_and_isolated_controls(self):
        data = self.measure()
        self.assertEqual(data, self.archive())
        self.assertEqual((data["protocol"], data["workers"], data["cold"]), ("qwen-reuse-v1", 6, "series"))
        self.assertTrue(data["complete"])
        self.assertEqual(data["errors"], [])
        rows = data["records"]
        self.assertEqual(tuple((r["index"], r["arm"], tuple(r["seeds"])) for r in rows), study.ORDER)
        self.assertEqual(len(self.launches), 77)
        self.assertEqual(sum(map(len, data["quality"].values())), 120)
        empty = shared._digest([])
        source = empty
        for row in rows[:8]:
            self.assertEqual(row["input_digest"], source)
            self.assertEqual(row["kind"], row["arm"].removeprefix("scheduled_"))
            source = row["output_digest"]
        common = self.snapshot("collection")
        self.assertEqual(len(common), 10)
        self.assertEqual(shared._digest(common), source)
        probe = rows[8]
        self.assertEqual((probe["kind"], probe["input_digest"]), ("collect_cpu", source))
        self.assertEqual(probe["wall_s"], 12.25)
        task, = probe["execution"]["tasks"]
        self.assertEqual((task["task"], task["resources"]), ("first", ["cpu"]))
        previous = {"reuse": source, "dedicated": probe["output_digest"]}
        for i, row in enumerate(rows[9:], 9):
            arm = row["arm"]
            self.assertEqual(row["label"], f"{i:02d}-{arm}")
            self.assertEqual(row["max_age_seconds"], 3600.)
            if arm not in previous:
                self.assertIsNone(row["plan"])
                self.assertEqual(row["input_digest"], empty)
                self.assertEqual(row["output_digest"], shared._digest(self.snapshot("control-" + row["label"])))
                self.assertNotEqual(row["output_digest"], empty)
                continue
            self.assertEqual(row["input_digest"], previous[arm])
            self.assertNotEqual(row["input_digest"], row["output_digest"])
            previous[arm] = row["output_digest"]
            self.assertEqual(row["kind"], "auto")
            self.assertIsNone(row["fallback"])
            self.assertEqual((row["plan"]["selected"], row["execution"]["selected"]), ("independent", "independent"))
            info = row["plan"]["history"]
            self.assertEqual(info["forecast"]["seconds"], 8.)
            solo, = [r for r in info["coverage"] if r["assignments"] == {"first": ["cpu"]}]
            pair, = [r for r in info["coverage"] if len(r["assignments"]) == 2]
            self.assertTrue(pair["eligible"])
            self.assertEqual(pair["samples"], min(5, 2 + row["index"]))
            if arm == "reuse":
                self.assertTrue(pair["whole_batch"])
                self.assertEqual((solo["reason"], solo["samples"]), ("missing_duration", 0))
            else:
                self.assertNotIn("whole_batch", pair)
                self.assertEqual((solo["eligible"], solo["samples"]), (True, 1))
        for name, digest in previous.items():
            stored = self.snapshot(name)
            self.assertEqual(stored[:len(common)], common)
            self.assertEqual(len(stored), len(common) + 6 + int(name == "dedicated"))
            self.assertEqual(shared._digest(stored), digest)

    def test_profile_change_uses_the_declared_cold_placement_once_per_request(self):
        data = self.measure(change_profile=True)
        first = [r for r in data["records"] if r["kind"] == "auto" and r["index"] == 1]
        self.assertEqual(len(first), 2)
        for row in first:
            self.assertIsNone(row["plan"]["selected"])
            self.assertEqual(row["fallback"], "no_estimate")
            self.assertEqual(row["execution"]["selected"], data["cold"])
        self.assertTrue(data["complete"])
        self.assertEqual(data, self.archive())

    def test_failed_comparison_persists_the_attempt_and_stops_before_more_controls(self):
        with self.assertRaisesRegex(ValueError, "Quality mismatch at 11-dedicated"):
            self.measure(fail_at="11-dedicated")
        report = self.archive()
        self.assertFalse(report["complete"])
        self.assertEqual(report["errors"], ["ValueError"])
        rows = report["records"]
        self.assertEqual(len(rows), 12)
        self.assertEqual(rows[-1]["label"], "11-dedicated")
        self.assertTrue(rows[-1]["execution"]["quality_ok"])
        self.assertFalse(report["quality"]["53618"][-1]["quality_ok"])
        self.assertEqual(shared._digest(self.snapshot("reuse")), rows[9]["output_digest"])
        self.assertEqual(shared._digest(self.snapshot("dedicated")), rows[-1]["output_digest"])
