"""Exercise the recency protocol with SQLite and synthetic callbacks only."""
from contextlib import nullcontext
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks import run_qwen_recency as study
from benchmarks import run_qwen_scheduling as scheduling
from forest_p import _cpu_load
from forest_p.experiments import RunEstimate


class RecencyProtocolTests(unittest.TestCase):
    def test_two_independent_seed_blocks_reverse_the_five_controls(self):
        all_seeds = set()
        for index, group in enumerate(study.GROUPS):
            self.assertEqual(len(group), 9)
            collect = [(arm, seeds) for arm, seeds in group if arm.startswith("collect_")]
            held = [(arm, seeds) for arm, seeds in group if not arm.startswith("collect_")]
            self.assertEqual([arm for arm, _ in collect],
                             ["collect_cpu", "collect_fresh", "collect_parallel", "collect_parallel"])
            expected = ["recent", "expired", "fresh", "parallel", "series"]
            self.assertEqual([arm for arm, _ in held], expected[::-1] if index else expected)
            self.assertEqual(len({seeds for _, seeds in held}), 1)
            inputs = [seed for _, seeds in collect + [held[0]] for seed in seeds]
            self.assertEqual(len(inputs), 9)
            self.assertEqual(sum(len(seeds) for _, seeds in group), 17)
            all_seeds.update(inputs)
        self.assertEqual(all_seeds, set(range(53401, 53419)))

    def test_no_model_access_when_cpu_budget_is_too_small(self):
        with patch("os.cpu_count", return_value=9), patch.object(study, "model_digest") as digest:
            with self.assertRaisesRegex(ValueError, "ten logical CPUs"):
                study.main(["--model-dir", "unused", "--output", "unused"])
            digest.assert_not_called()


@unittest.skipUnless(find_spec("sqlite3"), "SQLite unavailable")
class RecencyStorageTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.history = study.ExperimentHistory(self.folder / "collection", "small", "test")
        self.origin = 1000.
        self.now = self.origin
        self.waited = []

        def wait(seconds):
            self.waited.append(seconds)
            self.now += seconds

        for hook in (patch("time.time", lambda: self.now), patch("time.sleep", wait)):
            hook.start()
            self.addCleanup(hook.stop)

    def collect(self):
        info = self.history.run({"first": ("cpu",)}, lambda *_: {"quality_ok": True})["history"]
        self.assertEqual(info["status"], "recorded")
        return study._snapshot(self.history.directory, self.origin)

    @staticmethod
    def status(history):
        return history.plan({"first": [RunEstimate(("cpu",))]})["history"]["status"]

    def test_only_ttl_differs_and_each_copy_writes_in_isolation(self):
        original = self.collect()
        self.now += .02
        copies = study._copies(self.history, self.origin)
        self.assertEqual(len(self.waited), 1)
        self.assertAlmostEqual(self.waited[0], .031)
        for name, copy in copies.items():
            self.assertEqual(study._snapshot(copy.directory, self.origin), original)
            self.assertEqual(copy.max_age_seconds, 3600. if name == "recent" else .05)
            self.assertEqual(self.status(copy), "hit" if name == "recent" else "expired")
        copies["expired"].run({"first": ("cpu",)}, lambda *_: {"quality_ok": True})
        self.assertEqual(len(study._snapshot(copies["expired"].directory, self.origin)), 2)
        self.assertEqual(study._snapshot(self.history.directory, self.origin), original)
        self.assertEqual(study._snapshot(copies["recent"].directory, self.origin), original)

    def test_no_sleep_or_faked_recovery_when_even_normal_ttl_has_expired(self):
        self.collect()
        self.now += 3600.01
        for copy in study._copies(self.history, self.origin).values():
            self.assertEqual(self.status(copy), "expired")
        self.assertEqual(self.waited, [])

    def test_empty_collection_stays_empty_in_both_arms(self):
        for copy in study._copies(self.history, self.origin).values():
            self.assertEqual(self.status(copy), "miss")
        self.assertEqual(self.waited, [])

    def test_rollback_during_copy_stops_before_dispatch(self):
        self.collect()
        self.now -= 10.
        with self.assertRaisesRegex(ValueError, "Clock moved"):
            study._copies(self.history, self.origin)
        self.assertFalse(self.waited)

    def test_each_callback_once_and_manual_series_after_expiration(self):
        launches = []

        def fake_session(args, tasks, device, label):
            def run(task, resources, attempt):
                launches.append((label, tasks[task], attempt))
                return dict(quality_ok=True, run=dict(seed=tasks[task], device=device))
            return nullcontext(run)

        def fixture(_, folder):
            folder.mkdir()
            return {}

        args = SimpleNamespace(output=self.folder / "study", model_dir=None, accelerator="mps",
                               corpus=None, cpu_threads=4)
        load = dict(status="busy", busy_fractions=[.6]*3, logical_cpus=10, seconds=.12)
        pressure = SimpleNamespace(snapshot=lambda: {})
        with (patch.object(study, "prepare", fixture), patch.object(study, "model_digest", return_value="a"*64),
              patch.object(study, "eligible", return_value=True), patch.object(study, "quality", return_value=[]),
              patch.object(study, "cpu_competition", return_value=nullcontext(pressure)),
              patch.object(study, "_progress"), patch.object(scheduling, "session", fake_session),
              patch("os.cpu_count", return_value=10), patch.object(_cpu_load, "observe", return_value=load),
              patch("builtins.print"), patch("subprocess.Popen", side_effect=AssertionError)):
            data = study.measure(args)
        self.assertTrue(data["complete"])
        self.assertEqual(json.loads((args.output / "measurements.json").read_bytes()), data)
        self.assertCountEqual(launches, [(r["label"], seed, 1) for r in data["records"] for seed in r["seeds"]])
        for index in (0, 1):
            rows = [r for r in data["records"] if r["index"] == index]
            automatic = {r["arm"]: r for r in rows if r["kind"] == "auto"}
            recent, expired = automatic["recent"], automatic["expired"]
            self.assertEqual(recent["input_digest"], expired["input_digest"])
            self.assertEqual(recent["plan"]["history"]["status"], "hit")
            self.assertIsNotNone(recent["plan"]["selected"])
            self.assertEqual(expired["plan"]["history"]["status"], "expired")
            self.assertEqual(expired["fallback"], "no_estimate")
            self.assertEqual(expired["execution"]["selected"], "series")
            for row in rows:
                if row["arm"] in ("fresh", "series", "parallel"):
                    self.assertEqual(row["input_digest"], study._digest([]))
                if row["plan"] is not None:
                    self.assertNotIn("checked_at", row["plan"]["history"].get("window", {}))
                self.assertIsNotNone(row["commit_s"])
                self.assertEqual(row["plan_window_s"] is None, row["kind"] != "auto")
