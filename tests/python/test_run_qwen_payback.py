"""Exercise paired controls and shared collection using synthetic jobs and SQLite."""
from contextlib import nullcontext
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks import run_qwen_history, run_qwen_payback as study, run_qwen_recency as shared
from benchmarks import run_qwen_scheduling as scheduling
from forest_p import _cpu_load


class PaybackProtocolTests(unittest.TestCase):
    def test_mirrored_controls_and_disjoint_collection(self):
        before, collection, held, after = (study.ORDER[:6], study.ORDER[6:15],
                                           study.ORDER[15:17], study.ORDER[17:])
        self.assertEqual(after, before[::-1])
        self.assertEqual(held, ((1, "recent", (53518, 53519)), (2, "recent", (53520, 53521))))
        self.assertEqual([arm for _, arm, _ in before],
                         ["fresh", "parallel", "series", "series", "fresh", "parallel"])
        for index, _, seeds in held:
            self.assertEqual([pair for i, _, pair in before if i == index], [seeds] * 3)
        self.assertEqual([arm for _, arm, _ in collection],
                         ["collect_cpu", "collect_fresh", "collect_series", "collect_fresh",
                          "collect_series", "collect_parallel", "collect_series",
                          "collect_parallel", "collect_parallel"])
        self.assertEqual([s for i, _, pair in collection if i == 0 for s in pair], list(range(53501, 53518)))


@unittest.skipUnless(find_spec("sqlite3"), "SQLite unavailable")
class PaybackRunnerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "study"
        self.launches = []
        self.origin = 1000.

    def measure(self, fail_at=None):
        def session(args, tasks, device, label):
            def run(task, resources, attempt):
                self.launches.append((label, tasks[task], attempt))
                return dict(quality_ok=True, run=dict(seed=tasks[task], device=device, label=label))
            return nullcontext(run)

        def fixture(_, folder):
            folder.mkdir()
            return {}

        def compare(a, b):
            return dict(quality_ok=a["seed"] == b["seed"] and b["label"] != fail_at)

        args = SimpleNamespace(output=self.folder, model_dir=None, accelerator="mps", corpus=None, cpu_threads=4)
        load = dict(status="busy", busy_fractions=[.6] * 3, logical_cpus=10, seconds=.12)
        pressure = SimpleNamespace(snapshot=lambda: {})
        with (patch.object(shared, "prepare", fixture), patch.object(shared, "model_digest", return_value="a"*64),
              patch.object(shared, "eligible", return_value=True), patch.object(run_qwen_history, "compare_runs", compare),
              patch.object(shared, "cpu_competition", return_value=nullcontext(pressure)),
              patch.object(shared, "_progress"), patch.object(scheduling, "session", session),
              patch("time.time", return_value=self.origin), patch("os.cpu_count", return_value=10),
              patch.object(_cpu_load, "observe", return_value=load), patch("builtins.print"),
              patch("subprocess.Popen", side_effect=AssertionError)):
            return study.measure(args)

    def digest(self, name):
        return shared._digest(shared._snapshot(self.folder / name, self.origin))

    def test_both_plans_read_collection_and_every_control_is_private(self):
        data = self.measure()
        self.assertEqual(json.loads((self.folder / "measurements.json").read_bytes()), data)
        self.assertTrue(data["complete"])
        self.assertEqual(data["errors"], [])
        self.assertEqual(data["horizons"], [1, 2, 5, 10, 20, 50])
        rows = data["records"]
        self.assertEqual(tuple((r["index"], r["arm"], tuple(r["seeds"])) for r in rows), study.ORDER)
        self.assertEqual(len(self.launches), 45)
        self.assertCountEqual(self.launches, [(r["label"], seed, 1) for r in rows for seed in r["seeds"]])
        self.assertEqual(sum(map(len, data["quality"].values())), 84)
        empty = shared._digest([])
        source = empty
        for i, row in enumerate(rows):
            self.assertEqual(row["label"], f"{i:02d}-{row['arm']}")
            self.assertEqual(row["max_age_seconds"], 3600.)
            if row["arm"].startswith("collect_"):
                self.assertEqual(row["input_digest"], source)
                source = row["output_digest"]
            elif row["arm"] == "recent":
                self.assertEqual(row["input_digest"], source)
                self.assertEqual(row["plan"]["history"]["status"], "hit")
                self.assertNotEqual(row["output_digest"], source)
                self.assertEqual(row["output_digest"], self.digest(f"held-{row['index']}"))
            else:
                self.assertEqual(row["input_digest"], empty)
                self.assertNotEqual(row["output_digest"], empty)
                self.assertEqual(row["output_digest"], self.digest("control-" + row["label"]))
        self.assertEqual(self.digest("collection"), source)

    def test_cross_run_quality_failure_preserves_the_failing_result_and_stops(self):
        with self.assertRaisesRegex(ValueError, "Quality mismatch at 15-recent"):
            self.measure(fail_at="15-recent")
        data = json.loads((self.folder / "measurements.json").read_bytes())
        self.assertFalse(data["complete"])
        self.assertEqual(data["errors"], ["ValueError"])
        self.assertFalse(data["quality"]["53518"][-1]["quality_ok"])
        rows = data["records"]
        self.assertEqual(len(rows), 16)
        self.assertTrue(rows[-1]["execution"]["quality_ok"])
        self.assertEqual(self.digest("held-2"), self.digest("collection"))
        self.assertCountEqual(self.launches, [(r["label"], seed, 1) for r in rows for seed in r["seeds"]])
