"""Exercise the optional CPU contention diagnostic with a local history and fake counters."""

from contextlib import nullcontext
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from benchmarks import validate_plan_change as change
from benchmarks.qwen_cluster import _digest
from forest_p.experiments import ExperimentHistory


def observation(status):
    value = {"clear": .2, "busy": .8, "uncertain": .4}[status]
    return dict(status=status, logical_cpus=10, busy_fractions=[value] * 3, seconds=.12)


@unittest.skipUnless(find_spec("sqlite3"), "requires sqlite3")
class SubmissionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        settings = dict(accelerator="mps", cpu_threads=4)
        self.data = self.folder / "measurements.json"
        self.data.write_text(json.dumps(dict(settings=settings, complete=True, errors=[])))
        root = self.folder / "history"
        history = ExperimentHistory(root, _digest(settings), "local-mps-cpu-4", cpu_resources=("cpu",))
        with patch("forest_p._cpu_load.observe", return_value=observation("clear")):
            for task, resource in [("first", "cpu"), ("first", "mps"), ("second", "mps")]:
                history.run({task: (resource,)}, lambda *_: dict(quality_ok=True))
        self.database = root / change._FILE
        self.original = self.database.read_bytes()

    def run_check(self, *states):
        load = Mock()
        load.snapshot.side_effect = [dict(elapsed_s=.1 + i, cpu_s=.08 + i * .9,
                                          completed=[100 + i * 500], expired=False, workers=1) for i in range(2)]
        with (patch.object(change, "cpu_competition", return_value=nullcontext(load)),
              patch.object(change.time, "sleep"),
              patch("forest_p._cpu_load.observe", side_effect=map(observation, states))):
            return change.run(self.folder, 1)

    def test_pressure_rejects_old_plan_and_replanning_excludes_cpu(self):
        result = self.run_check("uncertain", "clear", "busy", "busy", "busy", "clear")
        self.assertEqual(result["callbacks"], [])
        self.assertEqual(result["replanned"], {"first": ["mps"], "second": ["mps"]})
        self.assertEqual(result["recovered"], {"first": ["cpu"], "second": ["mps"]})
        self.assertEqual(len(result["before"]), 2)
        self.assertEqual(len(result["after"]), 2)
        self.assertEqual(self.database.read_bytes(), self.original)

    def test_unblocked_callback_invalidates_sentinel_without_writing_original_history(self):
        with self.assertRaisesRegex(ValueError, "was not blocked"):
            self.run_check("clear", "clear", "clear")
        self.assertEqual(self.database.read_bytes(), self.original)

    def test_pressure_must_cover_replanning(self):
        with self.assertRaisesRegex(ValueError, "Contention"):
            self.run_check("clear", "busy", "clear")

    def test_incomplete_source_is_rejected(self):
        self.data.write_text(json.dumps(dict(complete=False)))
        with self.assertRaisesRegex(ValueError, "completed"):
            self.run_check()
