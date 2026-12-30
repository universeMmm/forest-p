"""Real FileStore launches with a CPU checkpoint and a conflicting device cache."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch
from forest_p import _device_selection as selection, _selection_history as history
from forest_p.cluster import AutoDevices, launch
from forest_p.training import Checkpoints

if __package__:
    from .test_training_checkpoint import recipe, states
else:
    from test_training_checkpoint import recipe, states


def _train(ctx, job, results):
    results.append(job.run(ctx))


def _admit_only(ctx):
    # Only the registered roster and cached timings are synthetic. Never
    # allocate on MPS, even on a machine with an available accelerator.
    pass


@unittest.skipUnless(torch is not None and torch.distributed.is_available() and find_spec("sqlite3"),
                     "requires FileStore and SQLite")
class ResumeLaunchTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = torch.distributed.FileStore(str(self.root / "store"), -1)
        self.addCleanup(delattr, self, "store")
        discovery = patch("forest_p._cluster_membership.discover_local_devices", return_value=("mps", "cpu"))
        discovery.start()
        self.addCleanup(discovery.stop)
        self.job = recipe(steps=8, dynamic=False, checkpoints=Checkpoints(self.root, "masked", interval=4))
        self.resume = replace(self.job, steps=12, checkpoints=replace(self.job.checkpoints, resume=True))
        self.settings = dict(workload="masked", cache_dir=self.root / "cache", history_dir=self.root / "history",
                             inline_single=True)
        self.results = []
        initial = self.train("initial", self.job, fixed_ranks=(1,))
        self.assertEqual(initial.selection["history_write"]["status"], "recorded")
        self.db = self.settings["history_dir"] / history._FILE
        self.original = self.db.read_bytes()

    def train(self, prefix, job, **options):
        policy = AutoDevices(job.probe, job.steps, **self.settings, **options)
        return launch(_train, args=(job, self.results), store=self.store, prefix=prefix,
                      host="local", device_selection=policy)

    def test_resume_pins_cpu_through_conflicting_cache_and_counts_only_new_batches(self):
        # Use the actual lookup path, then demonstrate that a fresh job
        # would accept the cached accelerator even at zero probe budget.
        fresh = replace(self.job, steps=self.resume.steps)
        control = AutoDevices(fresh.probe, fresh.steps, **dict(self.settings, history_dir=None),
                              probe_budget_seconds=0.)
        with patch.object(selection, "_read", wraps=selection._read) as lookup:
            launch(_admit_only, store=self.store, prefix="miss", host="local", device_selection=control)
        path, _, groups = lookup.call_args.args
        rows = [dict(ranks=list(group), setup_seconds=.01,
                     step_seconds=[.01 if group == (0,) else .1] * (control.repeats + 1)) for group in groups]
        self.assertTrue(selection._write(path, rows))
        cache = path.read_bytes()
        hit = launch(_admit_only, store=self.store, prefix="hit", host="local", device_selection=control)
        self.assertEqual(hit.selection["source"], "cache")
        self.assertEqual(hit.ranks[0].device, "mps")

        expected = states(replace(self.resume, checkpoints=None).run(device="cpu"))
        for cursor in (8, 12):
            with (self.subTest(cursor=cursor),
                  patch.object(selection, "_read", side_effect=AssertionError("Unexpected cache read")),
                  patch.object(history, "_connect", side_effect=AssertionError("Unexpected history access"))):
                view = self.train(f"resume-{cursor}", self.resume, max_probe_fraction=None)
                decision = view.selection
                self.assertEqual(decision["source"], "checkpoint")
                self.assertEqual(decision["selected_ranks"], [1])
                self.assertEqual((view.ranks[0].device, view.ranks[0].local_rank), ("cpu", 0))
                self.assertEqual(decision["plan"]["completed_candidates"], 0)
                self.assertEqual(decision["plan"]["probe_steps"], 0)
                scope = torch.distributed.PrefixStore(f"resume-{cursor}", self.store)
                self.assertFalse(scope.check(["selection/trial/0/host/0"]))
                self.assertEqual(decision["completed_steps"], 12 - cursor)
                self.assertEqual(decision["history_write"], dict(status="skipped", reason="partial_training",
                                                                  completed_steps=12 - cursor, full_calibration=False))
                self.assertEqual(self.results[-1].report["resumed_from_step"], cursor)
                self.assertEqual(self.results[-1].report["optimizer_steps"], 11)
                torch.testing.assert_close(states(self.results[-1]), expected, rtol=0., atol=0.)
                self.assertEqual(path.read_bytes(), cache)
                self.assertEqual(self.db.read_bytes(), self.original)

    def test_worker_rejection_after_routing_does_not_poison_fresh_job_history(self):
        # The preview can validate the roster but cannot check optimizer
        # or scheduler schemas until the actual model has been constructed.
        before = sorted(self.job.checkpoints.folder.iterdir())
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            self.train("bad-scheduler", replace(self.resume, scheduler_factory=None))
        self.assertEqual(len(self.results), 1)
        self.assertEqual(sorted(self.job.checkpoints.folder.iterdir()), before)
        self.assertEqual(self.db.read_bytes(), self.original)
        self.assertFalse(self.settings["cache_dir"].exists())
