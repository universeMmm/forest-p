"""Seed-scoped checkpoint recovery through real CPU workers and FileStores."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch
from forest_p.training import Checkpoints

if __package__:
    from . import test_training_checkpoint as fixture
else:
    import test_training_checkpoint as fixture


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires FileStore")
class SeedRecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        cpu = patch("forest_p._cluster_membership.discover_local_devices", return_value=("cpu",))
        cpu.start()
        self.addCleanup(cpu.stop)
        self.job = fixture.recipe(steps=4, dynamic=False)
        self.checked = []
        self.folders = {}

    def plan(self, *, resume=False, **changes):
        return replace(self.job, **changes).local(
            "masked-v1", checkpoint_dir=self.root, checkpoint_interval=2, resume=resume,
            device=None if resume else "cpu")

    def check(self, job, result):
        self.checked.append(job.seed)
        self.folders[job.seed] = job.checkpoints.folder
        return dict(quality_ok=True, seed=job.seed)

    def check_exact(self, job, result):
        # Compare dropout, masked batches, nonpersistent buffers and optimizer/scheduler state.
        baseline = replace(self.job, seed=job.seed).run(device="cpu")
        torch.testing.assert_close(fixture.states(result), fixture.states(baseline), rtol=0., atol=0.)
        return self.check(job, result)

    def snapshots(self):
        return {path: path.read_bytes() for path in self.root.rglob("*.pt")}

    def test_preview_uses_seed_namespaces_and_leaves_new_tail_untouched(self):
        with patch("forest_p.cluster.launch", side_effect=AssertionError("unexpected worker")):
            rows = self.plan().preview_seeds([21, 22])
        self.assertEqual([r["seed"] for r in rows], [21, 22])
        self.assertEqual([r["preview"]["source"] for r in rows], ["manual", "manual"])
        self.assertFalse(list(self.root.iterdir()))
        self.plan(steps=2).run_seeds([21], check=self.check)
        before = self.snapshots()
        rows = self.plan(resume=True).preview_seeds([21, 22], start_missing=True)
        self.assertEqual(rows[0]["preview"]["checkpoint_cursor_hint"], 2)
        self.assertEqual(rows[1]["preview"]["source"], "only_device")
        self.assertEqual(self.snapshots(), before)
        self.assertEqual(self.checked, [21])
        self.assertEqual(len(list(self.root.iterdir())), 1)

    def test_each_seed_has_a_stable_namespace_and_completed_jobs_are_checked_again(self):
        first = self.plan(steps=2).run_seeds([61, 62], check=self.check)
        self.assertEqual([r["selection"]["source"] for r in first], ["manual", "manual"])
        initial = dict(self.folders)
        self.assertNotEqual(initial[61], initial[62])
        self.assertNotIn(Checkpoints(self.root, "masked-v1").folder, initial.values())
        self.assertEqual(len(self.snapshots()), 2)
        resumed = self.plan(resume=True)
        for cursor in (2, 4):
            self.checked.clear()
            before = self.snapshots()
            rows = resumed.run_seeds((62, 61), check=self.check_exact)
            self.assertEqual(self.checked, [62, 61])
            self.assertEqual(self.folders, initial)
            self.assertEqual([row["seed"] for row in rows], self.checked)
            for row in rows:
                self.assertEqual(row["devices"], ["cpu"])
                self.assertEqual(row["metrics"], dict(quality_ok=True, seed=row["seed"]))
                self.assertEqual(row["resumed_from_step"], cursor)
                self.assertEqual((row["steps"], row["optimizer_steps"], row["valid_tokens"]), (4, 3, 15))
                decision = row["selection"]
                self.assertEqual(decision["source"], "checkpoint")
                self.assertEqual(decision["completed_steps"], 4 - cursor)
                self.assertEqual(decision["plan"]["completed_candidates"], 0)
            if cursor == 4:
                self.assertEqual(self.snapshots(), before)

    def test_interruption_recovers_committed_prefix_and_can_start_an_uncommitted_tail(self):
        # The second seed may fail before its first commit or just after the second batch.
        for seed, stop in ((71, 0), (81, 2)):
            with self.subTest(stop=stop):
                seeds = [seed, seed + 1, seed + 2]
                self.checked.clear()

                def interrupted(step, start, end, device):
                    if self.checked == [seed] and step == stop:
                        raise RuntimeError("stop in second job")
                    return self.job.batch(step, start, end, device)

                with self.assertRaisesRegex(RuntimeError, "stop in second job"):
                    self.plan(batch=interrupted).run_seeds(seeds, check=self.check)
                self.assertEqual(self.checked, [seed])
                resumed = self.plan(resume=True)
                self.checked.clear()
                rows = resumed.run_seeds(seeds, check=self.check_exact, start_missing=True)
                self.assertEqual(self.checked, seeds)
                self.assertEqual([row["resumed_from_step"] for row in rows], [4, stop, 0])
                self.assertEqual([row["selection"]["source"] for row in rows],
                                 ["checkpoint", "checkpoint" if stop else "only_device", "only_device"])

    def test_missing_first_middle_and_unrequested_tail_cannot_restart(self):
        self.plan().run_seeds([91, 93], check=self.check)
        before = self.snapshots()
        self.checked.clear()
        for seeds, allow in (([90, 91], True), ([90], True), ([91, 92, 93], True), ([91, 92], False)):
            with self.subTest(seeds=seeds):
                with self.assertRaises(ValueError):
                    self.plan(resume=True).run_seeds(seeds, start_missing=allow, check=self.check)
                self.assertEqual(self.snapshots(), before)
                self.assertEqual(self.checked, [])

    def test_unrecognized_tail_is_rejected_but_a_pending_first_write_can_restart(self):
        self.plan(steps=2).run_seeds([94, 95], check=self.check)
        tail, = self.folders[95].glob("*.pt")
        renamed = tail.rename(tail.with_name("renamed.pt"))
        self.checked.clear()
        resumed = self.plan(steps=2, resume=True)
        with self.assertRaisesRegex(ValueError, "Unrecognized checkpoint"):
            resumed.run_seeds([94, 95], check=self.check, start_missing=True)
        self.assertEqual(self.checked, [])
        pending = renamed.rename(renamed.with_name(".pending-uncommitted"))
        pending.write_bytes(b"incomplete staging data")
        rows = resumed.run_seeds([94, 95], check=self.check, start_missing=True)
        self.assertEqual([r["resumed_from_step"] for r in rows], [2, 0])
        self.assertEqual(pending.read_bytes(), b"incomplete staging data")

    def test_damaged_published_generation_cannot_be_mistaken_for_a_new_seed(self):
        self.plan(steps=2).run_seeds([101, 102], check=self.check)
        damaged, = self.folders[102].glob("*.pt")
        damaged.write_bytes(b"truncated")
        before = self.snapshots()
        with self.assertRaises(ValueError):
            self.plan(resume=True, steps=2).run_seeds([101, 102, 103], start_missing=True, check=self.check)
        self.assertEqual(self.snapshots(), before)
        self.assertNotIn(103, self.checked)

    def test_intact_older_generation_still_recovers_the_same_seed(self):
        self.plan().run_seeds([111], check=self.check)
        older, latest = sorted(self.folders[111].glob("*.pt"))
        previous = older.read_bytes()
        latest.write_bytes(b"truncated")
        row, = self.plan(resume=True).run_seeds([111], start_missing=True, check=self.check_exact)
        self.assertEqual(row["resumed_from_step"], 2)
        self.assertEqual(row["selection"]["completed_steps"], 2)
        self.assertEqual(older.read_bytes(), previous)
        self.assertEqual(latest.read_bytes(), b"truncated")

    def test_start_missing_and_absolute_target_options_checked_before_training(self):
        target = self.job.local("masked-v1", selection_target_seconds=3., target_start_time=perf_counter())
        for entry, allow in ((target, False), (self.job.local("masked-v1"), True), (self.plan(), True),
                             (self.plan(resume=True), 1)):
            with self.subTest(allow=allow), self.assertRaises((ValueError, TypeError)):
                entry.run_seeds([123], check=self.check, start_missing=allow)
        self.assertFalse(self.checked)
        self.assertEqual(list(self.root.iterdir()), [])
