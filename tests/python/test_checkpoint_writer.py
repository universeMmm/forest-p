"""Single-writer admission and recovery with the same checkpoint namespace."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks._test_support import local_test_store, setUpModule, torch
from forest_p._training_checkpoint import CheckpointSession, _writer_lock
from forest_p.cluster import ClusterContext, ClusterMembership, ClusterRank
from forest_p.training import Checkpoints

if __package__:
    from .test_training_checkpoint import recipe, states
else:
    from test_training_checkpoint import recipe, states


BUSY = "Checkpoint writer already active"


def _running_writer(spec, channel):
    torch.set_num_threads(1)
    job = recipe(steps=4, checkpoints=spec)

    def batch(step, start, stop, device):
        if step in (0, 2) and start == 0:
            channel.send(step)
            if channel.recv() == "exit":
                os._exit(73)  # No Python context-manager cleanup.
        return job.batch(step, start, stop, device)

    replace(job, batch=batch).run(device="cpu")


class CheckpointWriterTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.spec = Checkpoints(self.root, "experiment", interval=2)

    def test_live_writer_excludes_competitors_before_and_after_commit_then_abrupt_exit(self):
        ctx = multiprocessing.get_context("spawn")
        parent, child = ctx.Pipe()
        owner = ctx.Process(target=_running_writer, args=(self.spec, child))
        job = recipe(steps=4, checkpoints=self.spec)
        resume = replace(job, checkpoints=replace(self.spec, resume=True))
        owner.start()
        child.close()
        try:
            self.assertTrue(parent.poll(60))
            self.assertEqual(parent.recv(), 0)
            self.assertFalse(list(self.spec.folder.glob("*.pt")))
            for other in (job, resume):
                with self.assertRaisesRegex(RuntimeError, BUSY):
                    other.run(device="cpu")
            other_key = replace(self.spec, workload="independent")
            replace(job, checkpoints=other_key).run(device="cpu")
            self.assertEqual(len(list(other_key.folder.glob("*.pt"))), 2)
            with job.probe(device="cpu") as probe:
                probe(0)
            parent.send("continue")
            self.assertTrue(parent.poll(60))
            self.assertEqual(parent.recv(), 2)
            first, = self.spec.folder.glob("*.pt")
            original = first.read_bytes()
            with patch("forest_p._training_checkpoint._read_generation", side_effect=AssertionError):
                with self.assertRaisesRegex(RuntimeError, BUSY):
                    resume.run(device="cpu")
            parent.send("exit")
            owner.join(30)
            self.assertEqual(owner.exitcode, 73)
        finally:
            parent.close()
            if owner.is_alive():
                owner.kill()
                owner.join()
            owner.close()
        result = resume.run(device="cpu")
        self.assertEqual(result.report["resumed_from_step"], 2)
        self.assertEqual(first.read_bytes(), original)
        self.assertEqual(len(list(self.spec.folder.glob("*.pt"))), 2)
        reference = replace(job, checkpoints=None).run(device="cpu")
        torch.testing.assert_close(states(result), states(reference), rtol=0., atol=0.)

    def test_validation_holds_lock_and_keyboard_interrupt_releases_it(self):
        def validate(model):
            with self.assertRaisesRegex(RuntimeError, BUSY):
                with _writer_lock(self.spec.folder):
                    self.fail("Checkpoint writer unlocked before validation")
            raise KeyboardInterrupt

        job = recipe(steps=2, checkpoints=self.spec)
        with self.assertRaises(KeyboardInterrupt):
            replace(job, validate=validate).run(device="cpu")
        result = replace(job, checkpoints=replace(self.spec, resume=True)).run(device="cpu")
        self.assertEqual(result.report["resumed_from_step"], 2)
        self.assertEqual(len(list(self.spec.folder.iterdir())), 1)

    def test_failed_admission_and_trainer_initialization_do_not_leak_locks(self):
        job = recipe(steps=2, checkpoints=self.spec)
        with patch("forest_p.training.HybridTrainer", side_effect=ValueError("bad trainer")):
            with self.assertRaisesRegex(ValueError, "bad trainer"):
                job.run(device="cpu")
        self.assertEqual(list(self.spec.folder.iterdir()), [])
        job.run(device="cpu")
        with self.assertRaises(FileExistsError):
            job.run(device="cpu")
        with _writer_lock(self.spec.folder):
            pass

    def test_rank_zero_contention_propagates_to_helper_without_helper_disk_access(self):
        self.spec.folder.mkdir()
        members = tuple(ClusterRank(i, 0, i, f"host-{i}", "cpu") for i in range(2))
        store = local_test_store(timeout=5)
        unused = self.root / "unused"

        def attempt(rank):
            membership = ClusterMembership(2, rank, members)
            ctx = ClusterContext(members[rank], membership, torch.device("cpu"), store)
            spec = replace(self.spec, directory=unused) if rank else self.spec
            job = recipe(steps=2, checkpoints=spec, dynamic=False)
            model = job.model_factory()
            optimizer = None if rank else job.optimizer_factory(model)
            with ExitStack() as resources, self.assertRaisesRegex(RuntimeError, BUSY):
                CheckpointSession(job, ctx, torch, ctx.device, model, optimizer, None, resources=resources)

        with _writer_lock(self.spec.folder), ThreadPoolExecutor(2) as pool:
            list(pool.map(attempt, range(2)))
        self.assertFalse(unused.exists())
        self.assertEqual(list(self.spec.folder.iterdir()), [])

    def test_relative_directory_stays_bound_to_locked_namespace(self):
        destination = self.root / "moved"
        destination.mkdir()
        job = recipe(steps=2, checkpoints=replace(self.spec, directory="."))

        def batch(*args):
            os.chdir(destination)
            return job.batch(*args)

        old = os.getcwd()
        try:
            os.chdir(self.root)
            result = replace(job, batch=batch).run(device="cpu")
        finally:
            os.chdir(old)
        self.assertTrue((self.spec.folder / result.report["checkpoint"]).is_file())
        self.assertFalse(list(destination.iterdir()))
