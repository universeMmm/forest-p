"""Resume a real two-rank CPU checkpoint with only its original coordinator."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
import random
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch
from forest_p import cluster
from forest_p._training_checkpoint import _writer_lock
from forest_p.training import Checkpoints, TrainingJob

if __package__:
    from . import test_training_checkpoint as masked
    from .test_shrink_resume import recipe
else:
    import test_training_checkpoint as masked
    from test_shrink_resume import recipe


def _commit_pair(ctx, spec):
    torch.set_num_threads(1)
    job = replace(recipe(spec.directory), steps=4, checkpoints=spec)
    job.run(ctx)
    _compact(spec, ctx.rank).run(ctx)


def _compact(spec, rank=0):
    return replace(masked.recipe(steps=2, dynamic=False), model_factory=masked.frozen_model,
                   frozen_base=True, microbatch_size=1 + rank,
                   checkpoints=replace(spec, workload="compact", omit_frozen=True))


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires FileStore")
class ResumeRootTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Spawn a pair once. Every test gets its own independent copy of the
        # first commit and can optionally inject a damaged later generation.
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        spec = Checkpoints(root, "fault", interval=2)
        store = torch.distributed.FileStore(str(root / "store"), -1)

        def launch(node):
            policy = cluster.AutoDevices(None, steps=4, workload=spec.workload, fixed_devices=("cpu", "cpu"))
            return cluster.launch(_commit_pair, prefix="pair", host=f"host-{node}", node_rank=node,
                                  num_nodes=2, args=(spec,), store=store, device_selection=policy,
                                  timeout_seconds=30)

        with ThreadPoolExecutor(2) as pool:
            list(pool.map(launch, (0, 1)))
        cls.first, cls.last = sorted(spec.folder.glob("*.pt"))
        cls.compact, = _compact(spec).checkpoints.folder.glob("*.pt")

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.spec = Checkpoints(self.root, "fault", interval=2)
        self.spec.folder.mkdir()
        self.saved = self.spec.folder / self.first.name
        copyfile(self.first, self.saved)
        self.job = replace(recipe(self.root), checkpoints=self.spec)

    def assert_rejected(self, job, *, host="host-0"):
        before = {path.name: path.read_bytes() for path in self.spec.folder.glob("*.pt")}
        with self.assertRaises(ValueError):
            replace(job, batch=self.fail).resume_root(device="cpu", host=host)
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.spec.folder.glob("*.pt")})

    def test_resume_and_repeat_preserve_state_and_only_consume_missing_batches(self):
        expected = recipe(self.root).run(device="cpu")
        seen, validated = [], []

        def batch(step, start, stop, device):
            seen.extend((step, index) for index in range(start, stop))
            return self.job.batch(step, start, stop, device)

        def validate(model):
            self.assertFalse(torch.is_grad_enabled() or model.training)
            with self.assertRaisesRegex(RuntimeError, "Checkpoint writer already active"):
                with _writer_lock(self.spec.folder):
                    self.fail("writer unlocked during validation")
            validated.append(model.weight.item())
            return validated[-1]

        job = replace(self.job, batch=batch, validate=validate)
        for cursor in (2, 5):
            seen.clear()
            py_rng, rng = random.getstate(), torch.get_rng_state()
            with patch.object(TrainingJob, "probe", side_effect=AssertionError("unexpected probe")), \
                    torch.inference_mode():
                result = job.resume_root(device="cpu", host="host-0")
                self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(random.getstate(), py_rng)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            self.assertEqual(seen, [(step, i) for step in range(cursor, 5) for i in range(8)])
            self.assertIs(job.checkpoints, self.spec)
            self.assertEqual(self.spec, Checkpoints(self.root, "fault", interval=2))
            self.assertEqual(result.selection["source"], "manual")
            self.assertEqual(result.validation, expected.model.weight.item())
            self.assertEqual(result.report["resumed_from_step"], cursor)
            self.assertEqual(result.report["samples_by_rank"], [32])
            self.assertEqual(result.report["retired_samples_by_rank"], [8])
            self.assertEqual(result.report["valid_tokens"], 40)
            self.assertEqual(result.report["optimizer_steps"], 5)
            self.assertEqual([row["allocations"] for row in result.report["history"]], [[4, 4]] * 2 + [[8]] * 3)
            for field in ("model", "optimizer", "scheduler"):
                torch.testing.assert_close(getattr(result, field).state_dict(), getattr(expected, field).state_dict(),
                                           atol=0., rtol=0.)
        self.assertEqual(len(validated), 2)
        self.assertEqual(len(list(self.spec.folder.glob("*.pt"))), 3)
        self.assertEqual(self.saved.read_bytes(), self.first.read_bytes())

    def test_damaged_newer_commit_uses_intact_pair_then_resumes_from_repaired_tail(self):
        broken = self.spec.folder / self.last.name
        broken.write_bytes(b"truncated")
        partial = replace(self.job, steps=4).resume_root(device="cpu", host="host-0")
        self.assertEqual(partial.report["resumed_from_step"], 2)
        self.assertEqual(broken.read_bytes(), b"truncated")
        result = self.job.resume_root(device="cpu", host="host-0")
        self.assertEqual(result.report["resumed_from_step"], 4)
        self.assertEqual(result.report["retired_samples_by_rank"], [8])
        self.assertEqual(result.model.weight.item(), recipe(self.root).run(device="cpu").model.weight.item())

    def test_compact_base_uneven_partitions_and_masked_update_survive_retirement(self):
        job = replace(_compact(self.spec), steps=5)
        folder = job.checkpoints.folder
        folder.mkdir()
        copyfile(self.compact, folder / self.compact.name)

        def other_base():
            model = masked.frozen_model()
            model[0].weight.add_(1)
            return model

        with self.assertRaisesRegex(ValueError, "Frozen base"):
            replace(job, model_factory=other_base).resume_root(device="cpu", host="host-0")
        result = job.resume_root(device="cpu", host="host-0")
        report = result.report
        self.assertEqual(report["resumed_from_step"], 2)
        self.assertEqual(report["retired_samples_by_rank"], [5])
        self.assertEqual([row["allocations"] for row in report["history"]], [[3, 2], [2, 3]] + [[5]] * 3)
        self.assertEqual((report["valid_tokens"], report["optimizer_steps"], result.scheduler.last_epoch), (20, 4, 4))
        final = torch.load(folder / report["checkpoint"], weights_only=True)
        self.assertNotIn("0.weight", final["model"])
        self.assertTrue(final["config"]["omit_frozen"])

    def test_default_host_restores_root_random_streams_and_uses_original_directory(self):
        prior = torch.load(self.saved, weights_only=True)
        self.assertNotEqual(prior["rng"][0]["python"], prior["rng"][1]["python"])
        self.assertFalse(torch.equal(prior["rng"][0]["cpu"], prior["rng"][1]["cpu"]))
        seen = []
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()

        def create():
            os.chdir(elsewhere)
            return self.job.model_factory()

        def batch(step, *args):
            if not seen:
                seen.append(step)
                self.assertEqual(random.getstate(), prior["rng"][0]["python"])
                self.assertTrue(torch.equal(torch.get_rng_state(), prior["rng"][0]["cpu"]))
            return self.job.batch(step, *args)

        job = replace(self.job, checkpoints=replace(self.spec, directory="."),
                      model_factory=create, batch=batch)
        original = Path.cwd()
        try:
            os.chdir(self.root)
            with patch("forest_p._cluster_membership.socket.gethostname", return_value="host-0"):
                result = job.resume_root(device="cpu")
        finally:
            os.chdir(original)
        self.assertEqual(seen, [2])
        self.assertTrue((self.spec.folder / result.report["checkpoint"]).is_file())
        self.assertFalse(list(elsewhere.iterdir()))

    def test_only_established_root_and_matching_configuration(self):
        self.assert_rejected(self.job, host="host-1")
        for change in (dict(seed=1), dict(dynamic=True), dict(batch_size=4), dict(microbatch_size=1),
                       dict(scheduler_factory=None), dict(checkpoints=None),
                       dict(checkpoints=replace(self.spec, workload="other"))):
            with self.subTest(change=change):
                self.assert_rejected(replace(self.job, **change))
        with self.assertRaises(ValueError):
            self.job.resume_root(device="auto", host="host-0")

    def test_local_single_rank_origin_does_not_qualify_even_with_same_host(self):
        spec = replace(self.spec, workload="single")
        replace(self.job, steps=2, checkpoints=spec).local("single", device="cpu").run()
        self.assert_rejected(replace(self.job, checkpoints=spec), host="localhost")
        self.assertEqual(len(list(spec.folder.glob("*.pt"))), 1)

    def test_checks_both_initial_topology_and_history_under_a_valid_digest(self):
        for case in ("different-root", "rank-reappears", "wrong-size"):
            state = torch.load(self.first, weights_only=True)
            if case == "different-root":
                topology = state["initial_topology"]
                state["initial_topology"] = [(0, 0, "another", "cpu"), *topology[1:]]
            elif case == "rank-reappears":
                state["history"][0]["allocations"] = [8]
            else:
                state["history"][0]["allocations"] = [4, 3]
            torch.save(state, self.saved)
            name = self.saved.name.rsplit("-", 1)[0] + "-" + sha256(self.saved.read_bytes()).hexdigest() + ".pt"
            self.saved = self.saved.rename(self.saved.with_name(name))
            with self.subTest(case=case):
                self.assert_rejected(self.job)

    def test_busy_writer_blocks_even_checkpoint_reads(self):
        with _writer_lock(self.spec.folder), patch("forest_p._training_checkpoint._read_generation",
                                                  side_effect=AssertionError("unlocked read")):
            with self.assertRaisesRegex(RuntimeError, "Checkpoint writer already active"):
                self.job.resume_root(device="cpu", host="host-0")

    def test_ssh_journal_rejected_before_model_creation_and_rechecked_under_lock(self):
        journal = self.root / ".forest-p-ssh.json"
        for contents in ('{"status": "pending"}', '{"status": "verified"}', "corrupt"):
            journal.write_text(contents)
            self.assert_rejected(replace(self.job, model_factory=self.fail))
        journal.unlink()

        def create_model():
            journal.touch()
            return self.job.model_factory()

        with patch("forest_p._training_checkpoint._read_generation", side_effect=AssertionError("late check")):
            self.assert_rejected(replace(self.job, model_factory=create_model))
        self.assertTrue(journal.exists())

    @unittest.skipUnless(os.name == "posix", "requires unprivileged symbolic links")
    def test_linked_directory_and_dangling_journal_are_not_authority(self):
        alias = self.root / "alias"
        alias.symlink_to(self.root, target_is_directory=True)
        self.assert_rejected(replace(self.job, checkpoints=replace(self.spec, directory=alias)))
        (self.root / ".forest-p-ssh.json").symlink_to("missing")
        self.assert_rejected(replace(self.job, model_factory=self.fail))
