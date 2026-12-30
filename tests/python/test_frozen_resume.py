"""A restored frozen base must be safe even at an already completed cursor."""
from dataclasses import replace
from hashlib import sha256
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch
from forest_p import _frozen_base
from forest_p._training_checkpoint import CheckpointSession
from forest_p.training import Checkpoints, TrainingJob


def _job(spec, steps, events, mutate=None):
    base = None

    def change(*args):
        events.append(mutate)
        with torch.no_grad():
            base.add_(1.)

    def model_factory():
        nonlocal base
        model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Linear(3, 1))
        model[0].requires_grad_(False)
        base = model[0].weight
        if mutate == "model":
            model.register_load_state_dict_post_hook(change)
        if mutate == "state":
            model.register_state_dict_post_hook(change)
        return model

    def optimizer_factory(model):
        optimizer = torch.optim.SGD(model[1].parameters(), lr=.01, momentum=.9)
        if mutate == "optimizer":
            optimizer.register_load_state_dict_post_hook(change)
        return optimizer

    class Schedule(torch.optim.lr_scheduler.StepLR):
        def step(self, *args, **kwargs):
            super().step(*args, **kwargs)
            if mutate == "step" and self.last_epoch > 0:
                change()

        def load_state_dict(self, state_dict):
            super().load_state_dict(state_dict)
            if mutate == "scheduler":
                change()

    def batch(step, start, stop, device):
        events.append(step)
        return torch.full((stop - start, 2), float(step + 1), device=device)

    def validate(model):
        events.append("validate")
        if mutate == "validation":
            change()
        return model(torch.ones(1, 2)).item()

    return TrainingJob(model_factory, optimizer_factory, batch, lambda m, x: m(x).square().mean(),
                       steps=steps, batch_size=2, seed=17, frozen_base=True, checkpoints=spec,
                       scheduler_factory=lambda opt: Schedule(opt, 1, gamma=.8), validate=validate)


class FrozenResumeTests(unittest.TestCase):
    def test_digest_matches_original_bytes_for_strided_offset_and_chunk_boundary(self):
        import ctypes
        source = torch.arange(1024 * 1024 + 11, dtype=torch.float32)
        tensors = [source[5:], source[:32].reshape(4, 8).t(), source[::1024].bfloat16(),
                   torch.empty(0), torch.tensor(2.), torch.tensor([1 + 2j]).conj()]
        expected = sha256()
        for t in tensors:
            raw = t.resolve_conj().contiguous()
            if raw.numel():
                expected.update(ctypes.string_at(raw.data_ptr(), raw.numel() * raw.element_size()))
        self.assertEqual(_frozen_base._digest(tensors), expected.hexdigest())

    def test_late_callbacks_cannot_publish_a_changed_base(self):
        with TemporaryDirectory() as folder:
            for hook in ("step", "state"):
                for compact in (False, True):
                    spec = Checkpoints(folder, f"{hook}-{compact}", omit_frozen=compact)
                    with self.subTest(hook=hook, compact=compact), self.assertRaisesRegex(ValueError, "Frozen base"):
                        _job(spec, 1, [], hook).run(device="cpu")
                    self.assertFalse(list(spec.folder.glob("*.pt")))
        for hook in ("step", "validation"):
            with self.subTest(hook=hook), self.assertRaisesRegex(ValueError, "Frozen base"):
                _job(None, 1, [], hook).run(device="cpu")

    def snapshot(self, compact):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        spec = Checkpoints(temp.name, "frozen-resume", omit_frozen=compact)
        saved = _job(spec, 1, []).run(device="cpu")
        return replace(spec, resume=True), spec.folder / saved.report["checkpoint"]

    def assert_rejected(self, resume, steps, mutate=None):
        events = []
        with patch.object(CheckpointSession, "commit") as commit:
            with self.assertRaisesRegex((ValueError, RuntimeError), "Frozen base"):
                _job(resume, steps, events, mutate).run(device="cpu")
            commit.assert_not_called()
        self.assertEqual(events, [mutate] if mutate else [])

    def test_restore_callbacks_cannot_change_base_before_training_or_validation(self):
        for compact in (True, False):
            resume, _ = self.snapshot(compact)
            for hook in ("model", "optimizer", "scheduler"):
                for steps in (1, 2):
                    with self.subTest(compact=compact, hook=hook, steps=steps):
                        self.assert_rejected(resume, steps, hook)

    def test_finite_full_weight_must_match_saved_base_even_when_file_digest_is_valid(self):
        resume, path = self.snapshot(False)
        data = torch.load(path, weights_only=True, map_location="cpu")
        data["model"]["0.weight"].add_(1.)
        torch.save(data, path)
        digest = sha256(path.read_bytes()).hexdigest()
        path.rename(path.with_name(path.name.rsplit("-", 1)[0] + "-" + digest + ".pt"))
        for steps in (1, 2):
            with self.subTest(steps=steps):
                self.assert_rejected(resume, steps)

    def test_resume_hash_count_and_exact_replay(self):
        for compact in (True, False):
            for steps in (1, 3):
                with self.subTest(compact=compact, steps=steps):
                    resume, _ = self.snapshot(compact)
                    expected = _job(None, steps, []).run(device="cpu")
                    events = []
                    with patch.object(_frozen_base, "_digest", wraps=_frozen_base._digest) as digest:
                        actual = _job(resume, steps, events).run(device="cpu")
                    self.assertEqual(events, [*range(1, steps), "validate"])
                    self.assertEqual(actual.report["resumed_from_step"], 1)
                    self.assertEqual(actual.report["frozen_base"], expected.report["frozen_base"])
                    self.assertEqual(actual.validation, expected.validation)
                    for attr in ("model", "optimizer", "scheduler"):
                        torch.testing.assert_close(getattr(actual, attr).state_dict(),
                                                   getattr(expected, attr).state_dict(), rtol=0., atol=0.)
                    self.assertEqual(digest.call_count, 1 if compact else 2)
