"""Training and checkpoint replay under a caller's disabled autograd context."""

from dataclasses import replace
from tempfile import TemporaryDirectory
import unittest

from benchmarks._test_support import setUpModule, torch
from forest_p.training import Checkpoints

if __package__:
    from .test_training_checkpoint import recipe, states
else:
    from test_training_checkpoint import recipe, states


class GradContextCheckpointTests(unittest.TestCase):
    def _run_under(self, mode, job):
        with mode():
            result = job.run(device="cpu")
            self.assertFalse(torch.is_grad_enabled())
            self.assertEqual(torch.is_inference_mode_enabled(), mode is torch.inference_mode)
            return result

    def test_cpu_resume_matches_uninterrupted_training(self):
        with TemporaryDirectory() as folder:
            config = Checkpoints(folder, "reference", interval=2)
            job = recipe(steps=4, checkpoints=config)
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(job.seed)
                initial = job.model_factory()[0].weight.detach().clone()
            reference = job.run(device="cpu")
            expected = torch.load(sorted(config.folder.glob("*.pt"))[0], weights_only=True)
            for mode in (torch.no_grad, torch.inference_mode):
                with self.subTest(mode=mode.__name__):
                    spec = replace(config, workload=mode.__name__)
                    first = self._run_under(mode, replace(job, steps=2, checkpoints=spec))
                    saved = torch.load(spec.folder / first.report["checkpoint"], weights_only=True)
                    # The second batch is masked, so the optimizer has only stepped once.
                    self.assertEqual(saved["cursor"], 2)
                    self.assertEqual(first.report["optimizer_steps"], 1)
                    self.assertFalse(torch.equal(initial, first.model[0].weight))
                    for key in ("model", "optimizer", "scheduler", "nonpersistent"):
                        torch.testing.assert_close(saved[key], expected[key], atol=0., rtol=0.)
                    self.assertTrue(torch.equal(saved["rng"][0]["cpu"], expected["rng"][0]["cpu"]))
                    self.assertEqual(saved["rng"][0]["python"], expected["rng"][0]["python"])

                    result = self._run_under(mode, replace(job, checkpoints=replace(spec, resume=True)))
                    self.assertEqual(result.report["resumed_from_step"], 2)
                    self.assertEqual(result.report["optimizer_steps"], 3)
                    self.assertEqual(result.scheduler.last_epoch, 3)
                    self.assertFalse(torch.equal(first.model[0].weight, result.model[0].weight))
                    self.assertFalse(result.model[0].weight.is_inference())
                    torch.testing.assert_close(states(result), states(reference), atol=0., rtol=0.)
