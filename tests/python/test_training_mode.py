"""Autograd and CUDA state should follow the scope of the real worker."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch
from forest_p.cluster import AutoDevices, launch
from forest_p.hybrid import HybridTrainer
from forest_p.training import TrainingJob


def model():
    layer = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(layer.weight)
    return layer


def optimizer(layer):
    return torch.optim.SGD(layer.parameters(), lr=.25)


def job():
    return TrainingJob(model, optimizer, lambda i, a, b, d: torch.ones(b - a, 1, device=d),
                       lambda layer, x: (layer(x) - 1.).square().mean(), steps=1, batch_size=2)


def single(layer):
    return HybridTrainer(layer, optimizer(layer), None, rank=0, world_size=1, device="cpu", prefix="local")


def flags():
    return torch.is_grad_enabled(), torch.is_inference_mode_enabled()


class TrainingModeTests(unittest.TestCase):
    def test_direct_low_level_step_really_updates_and_restores_context(self):
        for mode in (torch.no_grad, torch.inference_mode):
            with self.subTest(mode=mode.__name__):
                layer = model()
                trainer = single(layer)
                try:
                    with mode():
                        before = flags()
                        trainer.step(2, lambda a, b: (layer.weight - 1.).square().mean(), microbatch_size=1)
                        self.assertEqual(flags(), before)
                        self.assertEqual(layer.weight.item(), .5)
                        self.assertEqual(trainer.report()["steps"], 1)
                finally:
                    trainer.close()

    def test_parameters_constructed_in_inference_mode_are_rejected(self):
        with torch.inference_mode():
            layer = model()
        with self.assertRaisesRegex(RuntimeError, "outside torch.inference_mode"):
            single(layer)

    def test_factory_update_and_validation_have_distinct_modes(self):
        seen = []

        def factory():
            seen.append(("build", *flags()))
            return model()

        def objective(layer, x):
            seen.append(("loss", *flags()))
            return (layer(x) - 1.).square().mean()

        def validate(layer):
            seen.append(("validate", *flags()))
            self.assertFalse(layer.training)
            return layer.weight.item()

        spec = replace(job(), model_factory=factory, loss=objective, validate=validate)
        with torch.inference_mode(), torch.enable_grad():
            before = flags()
            self.assertEqual(before, (True, True))
            out = spec.run(device="cpu")
            self.assertEqual(before, flags())
            self.assertTrue(out.model.training)
            self.assertFalse(torch.is_inference(out.model.weight))
            self.assertEqual(out.validation, .5)
        self.assertEqual(seen, [("build", True, False), ("loss", True, False), ("validate", False, False)])

    def test_probe_enables_grad_only_for_its_own_work(self):
        with torch.no_grad(), job().probe(device="cpu") as update:
            self.assertEqual(flags(), (False, False))
            self.assertEqual(update(0)["loss"], 1.)
            with torch.inference_mode():
                self.assertEqual(update(1)["loss"], .25)
                self.assertEqual(flags(), (False, True))
            self.assertEqual(flags(), (False, False))
        self.assertEqual(flags(), (True, False))

    def test_failed_training_or_probe_restores_grad_inference_and_rng(self):
        def fail(*args):
            self.assertEqual(flags(), (True, False))
            torch.rand(7)
            raise LookupError("objective failed")
        spec = replace(job(), loss=fail)
        for probe in (False, True):
            with self.subTest(probe=probe), torch.inference_mode():
                initial = torch.get_rng_state()
                with self.assertRaisesRegex(RuntimeError, "LookupError: objective failed"):
                    if probe:
                        with spec.probe(device="cpu") as update:
                            update(0)
                    else:
                        spec.run(device="cpu")
                self.assertEqual(flags(), (False, True))
                self.assertTrue(torch.equal(initial, torch.get_rng_state()))

    def test_inline_cuda_device_restored_on_return_and_exception_with_mocked_devices(self):
        # Simulate a process whose original device is not the selected one.
        current = [1]

        @contextmanager
        def switch(target):
            saved = current[0]
            current[0] = torch.device(target).index
            try:
                yield
            finally:
                current[0] = saved

        def set_device(target):
            current[0] = target.index

        for fail in (False, True):
            def worker(ctx):
                self.assertEqual(current[0], 0)
                if fail:
                    raise LookupError("inline failed")

            with (self.subTest(fail=fail), TemporaryDirectory() as root,
                  patch("forest_p._cluster_membership.discover_local_devices", return_value=("cuda:0", "cpu")),
                  patch.object(torch.cuda, "set_device", side_effect=set_device),
                  patch.object(torch.cuda, "device", side_effect=switch)):
                store = torch.distributed.FileStore(str(Path(root, "store")), -1)
                policy = AutoDevices(None, 1, "caller", fixed_devices=("cuda:0",), inline_single=True)
                if fail:
                    with self.assertRaisesRegex(LookupError, "inline failed"):
                        launch(worker, prefix="inline", store=store, device_selection=policy)
                else:
                    launch(worker, prefix="inline", store=store, device_selection=policy)
                self.assertEqual(current[0], 1)
                del store


if __name__ == "__main__":
    unittest.main()
