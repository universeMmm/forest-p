"""A reusable cast is valid only while its source parameter has not changed."""
from contextlib import nullcontext
from dataclasses import replace
import unittest

from benchmarks._test_support import setUpModule, torch
from benchmarks import validate_autocast

if __package__:
    from .test_training_mode import job, model, single
else:
    from test_training_mode import job, model, single


def cached_cast():
    return torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True)


def flags():
    return (torch.is_grad_enabled(), torch.is_inference_mode_enabled(), torch.is_autocast_enabled("cpu"),
            torch.get_autocast_dtype("cpu"), torch.is_autocast_cache_enabled())


class AmbientAutocastTests(unittest.TestCase):
    def test_first_update_drops_weight_cast_from_before_parameter_change(self):
        layer = model()
        trainer = single(layer)
        self.addCleanup(trainer.close)
        x = torch.ones(1, 1)
        with cached_cast():
            self.assertEqual(layer(x).item(), 0.)
            with torch.no_grad():
                layer.weight.fill_(.5)
            record = trainer.step(1, lambda a, b: (layer(x) - 1.).square().mean())
            self.assertEqual(record["loss"], .25)
            self.assertEqual(layer.weight.item(), .75)
            self.assertEqual(layer(x).item(), .75)

    def test_microbatches_in_one_outer_cast_see_each_new_weight(self):
        layer = model()
        trainer = single(layer)
        self.addCleanup(trainer.close)
        observed = []

        def objective(a, b):
            y = layer(torch.ones(b - a, 1))
            self.assertEqual(y.dtype, torch.bfloat16)
            observed.append(y[0].item())
            return (y - 1.).square().mean()

        with torch.no_grad(), cached_cast():
            before = flags()
            for _ in range(3):
                trainer.step(3, objective, microbatch_size=2)
                self.assertEqual(flags(), before)
            self.assertEqual(observed, [0., 0., .5, .5, .75, .75])
            self.assertEqual(layer(torch.ones(1, 1)).item(), .875)

    def test_nested_cast_inside_disabled_outer_scope_including_validation(self):
        def objective(layer, x):
            with cached_cast():
                return (layer(x) - 1.).square().mean()

        def validate(layer):
            self.assertFalse(layer.training)
            self.assertFalse(torch.is_grad_enabled())
            return objective(layer, torch.ones(1, 1)).item()

        spec = replace(job(), steps=3, loss=objective, validate=validate)
        for enabled in (True, False):
            with (self.subTest(enabled=enabled),
                  torch.autocast("cpu", enabled=enabled, cache_enabled=False)):
                before = flags()
                result = spec.run(device="cpu")
                self.assertEqual(flags(), before)
                self.assertEqual(result.report["optimizer_steps"], 3)
                self.assertEqual(result.model.weight.item(), .875)
                self.assertEqual(result.validation, .015625)

    def test_probe_and_production_have_the_same_fresh_weights(self):
        spec = replace(job(), steps=3)
        for mode in (nullcontext, torch.no_grad, torch.inference_mode):
            with self.subTest(mode=mode.__name__), mode(), cached_cast():
                before = flags()
                with spec.probe(device="cpu") as update:
                    for index, loss in enumerate((1., .25, .0625)):
                        self.assertEqual(update(index)["loss"], loss)
                        self.assertEqual(flags(), before)
                result = spec.run(device="cpu")
                self.assertEqual(result.model.weight.item(), .875)
                self.assertEqual(flags(), before)

    def test_failure_clears_the_cast_and_restores_caller_modes(self):
        layer = model()
        trainer = single(layer)
        self.addCleanup(trainer.close)
        x = torch.ones(1, 1)

        def fail(a, b):
            self.assertTrue(torch.is_grad_enabled())
            self.assertEqual(layer(x).item(), 0.)
            raise ValueError("failed after forward")

        with torch.no_grad(), cached_cast():
            before = flags()
            with self.assertRaisesRegex(RuntimeError, "failed after forward"):
                trainer.step(1, fail)
            self.assertEqual(flags(), before)
            layer.weight.fill_(1.)
            self.assertEqual(layer(x).item(), 1.)

    def test_offline_checker_rejects_stale_values_or_wrong_execution_context(self):
        cases = [dict(mode=name, optimizer_steps=3, weight=.875, losses=[1., .25, .0625],
                      validation=.015625, same_process=name != "spawn", worker_autocast=name != "spawn",
                      restored=True) for name in ("direct", "inline", "spawn")]
        report = dict(protocol="autocast-updates-v1", trainer_version="example", device="cpu",
                      dtype="torch.bfloat16", jobs=3, steps_per_job=3, cases=cases, passed=True)
        self.assertEqual(validate_autocast.check(report), report)
        for invalid in (dict(weight=1.5), dict(losses=[1., 1., 1.]), dict(losses=[True, .25, .0625]),
                        dict(validation=1.), dict(optimizer_steps=2), dict(restored=False),
                        dict(same_process=True), dict(worker_autocast=True)):
            wrong = cases[:2] + [cases[2] | invalid]
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_autocast.check(dict(report, cases=wrong))


if __name__ == "__main__":
    unittest.main()
