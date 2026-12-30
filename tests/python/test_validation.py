"""Validate completed CPU training against a separately updated full-batch model."""
from copy import deepcopy
from dataclasses import replace
import json
import random
import unittest

from benchmarks._test_support import setUpModule, torch
from forest_p.training import TrainingJob
from forest_p.validation import check_training


def model_factory():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
    for layer in model:
        torch.nn.init.constant_(layer.weight, .125)
        torch.nn.init.constant_(layer.bias, .25)
    model.register_buffer("gain", torch.tensor(.5))
    model.register_buffer("counter", torch.tensor(3, dtype=torch.int64))
    return model


def optimizer_factory(model):
    groups = [dict(params=[layer.weight for layer in model], lr=.01),
              dict(params=[layer.bias for layer in model], lr=.02)]
    return torch.optim.AdamW(groups, foreach=False, fused=False)


def scheduler_factory(optimizer):
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=.5)


def validate(model):
    return float(model(torch.ones(1, 2)).mean().item())


def train(counts=None, *, scheduled=True):
    def batch(step, start, stop, device):
        positions = torch.arange(8, device=device).reshape(4, 2)[start:stop]
        return (positions.float() + step) / 8., None if counts is None else positions < counts[step]

    def objective(model, sample):
        x, mask = sample
        values = model(x).square() * model.gain
        if mask is None:
            return values.mean()
        return values[mask].sum(), int(mask.sum().item())

    job = TrainingJob(model_factory, optimizer_factory, batch, objective, steps=3, batch_size=4,
                      normalization="samples" if counts is None else "tokens", microbatch_size=2,
                      scheduler_factory=scheduler_factory if scheduled else None, validate=validate)
    actual = job.run(device="cpu")
    with torch.random.fork_rng(devices=[]):
        model = model_factory()
        optimizer = optimizer_factory(model)
        scheduler = scheduler_factory(optimizer) if scheduled else None
        losses = []
        for step in range(job.steps):
            optimizer.zero_grad(set_to_none=True)
            value = objective(model, batch(step, 0, job.batch_size, "cpu"))
            if counts is not None:
                if not counts[step]:
                    losses.append(None)
                    continue
                value = value[0] / counts[step]
            losses.append(value.item())
            value.backward()
            optimizer.step()
            if scheduled:
                scheduler.step()
        with torch.no_grad():
            metric = validate(model.eval())
    return actual, dict(reference_model=model, reference_optimizer=optimizer, reference_scheduler=scheduler,
                        losses=losses, valid_tokens=counts, validation=metric)


class TrainingValidationTests(unittest.TestCase):
    def reject(self, actual, reference, **changes):
        with self.assertRaises((ValueError, TypeError)):
            check_training(actual, **dict(reference, **changes))

    def test_agreement_is_json_serializable_and_leaves_both_runs_and_rng_unchanged(self):
        actual, ref = train()
        objects = [actual.model, actual.optimizer, actual.scheduler, ref["reference_model"],
                   ref["reference_optimizer"], ref["reference_scheduler"]]
        states = [deepcopy(obj.state_dict()) for obj in objects]
        modes = actual.model.training, ref["reference_model"].training
        report = deepcopy(actual.report)
        rng = torch.get_rng_state(), random.getstate()
        summary = check_training(actual, **ref)
        self.reject(actual, ref, validation=99.)
        self.assertTrue(summary["quality_ok"])
        self.assertEqual(json.loads(json.dumps(summary, allow_nan=False)), summary)
        self.assertEqual((summary["normalization"], summary["steps"], summary["optimizer_steps"]), ("samples", 3, 3))
        for name in ("max_loss_difference", "validation_difference", "max_state_difference",
                     "max_optimizer_difference", "max_scheduler_difference"):
            self.assertLessEqual(summary[name], 1.e-6)
        self.assertTrue(torch.equal(rng[0], torch.get_rng_state()))
        self.assertEqual(rng[1], random.getstate())
        self.assertEqual(modes, (actual.model.training, ref["reference_model"].training))
        self.assertEqual(actual.report, report)
        for obj, state in zip(objects, states, strict=True):
            torch.testing.assert_close(obj.state_dict(), state, atol=0., rtol=0.)

    def test_token_normalization_skips_empty_steps_including_an_entirely_masked_run(self):
        for counts, updates in [((6, 0, 2), 2), ((0, 0, 0), 0)]:
            with self.subTest(counts=counts):
                actual, ref = train(counts)
                summary = check_training(actual, **ref)
                self.assertTrue(summary["quality_ok"])
                self.assertEqual((summary["normalization"], summary["steps"]), ("tokens", 3))
                self.assertEqual((summary["optimizer_steps"], actual.scheduler.last_epoch), (updates, updates))
                self.assertIsNone(ref["losses"][1])
                self.reject(actual, ref, losses=[ref["losses"][0], 0., ref["losses"][2]])
                altered = deepcopy(actual.report)
                altered["history"][1]["loss"] = 0.
                self.reject(replace(actual, report=altered), ref)

    def test_exact_token_counts_and_total_even_when_loss_tolerance_is_large(self):
        actual, ref = train((6, 0, 2))
        for counts in (None, [8], [2, 0, 6], [6, False, 2], [6., 0, 2], [6, -1, 3]):
            with self.subTest(counts=counts):
                self.reject(actual, ref, valid_tokens=counts, atol=100.)
        for key, value in (("valid_tokens", 9), ("optimizer_steps", 3), ("normalization", "samples")):
            self.reject(replace(actual, report=dict(actual.report, **{key: value})), ref)
        actual.report["history"][1]["valid_tokens"] = False
        self.reject(actual, ref)

    def test_rank_and_step_structure_must_match_the_full_reference(self):
        actual, ref = train(scheduled=False)
        self.assertIsNone(check_training(actual, **ref)["max_scheduler_difference"])
        self.reject(replace(actual, optimizer=None), ref)
        self.reject(object(), ref)
        self.reject(actual, ref, losses=ref["losses"][:-1])
        self.reject(actual, ref, losses=iter(ref["losses"]))
        self.reject(replace(actual, report={}), ref)
        for key, value in (("steps", 2), ("optimizer_steps", 2), ("normalization", "unknown")):
            self.reject(replace(actual, report=dict(actual.report, **{key: value})), ref)
        altered = deepcopy(actual.report)
        del altered["history"][0]["loss"]
        self.reject(replace(actual, report=altered), ref)
        actual.report["history"][1]["step"] = 1
        self.reject(actual, ref)

    def test_sample_normalization_forbids_token_counts_on_either_side(self):
        actual, ref = train()
        self.reject(actual, ref, valid_tokens=[1, 1, 1])
        self.reject(replace(actual, report=dict(actual.report, valid_tokens=3)), ref)
        actual.report["history"][1]["valid_tokens"] = 0
        self.reject(actual, ref)

    def test_a_wrong_middle_loss_or_final_metric_fails_independently(self):
        actual, ref = train()
        for bad in (None, False, "0", float("nan"), float("inf"), torch.tensor([1.]), 20.):
            with self.subTest(bad=bad):
                self.reject(actual, ref, losses=(ref["losses"][0], bad, ref["losses"][2]))
                self.reject(actual, ref, validation=bad)
                self.reject(replace(actual, validation=bad), ref)
        actual.report["history"][1]["loss"] = float("inf")
        self.reject(actual, ref)

    def test_scalar_tolerance_is_relative_to_reference_and_accepts_exact_boundary(self):
        actual, ref = train((0, 0, 0))
        actual.validation, ref["validation"] = torch.tensor(17.), 16.
        self.assertEqual(check_training(actual, **ref, atol=0., rtol=.0625)["validation_difference"], 1.)
        self.reject(actual, ref, atol=0., rtol=.06)
        ref["validation"] = 17.
        for value in (True, -1., float("inf"), float("nan"), "0"):
            self.reject(actual, ref, atol=value)
            self.reject(actual, ref, rtol=value)

    def test_large_integer_tolerances_use_the_float_range_for_tensors(self):
        actual, ref = train()
        actual.model.gain.add_(1.)
        for name in ("atol", "rtol"):
            with self.subTest(name=name):
                summary = check_training(actual, **ref, **{name: 10**25})
                self.assertEqual(summary["max_state_difference"], 1.)
                with self.assertRaisesRegex(ValueError, "finite nonnegative"):
                    check_training(actual, **ref, **{name: 10**400})

    def test_same_object_and_separate_parameter_views_of_shared_storage_fail(self):
        actual, ref = train()
        self.reject(actual, ref, reference_model=actual.model)
        self.reject(actual, ref, reference_optimizer=actual.optimizer)
        self.reject(actual, ref, reference_scheduler=actual.scheduler)
        # A new Parameter object still aliases this weight. Keep the
        # reference optimizer correctly bound so only storage differs.
        with torch.no_grad():
            ref["reference_model"][0].weight.set_(actual.model[0].weight.detach())
        self.reject(actual, ref)

    def test_different_storage_wrappers_may_overlap_across_runs(self):
        actual, ref = train((0, 0, 0))
        backing = bytearray(32)
        torch.frombuffer(backing, dtype=torch.float32).fill_(.125)
        with torch.no_grad():
            for offset in (12, 16):
                # A 2x2 float32 tensor occupies 16 bytes. The two wrappers
                # either share the last element or meet at the boundary.
                for model, start in ((actual.model, 0), (ref["reference_model"], offset)):
                    view = torch.frombuffer(backing, dtype=torch.float32, count=4, offset=start)
                    model[0].weight.set_(view.reshape(2, 2))
                if offset == 12:
                    with self.assertRaisesRegex(ValueError, "share tensor storage"):
                        check_training(actual, **ref)
                else:
                    self.assertTrue(check_training(actual, **ref)["quality_ok"])

    def test_partial_weight_sharing_within_each_model_preserves_relative_offsets(self):
        actual, ref = train((0, 0, 0))

        def bind(model, offset):
            backing = bytearray(32)
            torch.frombuffer(backing, dtype=torch.float32).fill_(.125)
            with torch.no_grad():
                for layer, start in zip(model, (0, offset)):
                    view = torch.frombuffer(backing, dtype=torch.float32, count=4, offset=start)
                    layer.weight.set_(view.reshape(2, 2))

        bind(actual.model, 4)
        self.reject(actual, ref)
        bind(ref["reference_model"], 8)
        self.reject(actual, ref)
        bind(ref["reference_model"], 4)
        self.assertTrue(check_training(actual, **ref)["quality_ok"])

    def test_buffer_and_adam_moment_storage_must_be_independent_across_runs(self):
        actual, ref = train()
        model = ref["reference_model"]
        original = model.gain
        model.gain = actual.model.gain.detach()
        self.assertIsNot(model.gain, actual.model.gain)
        self.reject(actual, ref)
        model.gain = original
        source = actual.optimizer.state[actual.model[0].weight]["exp_avg"]
        state = ref["reference_optimizer"].state[model[0].weight]
        state["exp_avg"] = source.detach()
        self.assertIsNot(source, state["exp_avg"])
        self.reject(actual, ref)

    def test_equally_valued_distinct_parameters_must_preserve_internal_views(self):
        actual, ref = train((0, 0, 0))
        model = ref["reference_model"]
        self.assertIsNot(model[0].weight, model[1].weight)
        # Both layers start with the same constant weights. Changing storage
        # or strides leaves parameter names, values and group order untouched.
        with torch.no_grad():
            model[1].weight.set_(model[0].weight.detach())
            self.reject(actual, ref)
            actual.model[1].weight.set_(actual.model[0].weight.detach())
            self.assertTrue(check_training(actual, **ref)["quality_ok"])
            model[1].weight.set_(model[0].weight.detach().t())
            self.reject(actual, ref)
            backing = torch.full((3, 2), .125)
            model[0].weight.set_(backing[:2])
            model[1].weight.set_(backing[1:])
            self.reject(actual, ref)

    def test_trainability_and_weight_tying_are_part_of_model_identity(self):
        actual, ref = train((0, 0, 0))
        model = ref["reference_model"]
        model[0].weight.requires_grad_(False)
        self.reject(actual, ref)
        model[0].weight.requires_grad_(True)
        # Match keys, tensor values and optimizer groups. Only the extra
        # parameter's identity relative to an existing weight differs.
        actual.model[0].register_parameter("alias", actual.model[0].weight)
        model[0].register_parameter("alias", torch.nn.Parameter(model[0].weight.detach().clone()))
        self.reject(actual, ref)

    def test_optimizer_ownership_parameter_order_and_names_even_without_moments(self):
        actual, ref = train((0, 0, 0))
        optimizer = ref["reference_optimizer"]
        self.assertEqual(optimizer.state_dict()["state"], {})
        self.reject(actual, ref, reference_optimizer=optimizer_factory(model_factory()))
        self.reject(actual, ref, reference_optimizer=torch.optim.SGD(ref["reference_model"].parameters(), lr=.1))
        params = optimizer.param_groups[0]["params"]
        params.reverse()
        self.reject(actual, ref)
        params.reverse()
        layer = ref["reference_model"][0]
        weight = layer.weight
        del layer.weight
        layer.register_parameter("renamed", weight)
        self.reject(actual, ref)

    def test_float_weights_and_persistent_buffers_match_by_shape_dtype_and_value(self):
        actual, ref = train()
        model = ref["reference_model"]
        saved = model.gain
        for replacement in (saved.double(), saved.reshape(1), saved + 1.):
            model.gain = replacement
            self.reject(actual, ref)
        model.gain = saved
        with torch.no_grad():
            model[0].weight.add_(.1)
        self.reject(actual, ref)
        with torch.no_grad():
            model[0].weight.copy_(actual.model[0].weight)
        model.counter.add_(1)
        self.reject(actual, ref, atol=1.e6)

    def test_nonfinite_tensors_fail_even_if_both_sides_agree(self):
        actual, ref = train()
        for model in (actual.model, ref["reference_model"]):
            model.gain.fill_(float("inf"))
        self.reject(actual, ref)
        for model in (actual.model, ref["reference_model"]):
            model.gain.fill_(.5)
        for optimizer in (actual.optimizer, ref["reference_optimizer"]):
            next(iter(optimizer.state.values()))["exp_avg"].fill_(float("nan"))
        self.reject(actual, ref)

    def test_optimizer_metadata_and_update_counter_require_exact_agreement(self):
        actual, ref = train()
        group = ref["reference_optimizer"].param_groups[0]
        original = group["lr"]
        group["lr"] += 1.e-5
        self.reject(actual, ref, atol=10.)
        group["lr"] = original
        next(iter(actual.optimizer.state.values()))["step"].add_(1)
        self.reject(actual, ref, atol=10.)

    def test_scheduler_presence_and_state_are_checked(self):
        actual, ref = train()
        self.reject(actual, ref, reference_scheduler=None)
        self.reject(replace(actual, scheduler=None), ref)
        ref["reference_scheduler"].optimizer = actual.optimizer
        self.reject(actual, ref)
        ref["reference_scheduler"].optimizer = ref["reference_optimizer"]
        ref["reference_scheduler"].last_epoch += 1
        self.reject(actual, ref, atol=10.)

    def test_per_component_differences_are_absolute_and_reported_even_inside_tolerance(self):
        actual, ref = train()
        actual.report["history"][0]["loss"] = ref["losses"][0] - .001
        actual.validation = ref["validation"] + .002
        actual.model.gain.add_(.003)
        next(iter(actual.optimizer.state.values()))["exp_avg"].add_(.004)
        actual.scheduler._last_lr[0] += .005
        summary = check_training(actual, **ref, atol=.01, rtol=0.)
        for name, expected in (("max_loss_difference", .001), ("validation_difference", .002),
                               ("max_state_difference", .003), ("max_optimizer_difference", .004),
                               ("max_scheduler_difference", .005)):
            self.assertAlmostEqual(summary[name], expected, places=6)
