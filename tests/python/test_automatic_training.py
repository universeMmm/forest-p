"""Ordinary optimizer steps drive dispatch without an explicit policy context."""

import asyncio
from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks._test_support import torch
import forest_p

if torch is not None:
    from forest_p import _automatic_training as automatic, _drift, _orchestration, _torch_ops


class ClockEvent:
    def __init__(self, clock_ms, ready):
        self.ms = clock_ms
        self.query = ready

    def elapsed_time(self, end):
        if not self.query() or not end.query():
            raise AssertionError("Elapsed time read before device events completed")
        return end.ms - self.ms


@unittest.skipUnless(torch is not None, "requires PyTorch")
class AutomaticTrainingTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("mps:0")
        self.tensor = SimpleNamespace(device=self.device, shape=(4, 8), dtype=torch.float32,
                                      requires_grad=True)
        self.weight = torch.nn.Parameter(torch.ones(8))
        self.optimizer = torch.optim.SGD([self.weight], lr=.01)
        self.clock = 0.
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(automatic, "perf_counter", side_effect=lambda: self.clock))
        self.stack.enter_context(patch.object(_orchestration, "perf_counter", side_effect=lambda: self.clock))
        self.sync = self.stack.enter_context(patch.object(_orchestration, "_synchronize"))
        self.events_ready = True
        self.events = self.stack.enter_context(patch.object(
            _drift, "_record", side_effect=lambda _: ClockEvent(1000 * self.clock, lambda: self.events_ready)))
        token = automatic._window.set(None)
        self.addCleanup(automatic._window.reset, token)

    def simulate_gpu(self):
        self.stack.enter_context(patch.object(automatic, "_device", return_value=self.device))

    def route(self, weight=None):
        return _torch_ops._route("residual_rms_norm", self.tensor, self.weight if weight is None else weight)

    def update(self, optimizer=None, weight=None):
        fused = self.route(weight)
        self.clock += .03 if fused else .01
        (self.optimizer if optimizer is None else optimizer).step()
        return fused

    def sequence_update(self, shape, costs, dtype=None, weight=None):
        """Run one ordinary optimizer update at deterministic per-route costs."""
        self.tensor.shape = shape
        self.tensor.dtype = torch.float32 if dtype is None else dtype
        choices = []
        for name, fused_seconds, native_seconds in costs:
            fused = _torch_ops._route(name, self.tensor, self.weight if weight is None else weight)
            self.clock += fused_seconds if fused else native_seconds
            choices.append(fused)
        self.optimizer.step()
        return choices

    def steps(self, optimizer=None):
        report = forest_p.training_report(self.optimizer if optimizer is None else optimizer)
        return sum(w["steps"] for w in report["workloads"])

    def test_optimizer_learns_through_public_operator_and_preserves_updates(self):
        self.simulate_gpu()
        x = torch.ones(4, 8)
        op = "residual_rms_norm"
        route = _torch_ops._route
        def device_route(name, tensor, parameter=None, *details):
            return route(name, self.tensor, parameter, *details)
        def kernel(x, residual, weight, eps):
            self.clock += .02
            summed = x + residual
            return torch.nn.functional.rms_norm(summed, (8,), weight, eps), summed, None

        with patch.object(_torch_ops, "EXTENSION_LOADED", True), \
             patch.object(_torch_ops, "_supports_inputs", return_value=True), \
             patch.object(_torch_ops, "_route", side_effect=device_route), \
             patch.object(torch.ops.forest_p, op, create=True) as extension:
            extension.default.side_effect = kernel
            for i in range(24):
                self.optimizer.zero_grad(set_to_none=True)
                value, _ = forest_p.residual_rms_norm(x, x, self.weight)
                value.mean().backward()
                self.clock += .01
                self.optimizer.step()
                if i == 20:
                    fused_calls = extension.default.call_count
            self.assertGreater(fused_calls, 0)
            self.assertEqual(extension.default.call_count, fused_calls)
        workload, = forest_p.training_report(self.optimizer)["workloads"]
        self.assertEqual(workload["selected"][op], "native")
        self.assertTrue(torch.all(self.weight < 1))

    def test_cpu_and_unused_optimizer_do_not_sample(self):
        x = torch.ones(2, 8)
        for _ in range(4):
            self.optimizer.zero_grad(set_to_none=True)
            result, _ = forest_p.residual_rms_norm(x, x, self.weight)
            result.sum().backward()
            self.optimizer.step()
        self.assertEqual(self.steps(), 0)
        self.sync.assert_not_called()

    def test_input_shapes_learn_independent_choices_without_labels(self):
        self.simulate_gpu()
        for i in range(55):
            narrow = i % 2 == 0
            self.tensor.shape = (4, 8) if narrow else (8, 8)
            fused = self.route()
            self.clock += .03 if fused == narrow else .01
            self.optimizer.step()
        reports = forest_p.training_report(self.optimizer)["workloads"]
        choices = {r["workload"]: r["selected"]["residual_rms_norm"] for r in reports}
        self.assertEqual(len(choices), 2)
        self.assertEqual({v for k, v in choices.items() if "(4, 8)" in k}, {"native"})
        self.assertEqual({v for k, v in choices.items() if "(8, 8)" in k}, {"fused"})

    def test_first_use_screen_needs_two_matching_pair_orders(self):
        self.simulate_gpu()
        shape = (16, 64, 256)
        name = "residual_rms_norm"
        for _ in range(24):
            self.sequence_update(shape, [(name, .01, .012)])
        workload, = forest_p.training_report(self.optimizer)["workloads"]
        decision, = workload["decisions"]
        self.assertEqual((workload["challenger_steps"], decision["stop_reason"]),
                         (2, "confirmed_slow_first_use"))
        self.assertEqual(decision["valid_pairs"], 1)
        self.assertTrue(decision["first_use_pair"]["comparable"])

    def test_screen_records_first_use_without_any_extra_device_fence(self):
        self.simulate_gpu()
        shape, costs = (16, 64, 256), [("gelu_mlp", .01, .012)]
        self.sequence_update(shape, costs)  # discover optimizer
        self.sequence_update(shape, costs)  # discover workload
        for i in range(4):
            self.sequence_update(shape, costs)
            self.assertEqual(self.sync.call_count, max(i - 1, 0) * 2)
        workload, = forest_p.training_report(self.optimizer)["workloads"]
        decision, = workload["decisions"]
        self.assertEqual((self.events.call_count, workload["measured_steps"]), (4, 2))
        self.assertIsNone(decision["warm_device_pair"])
        self.assertAlmostEqual(decision["pairs"][0]["incumbent_ms"], 10.)
        self.assertAlmostEqual(decision["pairs"][0]["challenger_ms"], 12.)

    def test_unready_first_use_events_fall_back_without_waiting_or_extra_fences(self):
        self.simulate_gpu()
        self.events_ready = False
        for _ in range(8):
            self.sequence_update((16, 64, 256), [("gelu_mlp", .01, .012)])
        workload, = forest_p.training_report(self.optimizer)["workloads"]
        d, = workload["decisions"]
        self.assertEqual((d["stop_reason"], d["first_use_pair"], d["warm_device_pair"]),
                         ("wins_unreachable", None, None))
        self.assertEqual((workload["challenger_steps"], self.sync.call_count), (3, 8))

    def test_broken_marker_uses_warmed_wall_clock_and_stops_recording(self):
        self.simulate_gpu()
        self.events.side_effect = RuntimeError("no timing-capable event")
        for _ in range(8):
            self.sequence_update((16, 64, 256), [("gelu_mlp", .01, .012)])
        workload, = forest_p.training_report(self.optimizer)["workloads"]
        d, = workload["decisions"]
        self.assertEqual((d["stop_reason"], d["valid_pairs"], self.sync.call_count),
                         ("wins_unreachable", 2, 8))
        self.assertEqual(self.events.call_count, 1)

    def test_screen_compares_ratios_within_each_clock_and_checks_shared_control(self):
        cases = (
            (1.50, 1.25, None, "large_loss"),
            (1.07, 1.06, None, "consistent_ratio"),
            (1.50, 1.07, None, None),
            (1.50, 1.07, 10.1, "shared_incumbent"),
            (1.50, 1.07, 12., None),  # baseline is no longer representative
            (1.50, 1.01, 10., None),  # cold compile is insufficient
            (.80, 1.07, 10., None),  # device order disagrees
            (1.50, .90, 10., None),  # warmed training prefers the candidate
        )
        calls = {"gelu_mlp": 1}
        for gpu_ratio, wall_ratio, reference_ms, basis in cases:
            with self.subTest(gpu=gpu_ratio, wall=wall_ratio, reference=reference_ms):
                trial = _orchestration._Trial("gelu_mlp", True, "initial")
                if reference_ms is not None:
                    trial.shared_control = dict(operator="other", epoch=1, incumbent_ms=reference_ms)
                trial.screen_events = [(ClockEvent(0, lambda: True), ClockEvent(d, lambda: True))
                                       for d in (3 * gpu_ratio, 3)]
                for seconds in (None, None, .010, .010 * wall_ratio):
                    reason = trial.finish(calls, seconds)
                self.assertEqual(reason, "confirmed_slow_first_use" if basis else None)
                self.assertEqual(trial.screen_basis, basis)
                self.assertAlmostEqual(trial.ratios[0], wall_ratio)

    def test_control_expires_and_cannot_cross_operator_configuration_changes(self):
        workload = automatic._AutomaticWorkload()
        trial = _orchestration._Trial("other", True, "initial", position=2, screen_events=[])
        workload.observe_trial(trial, .010, 1)
        same = _orchestration._Trial("other", True, "initial", position=2, screen_events=[])
        workload.observe_trial(same, .010, 2)
        self.assertIsNone(same.shared_control)
        challenger = _orchestration._Trial("gelu_mlp", True, "initial", position=2, screen_events=[])
        workload.observe_trial(challenger, .012, 3)
        self.assertEqual(challenger.shared_control["epoch"], 2)
        challenger.position = 3
        workload.observe_trial(challenger, .013, 35)
        self.assertIsNone(challenger.shared_control)
        workload.invalidate_monitor()
        self.assertIsNone(workload.incumbent_control)

    def test_second_operator_reuses_an_incumbent_control_from_the_first(self):
        self.simulate_gpu()
        shape = (16, 64, 256)
        cold_mlp = True
        for _ in range(12):
            native_mlp = .020 if cold_mlp else .0057
            _, fused = self.sequence_update(shape, [("residual_rms_norm", .005, .010),
                                                     ("gelu_mlp", .005, native_mlp)])
            if not fused:
                cold_mlp = False
        w, = forest_p.training_report(self.optimizer)["workloads"]
        first, second = w["decisions"]
        self.assertEqual(first["screen_basis"], "large_loss")
        # A cold spike interrupts ratio agreement; the 7% warmed wall loss
        # is also present against the first operator's independent control.
        self.assertEqual(second["screen_basis"], "shared_incumbent")
        self.assertEqual(second["shared_control"]["operator"], "residual_rms_norm")
        self.assertAlmostEqual(second["shared_control"]["incumbent_ms"], 10.)

    def test_attention_family_preserves_kernel_gradient_and_call_context(self):
        from forest_p import _mps_attention
        self.simulate_gpu()
        def update(length, *, heads=4, grad=True):
            qkv = SimpleNamespace(device=self.device, shape=(16, length, 3, heads, 64),
                                  dtype=torch.float32, requires_grad=grad)
            choice = _torch_ops._route("packed_causal_attention", qkv)
            self.clock += .01 if choice else .02
            self.sequence_update((16, length, 256), [("gelu_mlp", .01, .02)])
        # Use the common short kernel at 32..112. 128 has a different grid.
        with patch.object(_mps_attention, "_short_tile", side_effect=lambda n: 16 if n < 128 else 32, create=True):
            for _ in range(26):
                update(64)
            for _ in range(5):
                for length, kw in ((64, {}), (80, {}), (64, {}), (96, {"heads": 8}),
                                   (64, {}), (112, {"grad": False}), (64, {}), (128, {})):
                    update(length, **kw)
        anchor, near, heads, grad, legacy = forest_p.training_report(self.optimizer)["workloads"]
        self.assertEqual(near["challenger_steps"], 0)
        self.assertEqual({d["operator"] for d in near["decisions"] if d["reason"] == "neighbor"},
                         {"packed_causal_attention", "gelu_mlp"})
        for diff in (heads, grad, legacy):
            self.assertFalse(any(d["reason"] == "neighbor" for d in diff["decisions"]))

    def test_device_screen_never_overrules_warmed_wall_clock(self):
        self.simulate_gpu()
        # Cold GPU timing reports a costly challenger. Warmed full training favors it.
        gpu_times = iter((0., 20., 20., 30.))
        self.events.side_effect = lambda _: ClockEvent(next(gpu_times), lambda: True)
        for _ in range(12):
            self.sequence_update((16, 64, 256), [("gelu_mlp", .015, .01)])
        workload, = forest_p.training_report(self.optimizer)["workloads"]
        d, = workload["decisions"]
        self.assertEqual((d["selected"], d["stop_reason"], d["valid_pairs"]), ("native", "pair_budget", 4))
        self.assertEqual(d["first_use_pair"]["challenger_ms"], 20.)

    def test_expensive_first_use_cannot_hide_a_faster_warmed_candidate(self):
        self.simulate_gpu()
        shape = (16, 64, 256)
        name = "gelu_mlp"
        visits = 0
        for _ in range(24):
            selected, = self.sequence_update(shape, [(name, .01, .2 if visits == 0 else .008)])
            visits += int(not selected)
        workload, = forest_p.training_report(self.optimizer)["workloads"]
        decision, = workload["decisions"]
        self.assertEqual((decision["selected"], decision["valid_pairs"]), ("native", 4))
        self.assertLess(max(decision["challenger_over_incumbent"]), 1)
        self.assertGreater(decision["first_use_pair"]["challenger_ms"], 100)

    def test_marginal_neighbor_holds_only_until_its_local_deadline(self):
        self.simulate_gpu()
        name = "residual_rms_norm"
        source, target = (16, 64, 256), (16, 80, 256)
        local = [(name, .01, .01015)]
        for _ in range(24):
            self.sequence_update(source, local)
        for _ in range(55):
            self.sequence_update(source, local)
            self.sequence_update(target, [(name, .02, .01)])
        _, receiver = forest_p.training_report(self.optimizer)["workloads"]
        hold, verified = receiver["decisions"]
        self.assertTrue(hold["marginal"] and hold["hold_only"])
        self.assertEqual((hold["selected"], hold["revisit_after_steps"]), ("fused", 32))
        self.assertEqual((verified["reason"], verified["selected"]), ("neighbor_check", "native"))
        self.assertLessEqual(verified["step"], hold["step"] + 32 + 10)

    def test_changed_gradient_signature_interrupts_and_relearns_the_race(self):
        self.simulate_gpu()
        name = "gelu_mlp"
        shape = (16, 64, 256)
        for _ in range(3):
            self.sequence_update(shape, [(name, .01, .03)])
        self.tensor.requires_grad = False
        for _ in range(16):
            self.sequence_update(shape, [(name, .03, .01)])
        workload, = forest_p.training_report(self.optimizer)["workloads"]
        decision, = workload["decisions"]
        self.assertEqual(decision["selected"], "native")
        self.assertLessEqual(decision["step"], 3 + 10)
        self.assertTrue(all(r < 1 for r in decision["challenger_over_incumbent"]))

    def test_incumbent_retained_after_a_signature_change_gets_a_prompt_second_check(self):
        self.simulate_gpu()
        name = "gelu_mlp"
        shape = (16, 64, 256)
        for _ in range(30):
            self.sequence_update(shape, [(name, .01, .02)])
        self.tensor.requires_grad = False
        for _ in range(12):
            self.sequence_update(shape, [(name, .01, .02)])
        workload, = forest_p.training_report(self.optimizer)["workloads"]
        first = workload["decisions"][-1]
        self.assertEqual((first["reason"], first["first_use_pair"]), ("structure", None))
        self.assertEqual((first["revisit_after_steps"], first["monitored_revisit_after_steps"]), (16, 16))
        for _ in range(27):
            self.sequence_update(shape, [(name, .02, .01)])
        workload, = forest_p.training_report(self.optimizer)["workloads"]
        check = workload["decisions"][-1]
        self.assertEqual((check["reason"], check["selected"]), ("periodic", "native"))
        # Both routes were already warm on this exact signature.
        self.assertEqual(check["step"] - first["step"], 16 + 8)

    def test_sparse_nearby_length_reuses_measurement_and_relearns_in_a_burst(self):
        self.simulate_gpu()
        name = "residual_rms_norm"
        common, sparse = (16, 64, 256), (16, 80, 256)
        fused_wins = [(name, .01, .03)]
        native_wins = [(name, .03, .01)]
        for _ in range(40):
            self.sequence_update(common, fused_wins)
        for _ in range(8):
            for _ in range(3):
                self.sequence_update(common, fused_wins)
            self.assertEqual(self.sequence_update(sparse, fused_wins), [True])
        donor, receiver = forest_p.training_report(self.optimizer)["workloads"]
        self.assertGreater(donor["decisions"][0]["valid_pairs"], 0)
        prior, = receiver["decisions"]
        self.assertEqual((prior["reason"], prior["source_length"], prior["valid_pairs"]),
                         ("neighbor", common[1], 0))
        self.assertEqual(receiver["measured_steps"], 0)

        # The sparse shape now dominates training and its fastest route reverses.
        for _ in range(28):
            self.sequence_update(sparse, native_wins)
        donor, receiver = forest_p.training_report(self.optimizer)["workloads"]
        self.assertEqual(donor["selected"][name], "fused")
        self.assertEqual(receiver["selected"][name], "native")
        self.assertEqual(receiver["decisions"][-1]["reason"], "neighbor_check")
        self.assertGreaterEqual(receiver["decisions"][-1]["valid_pairs"], 3)

    def test_interleaved_neighbor_eventually_checks_its_own_challenger_without_events(self):
        self.simulate_gpu()
        self.events_ready = False
        name = "residual_rms_norm"
        common, sparse = (16, 64, 256), (16, 80, 256)
        fused_wins = [(name, .01, .03)]
        native_wins = [(name, .03, .01)]
        for _ in range(40):
            self.sequence_update(common, fused_wins)
        for _ in range(90):
            self.sequence_update(common, fused_wins)
            self.sequence_update(common, fused_wins)
            self.sequence_update(sparse, native_wins)
        donor, receiver = forest_p.training_report(self.optimizer)["workloads"]
        prior, confirmation = receiver["decisions"]
        self.assertEqual((prior["reason"], prior["valid_pairs"]), ("neighbor", 0))
        self.assertEqual((confirmation["reason"], confirmation["selected"]), ("neighbor_check", "native"))
        self.assertGreaterEqual(confirmation["valid_pairs"], 3)
        self.assertEqual(donor["selected"][name], "fused")

    def test_sparse_shape_without_decisive_neighbor_still_gets_a_local_trial(self):
        self.simulate_gpu()
        name = "residual_rms_norm"
        common, sparse = (16, 64, 256), (16, 80, 256)
        tied = [(name, .01, .01)]
        native_wins = [(name, .03, .01)]
        for _ in range(40):
            self.sequence_update(common, tied)
        for visit in range(1, 48):
            for _ in range(4):
                self.sequence_update(common, tied)
            self.sequence_update(sparse, native_wins)
            if visit == 12:
                _, rare = forest_p.training_report(self.optimizer)["workloads"]
                self.assertEqual((rare["measured_steps"], rare["decisions"]), (0, []))
        _, rare = forest_p.training_report(self.optimizer)["workloads"]
        decision, = rare["decisions"]
        self.assertEqual(decision["selected"], "native")
        self.assertGreaterEqual(decision["valid_pairs"], 3)

    def test_moderate_incumbent_evidence_expires_on_local_visits(self):
        self.simulate_gpu()
        self.events_ready = False
        name = "gelu_mlp"
        common, sparse = (16, 64, 256), (16, 48, 256)
        for _ in range(30):
            self.sequence_update(common, [(name, .01, .0103)])
        choices = []
        for _ in range(65):
            self.sequence_update(common, [(name, .01, .0103)])
            choices.extend(self.sequence_update(sparse, [(name, .03, .01)]))
        _, receiver = forest_p.training_report(self.optimizer)["workloads"]
        prior, check = receiver["decisions"]
        self.assertTrue(prior["hold_only"])
        self.assertEqual((prior["previous"], prior["selected"], prior["valid_pairs"]), ("fused", "fused", 0))
        self.assertEqual(prior["revisit_after_steps"], 48)
        first_probe = choices.index(False) + 1
        self.assertEqual(first_probe, prior["step"] + prior["revisit_after_steps"] + 1)
        self.assertEqual((check["reason"], check["selected"]), ("neighbor_check", "native"))

    def test_moderate_evidence_never_changes_a_route_or_resolves_donor_disagreement(self):
        self.simulate_gpu()
        name = "gelu_mlp"
        short, long, between = [(16, s, 256) for s in (32, 112, 56)]
        # The long shape first switches locally, then confirms a modest 3%
        # native advantage. Its latest measurement may only hold a route.
        for _ in range(20):
            self.sequence_update(long, [(name, .03, .01)])
        for _ in range(160):
            self.sequence_update(long, [(name, .0103, .01)])
        self.assertTrue(self.sequence_update(between, [(name, .03, .01)])[0])
        _, target = forest_p.training_report(self.optimizer)["workloads"]
        self.assertEqual(target["decisions"], [])
        for _ in range(20):
            self.sequence_update(short, [(name, .01, .03)])
        # A stronger source now supports the receiver's default, but the
        # other local measurement disagrees and still has to be respected.
        self.sequence_update(between, [(name, .03, .01)])
        _, target, _ = forest_p.training_report(self.optimizer)["workloads"]
        self.assertEqual(target["decisions"], [])

    def test_changing_call_counts_reopens_inherited_choice_for_sparse_length(self):
        self.simulate_gpu()
        name = "residual_rms_norm"
        common, sparse = (16, 64, 256), (16, 80, 256)
        fused_wins = [(name, .01, .03)]
        doubled_native_wins = [(name, .03, .01)] * 2
        for _ in range(40):
            self.sequence_update(common, fused_wins)
        for _ in range(5):
            self.sequence_update(common, fused_wins)
            self.sequence_update(sparse, fused_wins)
        _, prior = forest_p.training_report(self.optimizer)["workloads"]
        self.assertEqual([d["reason"] for d in prior["decisions"]], ["neighbor"])
        for _ in range(16):
            self.sequence_update(common, fused_wins)
            self.sequence_update(sparse, doubled_native_wins)
        _, updated = forest_p.training_report(self.optimizer)["workloads"]
        self.assertEqual(updated["selected"][name], "native")
        self.assertGreaterEqual(updated["decisions"][-1]["valid_pairs"], 3)

    def test_reuse_requires_matching_call_structure_precision_and_kernel(self):
        self.simulate_gpu()
        name = "gelu_mlp"
        measured = [(name, .03, .01)]
        donor_shape = (16, 112, 256)
        for _ in range(40):
            self.sequence_update(donor_shape, measured)
        for shape, costs, dtype in (
            ((16, 128, 256), measured, torch.float32),  # M5's separate 2048-row backward
            ((8, 96, 256), measured, torch.float32),
            ((16, 96, 512), measured, torch.float32),
            ((16, 96, 256), measured, torch.bfloat16),
            ((16, 80, 256), measured * 2, torch.float32),
            ((16, 32, 256), measured, torch.float32),
        ):
            with self.subTest(shape=shape, calls=len(costs), dtype=dtype):
                for _ in range(8):
                    self.sequence_update(donor_shape, measured)
                    self.sequence_update(shape, costs, dtype)
                report = forest_p.training_report(self.optimizer)["workloads"]
                target = next(w for w in report if w["workload"] == f"{name} {shape} {dtype}")
                self.assertFalse(any(d["reason"] == "neighbor" for d in target["decisions"]))

    def test_reuse_requires_matching_gradient_work_and_optimizer_parameter(self):
        self.simulate_gpu()
        name = "residual_rms_norm"
        costs = [(name, .03, .01)]
        other_weight = torch.nn.Parameter(torch.ones_like(self.weight))
        self.optimizer.add_param_group({"params": [other_weight]})
        donor = (16, 64, 256)
        for _ in range(40):
            self.sequence_update(donor, costs)
        for length, grad, weight in ((72, False, self.weight), (80, True, other_weight)):
            for _ in range(8):
                self.tensor.requires_grad = True
                self.sequence_update(donor, costs)
                self.tensor.requires_grad = grad
                self.sequence_update((16, length, 256), costs, weight=weight)
            reports = forest_p.training_report(self.optimizer)["workloads"]
            target = next(w for w in reports if f"(16, {length}, 256)" in w["workload"])
            self.assertFalse(any(d["reason"] == "neighbor" for d in target["decisions"]))

    def test_neighbor_evidence_checks_both_mlp_weights_and_their_gradients(self):
        self.simulate_gpu()
        name = "gelu_mlp"
        down = torch.nn.Parameter(torch.ones(8))
        other_down = torch.nn.Parameter(torch.ones(8))
        self.optimizer.add_param_group({"params": [down, other_down]})

        def update(length, right):
            self.tensor.shape = (16, length, 256)
            fused = _torch_ops._route(name, self.tensor, self.weight, self.weight, right)
            self.clock += .01 if fused else .03
            self.optimizer.step()

        for _ in range(30):
            update(64, down)
        for _ in range(6):
            update(64, down)
            update(96, other_down)
            down.requires_grad_(False)
            update(80, down)
            down.requires_grad_(True)
            update(48, down)
        donor, other_layer, partial_grad, matching = forest_p.training_report(self.optimizer)["workloads"]
        self.assertEqual(donor["challenger_steps"], 2)
        self.assertTrue(all(d["reason"] == "initial" for d in other_layer["decisions"]))
        self.assertTrue(all(d["reason"] == "initial" for d in partial_grad["decisions"]))
        self.assertEqual(matching["decisions"][0]["reason"], "neighbor")
        self.assertEqual(matching["challenger_steps"], 0)

    def test_norm_evidence_ignores_fresh_residual_identity_and_checks_its_gradient(self):
        self.simulate_gpu()
        name = "residual_rms_norm"

        def update(length, residual_grad):
            self.tensor.shape = (16, length, 256)
            residual = torch.ones(8, requires_grad=residual_grad)
            fused = _torch_ops._route(name, self.tensor, self.weight, residual, self.weight)
            self.clock += .01 if fused else .03
            self.optimizer.step()

        for _ in range(30):
            update(64, True)
        for _ in range(6):
            update(64, True)
            update(72, False)
            update(80, True)
        _, partial_grad, matching = forest_p.training_report(self.optimizer)["workloads"]
        self.assertTrue(all(d["reason"] == "initial" for d in partial_grad["decisions"]))
        self.assertEqual(matching["decisions"][0]["reason"], "neighbor")

    def test_borrowed_and_contradictory_measurements_cannot_seed_another_length(self):
        self.simulate_gpu()
        name = "residual_rms_norm"
        fused_wins = [(name, .01, .03)]
        native_wins = [(name, .03, .01)]
        short, bridge, long = [(16, s, 256) for s in (32, 64, 112)]
        for _ in range(35):
            self.sequence_update(short, fused_wins)
        for _ in range(8):
            self.sequence_update(short, fused_wins)
            self.sequence_update(bridge, fused_wins)
            self.sequence_update(long, native_wins)
        _, middle, distant = forest_p.training_report(self.optimizer)["workloads"]
        self.assertEqual([d["reason"] for d in middle["decisions"]], ["neighbor"])
        self.assertEqual(distant["decisions"], [])  # Outside 2x the only measured source.
        for _ in range(18):
            self.sequence_update(long, native_wins)
        for _ in range(6):
            self.sequence_update(short, fused_wins)
            self.sequence_update((16, 56, 256), native_wins)
        left, _, right, between = forest_p.training_report(self.optimizer)["workloads"]
        self.assertEqual(left["selected"][name], "fused")
        self.assertEqual(right["selected"][name], "native")
        self.assertEqual(between["decisions"], [])  # Both measured sources qualify and disagree.

    def test_unfinished_device_events_do_not_block_periodic_retuning(self):
        self.simulate_gpu()
        self.events_ready = False
        for i in range(320):
            fused = self.route()
            self.clock += .01 if fused == (i < 40) else .03
            self.optimizer.step()
        workload, = forest_p.training_report(self.optimizer)["workloads"]
        self.assertTrue(workload["drift"]["available"])
        self.assertEqual(workload["drift"]["windows"], 0)
        self.assertEqual(workload["selected"]["residual_rms_norm"], "native")

    def test_stable_monitor_defers_slow_challenger_but_finds_silent_improvement(self):
        self.simulate_gpu()
        native_steps = 0
        native_after_change = 0
        for i in range(1060):
            fused = self.route()
            native_steps += int(not fused)
            native_after_change += int(i >= 400 and not fused)
            # A cold first challenger sample should not hide its steady win.
            self.clock += .01 if fused else (.02 if i < 400 or native_after_change == 1 else .005)
            self.optimizer.step()
            if i == 383:
                first, = forest_p.training_report(self.optimizer)["workloads"][0]["decisions"]
                self.assertEqual(native_steps, 3)  # one warmup and two opposing pairs
                self.assertEqual(first["revisit_after_steps"], 256)
                self.assertEqual(first["monitored_revisit_after_steps"], 1024)
        workload, = forest_p.training_report(self.optimizer)["workloads"]
        first, second = workload["decisions"]
        self.assertEqual(second["reason"], "recheck_inconclusive")
        self.assertEqual(len(second["confirmation_pairs"]), 2)
        self.assertEqual(second["valid_pairs"], 4)
        self.assertEqual(second["selected"], "native")
        self.assertEqual(workload["drift"]["alarms"], [])
        self.assertEqual(second["step"] - first["step"], 1024 + 4 + 10)

    def test_two_stable_operators_each_confirm_with_two_opposing_pairs(self):
        self.simulate_gpu()
        visits = [[], []]
        for i in range(1070):
            a = self.route()
            b = _torch_ops._route("gelu_mlp", self.tensor, self.weight)
            if not a:
                visits[0].append(i)
            if not b:
                visits[1].append(i)
            self.clock += .01 + (.003 if not a else 0) + (.002 if not b else 0)
            self.optimizer.step()
        workload, = forest_p.training_report(self.optimizer)["workloads"]
        confirmations = [d for d in workload["decisions"] if d["reason"] == "stable_recheck"]
        self.assertEqual({d["operator"] for d in confirmations}, {"residual_rms_norm", "gelu_mlp"})
        for d in confirmations:
            self.assertEqual((d["stop_reason"], d["valid_pairs"], d["selected"]),
                             ("stable_confirmed", 2, "fused"))
        for steps in visits:
            first, second = [s for s in steps if s >= 1000]
            self.assertEqual(second, first + 1)  # incumbent/challenger then challenger/incumbent

    def test_stale_events_end_a_deferral_and_small_gaps_get_regular_reviews(self):
        self.simulate_gpu()
        for i in range(385):
            self.events_ready = i < 315
            fused = self.route()
            self.clock += .01 if fused else .02
            self.optimizer.step()
        first, second = forest_p.training_report(self.optimizer)["workloads"][0]["decisions"]
        self.assertEqual(first["monitored_revisit_after_steps"], 1024)
        self.assertEqual(second["reason"], "monitor_stale")
        self.assertIsNone(second["confirmation_pairs"])
        self.assertLess(315, second["step"])
        self.assertLess(second["step"], 355)

        self.tensor.shape = (8, 8)
        self.events_ready = True
        for _ in range(385):
            fused = self.route()
            self.clock += .01 if fused else .0103
            self.optimizer.step()
        _, wide = forest_p.training_report(self.optimizer)["workloads"]
        first, second = wide["decisions"]
        self.assertEqual(first["monitored_revisit_after_steps"], first["revisit_after_steps"])
        self.assertEqual(second["step"] - first["step"], 256 + 6)

    def test_marginal_review_preserves_other_evidence_until_call_signature_changes(self):
        self.simulate_gpu()
        for i in range(340):
            a = self.route()  # A 3% loss merits another comparison at 256.
            b = _torch_ops._route("gelu_mlp", self.tensor, self.weight)
            if i >= 310:
                _torch_ops._route("gelu_mlp", self.tensor, self.weight)
            self.clock += .02 + (0 if a else .0006) + (0 if b else (.003 if i < 310 else -.003))
            self.optimizer.step()
            if i == 309:
                workload, = forest_p.training_report(self.optimizer)["workloads"]
                ops = [d["operator"] for d in workload["decisions"]]
                self.assertEqual(ops.count("residual_rms_norm"), 2)
                self.assertEqual(ops.count("gelu_mlp"), 1)
        workload, = forest_p.training_report(self.optimizer)["workloads"]
        self.assertEqual(workload["selected"]["gelu_mlp"], "native")

    def test_consecutive_slow_event_windows_reopen_a_stable_choice(self):
        self.simulate_gpu()
        for i in range(96):
            fused = self.route()
            self.clock += .01 if fused == (i < 40) else .03
            self.optimizer.step()
        workload, = forest_p.training_report(self.optimizer)["workloads"]
        alarm, = workload["drift"]["alarms"]
        self.assertGreater(alarm["step"], 40)
        self.assertLess(alarm["step"], 80)
        self.assertEqual(workload["selected"]["residual_rms_norm"], "native")
        self.assertEqual(workload["decisions"][-1]["reason"], "drift")
        self.assertLess(workload["decisions"][-1]["step"], 96)
        self.assertLess(self.events.call_count, 20)
        self.assertEqual(self.sync.call_count, 2 * workload["measured_steps"])

    def test_no_grad_and_explicit_scope_leave_automatic_samples_untouched(self):
        self.simulate_gpu()
        for _ in range(3):
            self.update()
        before = self.steps()
        with torch.no_grad():
            for _ in range(3):
                x = torch.ones(4, 8)
                output, _ = forest_p.residual_rms_norm(x, x, self.weight)
                self.assertFalse(output.requires_grad)
        self.optimizer.step()
        self.assertEqual(self.steps(), before)
        explicit = forest_p.TrainingOrchestrator(self.device)
        with explicit.step():
            self.update()
        self.assertEqual(explicit.report()["workloads"][0]["steps"], 1)
        self.assertEqual(self.steps(), before)
        for _ in range(3):
            self.update()
        self.assertGreater(self.steps(), before)

    def test_changing_optimizer_and_failed_update_discard_partial_window(self):
        self.simulate_gpu()
        for _ in range(3):
            self.update()
        before = self.steps()
        second_weight = torch.nn.Parameter(torch.ones(8))
        second = torch.optim.SGD([second_weight], lr=.01)
        for _ in range(3):
            self.update(second, second_weight)
        self.assertGreater(self.steps(second), 0)
        self.assertEqual(self.steps(), before)
        self.update()
        before = self.steps()

        def failed_closure():
            raise RuntimeError("optimizer update failed")
        self.route()
        with self.assertRaisesRegex(RuntimeError, "update failed"):
            self.optimizer.step(failed_closure)
        self.assertEqual(self.steps(), before)
        self.optimizer.step()
        self.assertEqual(self.steps(), before)
        for _ in range(3):
            self.update()
        self.assertGreater(self.steps(), before)

    def test_copied_async_context_does_not_close_parent_optimizer_window(self):
        self.simulate_gpu()
        other_weight = torch.nn.Parameter(torch.ones(8))
        other_optimizer = torch.optim.SGD([other_weight], lr=.01)

        async def other_task():
            self.update(other_optimizer, other_weight)

        async def run():
            for _ in range(3):
                self.update()
            before = self.steps()
            self.route()
            await asyncio.create_task(other_task())
            self.clock += .01
            self.optimizer.step()
            self.assertEqual(self.steps(), before + 1)

        asyncio.run(run())

    def test_compiled_forward_observes_changes_on_cache_hits(self):
        if _torch_ops.prefer_fused is _torch_ops._legacy_preference:
            self.skipTest("PyTorch lacks guards for compiled context variable reads")
        self.simulate_gpu()
        tensor, weight = self.tensor, self.weight
        def forward(x):
            if _torch_ops._route("residual_rms_norm", tensor, weight):
                return x + 1
            return x - 1

        compiled = torch.compile(forward, backend="eager", fullgraph=True)
        x = torch.zeros(())
        for _ in range(20):
            value = compiled(x).item()
            self.clock += .03 if value == 1 else .01
            self.optimizer.step()
        workload, = forest_p.training_report(self.optimizer)["workloads"]
        self.assertEqual(workload["selected"]["residual_rms_norm"], "native")
        self.assertEqual(value, -1)
