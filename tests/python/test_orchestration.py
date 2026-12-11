"""Training-step feedback is exercised with a virtual device clock, without a GPU."""

from contextlib import ExitStack
from pathlib import Path
from shutil import copytree
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

import forest_p
from forest_p import _orchestration
from benchmarks._test_support import torch


class OptionalImportTests(unittest.TestCase):
    def test_orchestrator_can_be_imported_without_torch(self):
        program = """
import sys
sys.path.insert(0, sys.argv[1])
from forest_p import TrainingOrchestrator, environment
assert callable(TrainingOrchestrator)
assert not environment['pytorch']['available']
assert 'torch' not in sys.modules
"""
        with TemporaryDirectory() as isolated:
            copytree(Path(forest_p.__file__).resolve().parent, Path(isolated) / "forest_p")
            subprocess.run([sys.executable, "-I", "-S", "-B", "-c", program, isolated],
                           check=True, timeout=30)


@unittest.skipUnless(torch is not None, "requires PyTorch")
class TrainingOrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.clock = 0.
        self.device = torch.device("mps")
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.sync = stack.enter_context(patch.object(_orchestration, "_synchronize"))
        stack.enter_context(patch.object(_orchestration, "perf_counter", side_effect=lambda: self.clock))
        self.policy = forest_p.TrainingOrchestrator(self.device)

    def train(self, durations, *, policy=None, workload=None, steps=32):
        policy = self.policy if policy is None else policy
        observed = []
        for _ in range(steps):
            with policy.step(workload=workload):
                choices = {}
                for name, (fused_seconds, native_seconds) in durations.items():
                    fused = _orchestration.prefer_fused(name, self.device)
                    choices[name] = fused
                    self.clock += fused_seconds if fused else native_seconds
                observed.append(choices)
        return observed

    def test_changes_only_the_operator_with_a_measured_benefit(self):
        # The first kernel is faster natively. The second kernel is faster fused.
        durations = {"residual_rms_norm": (.04, .01), "gelu_mlp": (.005, .02)}
        observed = self.train(durations)
        report = self.policy.report()["workloads"][0]
        self.assertEqual(report["selected"], {"residual_rms_norm": "native", "gelu_mlp": "fused"})
        self.assertEqual(observed[-1], {"residual_rms_norm": False, "gelu_mlp": True})
        self.assertTrue(any(not choice["gelu_mlp"] for choice in observed))
        self.assertGreater(report["measured_steps"], 0)
        self.assertLess(report["measured_steps"], report["steps"])
        self.assertTrue(self.sync.called)

    def test_small_timing_difference_does_not_displace_static_route(self):
        self.train({"gelu_mlp": (.01, .00995)})
        self.assertEqual(self.policy.report()["workloads"][0]["selected"]["gelu_mlp"], "fused")

    def test_sequential_race_drops_a_loser_after_both_pair_orders(self):
        routes = self.train({"gelu_mlp": (.01, .02)}, steps=96)
        report = self.policy.report()["workloads"][0]
        self.assertEqual([r["gelu_mlp"] for r in routes[3:7]], [True, False, False, True])
        decision, = report["decisions"]
        self.assertEqual((decision["stop_reason"], decision["valid_pairs"]), ("wins_unreachable", 2))
        self.assertEqual(report["measured_steps"], 4)
        self.assertEqual(self.sync.call_count, 8)
        self.assertTrue(all(r["gelu_mlp"] for r in routes[7:]))

    def test_challenger_can_recover_from_one_noisy_loss(self):
        for step in range(1, 12):
            with self.policy.step():
                fused = _orchestration.prefer_fused("gelu_mlp", self.device)
                self.clock += .01 if fused else (.015 if step == 5 else .008)
        decision, = self.policy.report()["workloads"][0]["decisions"]
        self.assertEqual((decision["stop_reason"], decision["valid_pairs"]), ("pair_budget", 4))
        self.assertEqual(decision["selected"], "native")

    def test_majority_of_small_wins_does_not_hide_higher_total_elapsed_time(self):
        for step in range(1, 12):
            with self.policy.step():
                fused = _orchestration.prefer_fused("gelu_mlp", self.device)
                self.clock += .01 if fused else (.02 if step == 5 else .008)
        decision, = self.policy.report()["workloads"][0]["decisions"]
        self.assertEqual(sum(r < 1 for r in decision["challenger_over_incumbent"]), 3)
        self.assertAlmostEqual(decision["total_challenger_over_incumbent"], 1.1)
        self.assertEqual(decision["selected"], "fused")

    def test_stability_backs_off_with_bounded_detection_of_a_reversal(self):
        self.train({"gelu_mlp": (.01, .02)}, steps=800)
        decisions = self.policy.report()["workloads"][0]["decisions"]
        self.assertEqual([d["revisit_after_steps"] for d in decisions], [256, 512, 1024])
        self.train({"gelu_mlp": (.02, .01)}, steps=1040)
        last = self.policy.report()["workloads"][0]["decisions"][-1]
        self.assertEqual(last["selected"], "native")
        self.assertEqual(last["revisit_after_steps"], 128)

    def test_mismatched_operator_counts_do_not_train_the_policy(self):
        for step in range(14):
            with self.policy.step():
                fused = _orchestration.prefer_fused("gelu_mlp", self.device)
                if step % 2:
                    _orchestration.prefer_fused("gelu_mlp", self.device)
                self.clock += .02 if fused else .01
        report = self.policy.report()["workloads"][0]
        self.assertEqual(report["decisions"][0]["valid_pairs"], 0)
        self.assertEqual(report["selected"]["gelu_mlp"], "fused")

    def test_periodic_measurement_recovers_when_the_faster_path_changes(self):
        first = {"gelu_mlp": (.01, .002)}
        self.train(first, steps=20)
        before = self.policy.report()["workloads"][0]
        self.assertEqual(before["selected"]["gelu_mlp"], "native")
        self.train({"gelu_mlp": (.001, .01)}, steps=180)
        after = self.policy.report()["workloads"][0]
        self.assertEqual(after["selected"]["gelu_mlp"], "fused")
        self.assertEqual(len(after["decisions"]), 2)

    def test_workload_and_session_start_independently(self):
        native_wins = {"gelu_mlp": (.04, .01)}
        self.train(native_wins, workload="long sequences", steps=20)
        self.assertFalse(self.train(native_wins, workload="long sequences", steps=1)[0]["gelu_mlp"])
        self.assertTrue(self.train(native_wins, workload="short sequences", steps=1)[0]["gelu_mlp"])
        fresh = forest_p.TrainingOrchestrator(self.device)
        self.assertTrue(self.train(native_wins, policy=fresh, steps=1)[0]["gelu_mlp"])
        self.assertTrue(_orchestration.prefer_fused("gelu_mlp", self.device))

    def test_failed_step_restores_static_dispatch_and_discards_timing(self):
        self.train({"gelu_mlp": (.04, .01)}, steps=1)
        before = self.policy.report()["workloads"][0]
        with self.assertRaisesRegex(ValueError, "optimizer failed"):
            with self.policy.step():
                _orchestration.prefer_fused("gelu_mlp", self.device)
                self.clock += 1000.
                raise ValueError("optimizer failed")
        after = self.policy.report()["workloads"][0]
        self.assertEqual((after["steps"], after["measured_steps"]),
                         (before["steps"], before["measured_steps"]))
        self.assertTrue(_orchestration.prefer_fused("gelu_mlp", self.device))
        self.train({"gelu_mlp": (.04, .01)}, steps=20)
        self.assertEqual(self.policy.report()["workloads"][0]["selected"]["gelu_mlp"], "native")

    def test_same_controller_rejects_nested_or_overlapping_steps(self):
        failures = []

        def start_another_step():
            try:
                with self.policy.step():
                    pass
            except RuntimeError as error:
                failures.append(error)

        with self.policy.step():
            with self.assertRaises(RuntimeError):
                with self.policy.step():
                    pass
            other_thread = Thread(target=start_another_step)
            other_thread.start()
            other_thread.join(timeout=3)
            self.assertFalse(other_thread.is_alive())
        self.assertEqual(len(failures), 1)

    def test_cpu_fallback_training_has_no_device_fences(self):
        cpu = forest_p.TrainingOrchestrator("cpu")
        x = torch.ones(2, 8, device="cpu", requires_grad=True)
        weight = torch.ones(8, device="cpu", requires_grad=True)
        expected = torch.nn.functional.rms_norm(x + x, (8,), weight, 1e-6)
        for enabled in (False, True):
            with cpu.step():
                normalized, summed = forest_p.residual_rms_norm(x, x, weight, enabled=enabled)
                (normalized + summed).sum().backward()
            torch.testing.assert_close(normalized, expected)
        self.assertTrue(torch.isfinite(x.grad).all())
        self.sync.assert_not_called()

    def test_public_operator_consumes_the_choice_on_later_steps(self):
        from forest_p import _torch_ops

        x = torch.ones(2, 8, device="cpu", requires_grad=True)
        w = torch.ones(8, device="cpu")
        op = "residual_rms_norm"
        # Replay the cost of a device extension using CPU tensors. Only its device
        # identity and cost are simulated; forward still uses the public dispatcher.
        def fused(x, residual, weight, eps):
            self.clock += .03
            summed = x + residual
            return torch.nn.functional.rms_norm(summed, (8,), weight, eps), summed, None

        def use_controller(name, device):
            self.assertEqual(name, op)
            self.assertEqual(device.type, "cpu")
            return _orchestration.prefer_fused(name, self.device)

        with patch.object(_torch_ops, "EXTENSION_LOADED", True), \
             patch.object(_torch_ops, "_supports_inputs", return_value=True), \
             patch.object(_torch_ops, "prefer_fused", side_effect=use_controller), \
             patch.object(torch.ops.forest_p, op, create=True) as kernel:
            kernel.default.side_effect = fused
            for _ in range(20):
                with self.policy.step():
                    out, skip = forest_p.residual_rms_norm(x, x, w)
                    (out + skip).sum().backward()
                    self.clock += .01
            previous = kernel.default.call_count
            self.assertGreater(previous, 0)
            self.assertEqual(self.policy.report()["workloads"][0]["selected"], {op: "native"})
            with self.policy.step():
                forest_p.residual_rms_norm(x, x, w)
            self.assertEqual(kernel.default.call_count, previous)

    def test_dispatch_respects_explicit_disable_and_input_eligibility(self):
        from forest_p import _torch_ops

        x = torch.arange(16., device="cpu").reshape(2, 8)
        weight = torch.ones(8)
        fused_value = torch.full_like(x, 123.)
        native = torch.nn.functional.rms_norm(x + x, (8,), weight, 1e-6)
        # Stand in for an installed extension to exercise eligible dispatch on a CPU host.
        with patch.object(_torch_ops, "EXTENSION_LOADED", True), \
             patch.object(_torch_ops, "_supports_inputs", return_value=True) as supported, \
             patch.object(torch.ops.forest_p, "residual_rms_norm", create=True) as kernel:
            kernel.default.return_value = (fused_value, x + x, None)
            got, _ = forest_p.residual_rms_norm(x, x, weight)
            self.assertIs(got, fused_value)
            with self.policy.step():
                got, _ = forest_p.residual_rms_norm(x, x, weight, enabled=False)
                torch.testing.assert_close(got, native)
                supported.return_value = False
                got, _ = forest_p.residual_rms_norm(x, x, weight)
                torch.testing.assert_close(got, native)
            kernel.default.assert_called_once()

    def test_cached_fullgraph_replays_choices_and_restores_static_dispatch(self):
        from forest_p import _torch_ops

        if _torch_ops.prefer_fused is _torch_ops._legacy_preference:
            self.skipTest("PyTorch lacks guards for compiled context variable reads")
        device = self.device

        def forward(x):
            if _torch_ops.prefer_fused("gelu_mlp", device):
                return x + 1
            return x - 1

        compiled = torch.compile(forward, backend="eager", fullgraph=True)
        x = torch.zeros((), device="cpu")
        self.assertEqual(compiled(x).item(), 1)
        for _ in range(20):
            with self.policy.step():
                outcome = compiled(x).item()
                self.clock += .03 if outcome == 1 else .01
        report = self.policy.report()["workloads"][0]
        self.assertEqual(report["selected"], {"gelu_mlp": "native"})
        self.assertEqual(report["decisions"][0]["valid_pairs"], 4)
        self.assertEqual(outcome, -1)
        self.assertEqual(compiled(x).item(), 1)

    def test_legacy_compiler_uses_static_route_and_eager_keeps_learning(self):
        from forest_p import _torch_ops

        device = self.device

        def forward(x):
            if _torch_ops._legacy_preference("gelu_mlp", device):
                return x + 1
            return x - 1

        compiled = torch.compile(forward, backend="eager", fullgraph=True)
        x = torch.zeros((), device="cpu")
        with self.policy.step():
            self.assertEqual(compiled(x).item(), 1)
        self.assertEqual(self.policy.report()["workloads"][0]["selected"], {})
        for _ in range(20):
            with self.policy.step():
                outcome = forward(x).item()
                self.clock += .03 if outcome == 1 else .01
        self.assertEqual(self.policy.report()["workloads"][0]["selected"], {"gelu_mlp": "native"})
        with self.policy.step():
            self.assertEqual(forward(x).item(), -1)
            self.assertEqual(compiled(x).item(), 1)
