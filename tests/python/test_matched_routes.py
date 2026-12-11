"""CPU-only regression checks for the timing boundaries in the M5 route ablation."""

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from benchmarks._matched_routes import (
    FixedEvents, IndexedRoutes, MatchedRoutes, digest, operator_implementation_hash, previous_choices, variable_decisions,
)


class MatchedRouteTests(unittest.TestCase):
    def setUp(self):
        self.actions = []
        self.event = Mock()
        self.event.query.return_value = True
        self.event.elapsed_time.return_value = 2.0
        self.optimizer = Mock()
        self.policy = SimpleNamespace(_synchronize=lambda _: self.actions.append("barrier"))
        self.drift = SimpleNamespace(_record=self.record)
        self.ops = SimpleNamespace(_route=self.preference)
        package = SimpleNamespace(_orchestration=self.policy, _drift=self.drift, _torch_ops=self.ops)
        modules = patch.dict("sys.modules", {"forest_p": package, "forest_p._drift": self.drift})
        modules.start()
        self.addCleanup(modules.stop)

    def record(self, device):
        self.actions.append("event")
        return self.event

    def preference(self, name, tensor, parameter=None):
        if name == "norm":
            self.policy._synchronize("cpu")
        return name == "norm"

    def exercise(self, arm, plan=None, names=("norm", "mlp"), trace=MatchedRoutes):
        experiment = trace("cpu", self.optimizer, arm, plan, variable_lengths=False)
        self.actions.clear()
        with experiment.instrument():
            experiment.begin(1)
            for name in names:
                choice = self.ops._route(name, None)
                self.actions.append((name, choice))
            self.actions.append("updated weights")
            if arm == "capture":
                self.policy._synchronize("cpu")
                self.drift._record("cpu")
            else:
                hook, = self.optimizer.register_step_post_hook.call_args.args
                hook(self.optimizer, (), {})
            experiment.end()
        return experiment.report()

    def test_replays_only_change_choices_at_identical_device_boundaries(self):
        capture = self.exercise("capture")
        plan = capture["steps"]
        self.assertEqual(plan[0]["timing"], [[0, "sync"], [None, "sync"], [None, "event"]])
        for arm in ("static", "dynamic"):
            with self.subTest(arm=arm):
                report = self.exercise(arm, plan)
                self.assertEqual(self.actions, ["barrier", ("norm", True), ("mlp", arm == "static"),
                                                "updated weights", "barrier", "event"])
                self.assertEqual(report["timing_sha256"], capture["timing_sha256"])
                self.assertEqual(report["route_sha256"] == capture["route_sha256"], arm == "dynamic")
                self.assertEqual((report["calibration_barriers"], report["events"]), (2, 1))

    def test_indexed_trace_preserves_barriers_and_audits_both_controls(self):
        capture = self.exercise("capture", trace=IndexedRoutes)
        plan = capture["steps"]
        for arm in ("static", "dynamic"):
            with self.subTest(arm=arm):
                actual = self.exercise(arm, plan, trace=IndexedRoutes)
                self.assertEqual(actual["timing_sha256"], capture["timing_sha256"])
                self.assertEqual(actual["route_sha256"] == capture["route_sha256"], arm == "dynamic")
                self.assertEqual(self.actions, ["barrier", ("norm", True), ("mlp", arm == "static"),
                                                "updated weights", "barrier", "event"])
                with self.assertRaisesRegex(ValueError, "diverged at step"):
                    self.exercise(arm, plan, names=("mlp", "norm"), trace=IndexedRoutes)
        plan[0]["timing"][0] = [9, "sync"]
        with self.assertRaisesRegex(ValueError, "diverged at step"):
            self.exercise("dynamic", plan, trace=IndexedRoutes)

    def test_indexed_trace_retains_policy_and_common_events_until_final_readback(self):
        plan = None
        for arm in ("capture", "static", "dynamic"):
            trace = IndexedRoutes("cpu", self.optimizer, arm, plan)
            self.event.query.reset_mock()
            with trace.instrument():
                tensor = SimpleNamespace(shape=(2, 16, 256), dtype="float32")
                for step in range(1, 9):
                    trace.begin(step)
                    self.ops._route("norm", tensor)
                    if arm == "capture":
                        self.drift._record("cpu")
                    else:
                        hook, = self.optimizer.register_step_post_hook.call_args.args
                        hook(self.optimizer, (), {})
                    trace.end()
            self.assertEqual(trace.events, [self.event] * 9)
            self.event.query.assert_not_called()
            record = trace.report()
            self.assertEqual((record["policy_events"], record["common_events"]), (8, 1))
            self.assertEqual(self.event.query.call_count, 9)
            if arm == "capture":
                plan = record["steps"]

    def test_current_policy_requires_committed_challenger_counts(self):
        from benchmarks.compare_online import policy_probes

        self.assertEqual(policy_probes({"arm": "static"}), 0)
        run = {"arm": "dynamic", "policy": {"workloads": [{"steps": 3, "challenger_steps": 1}]}}
        self.assertEqual(policy_probes(run), 1)
        for invalid in (-1, 4, True, None):
            run["policy"]["workloads"][0]["challenger_steps"] = invalid
            with self.assertRaisesRegex(ValueError, "challenger step count"):
                policy_probes(run)

    def test_ordinary_run_orders_counterbalance_each_arm(self):
        from benchmarks.compare_online import ordinary_order
        from collections import Counter

        two = [ordinary_order(i, False) for i in range(12)]
        self.assertEqual(Counter(arms[0] for arms in two), {"online": 6, "fixed": 6})
        three = [ordinary_order(i, True) for i in range(12)]
        self.assertEqual(len(set(three)), 6)
        for i in range(3):
            self.assertEqual(Counter(arms[i] for arms in three), {"online": 4, "fixed": 4, "previous": 4})

    def test_joint_comparison_balances_each_head_to_head_and_pins_the_hybrid(self):
        from benchmarks.compare_online import kernel_changes, ordinary_order
        from collections import Counter
        from itertools import combinations

        orders = [ordinary_order(i, True, True) for i in range(12)]
        labels = set(orders[0])
        self.assertEqual(len(labels), 5)
        self.assertTrue(all(set(order) == labels for order in orders))
        for a, b in combinations(labels, 2):
            self.assertEqual(sum(order.index(a) < order.index(b) for order in orders), 6)
        for position in zip(*orders[:10]):
            self.assertEqual(Counter(position), dict.fromkeys(labels, 2))
        original = {"_mps_mlp.py": "old kernel", "_drift.py": "old controller"}
        hybrid = {**original, "_mps_mlp.py": "new kernel"}
        current = {**hybrid, "_drift.py": "new controller"}
        self.assertEqual(kernel_changes(original, hybrid, current), ["_mps_mlp.py"])
        with self.assertRaises(ValueError):
            kernel_changes(original, current, current)
        with self.assertRaises(ValueError):
            kernel_changes(original, hybrid, {**current, "_mps_other.py": "unapplied kernel"})

    def test_route_metadata_does_not_exempt_kernel_or_eligibility_changes(self):
        old = ('def _route(name, x, w): return True\n'
               'def op(x, w):\n'
               '    if x.ndim == 3 and _route("gelu_mlp", x, w): return fused(x, w)\n'
               '    return native(x, w)\n')
        new = old.replace('name, x, w): return True', 'name, x, w, extra): return learn(extra)')
        new = new.replace('_route("gelu_mlp", x, w)', '_route("gelu_mlp", x, w, up_weight, down_weight)')
        expected = operator_implementation_hash(old)
        self.assertEqual(expected, operator_implementation_hash(new))
        for bad in (new.replace('== 3', '== 2'), new.replace('fused(x, w)', 'other(x, w)'),
                    new.replace('x, w, up_weight', 'x, None, up_weight'),
                    new.replace('w, up_weight, down_weight)', 'w, up_weight, extra_kernel(x))')):
            self.assertNotEqual(expected, operator_implementation_hash(bad))

    def test_rejects_wrong_operator_order_and_unreached_event_position(self):
        plan = self.exercise("capture")["steps"]
        with self.assertRaisesRegex(ValueError, "Expected norm, reached mlp"):
            self.exercise("dynamic", plan, names=("mlp", "norm"))
        plan[0]["timing"][-1] = [2, "event"]
        with self.assertRaisesRegex(ValueError, "Timing or dispatch count diverged"):
            self.exercise("static", plan)

    def test_previous_policy_choices_share_current_event_schedule(self):
        current = dict.fromkeys(("seed", "tail_steps", "batch", "sequence_length", "model_source_sha256",
                                "initial_weights_sha256", "final_sampler_sha256", "corpus_sha256", "precision",
                                "parameter_count", "forest_p_enabled", "compiled", "lr", "optimizer", "fused",
                                "external_sync_steps", "validation_path"), 1)
        current.update(arm="capture", steps=1, metadata={"chip": "M5", "forest_p_module": "new"},
                       package_source_sha256={"kernel.py": "same", "_drift.py": "new"},
                       matched=self.exercise("capture"))
        previous = deepcopy(current)
        previous["metadata"]["forest_p_module"] = "old"
        previous["package_source_sha256"]["_drift.py"] = "old"
        record = previous["matched"]
        record["steps"][0] = dict(calls=[["norm", False], ["mlp", True]], timing=[[1, "event"]])
        record["route_sha256"] = digest([record["steps"][0]["calls"]])
        record["timing_sha256"] = digest([record["steps"][0]["timing"]])
        report = self.exercise("previous", previous_choices(current, previous))
        self.assertEqual(report["timing_sha256"], current["matched"]["timing_sha256"])
        self.assertEqual(report["route_sha256"], record["route_sha256"])
        self.assertEqual(self.actions, ["barrier", ("norm", False), ("mlp", True),
                                       "updated weights", "barrier", "event"])
        for key, legacy, different in (("norm_layout", "legacy", "combined"), ("foreach", False, True)):
            with self.subTest(key=key), patch.dict(current, {key: legacy}):
                self.assertEqual(previous_choices(current, previous)[0]["calls"], record["steps"][0]["calls"])
                with patch.dict(previous, {key: different}), self.assertRaisesRegex(ValueError, key):
                    previous_choices(current, previous)
        from benchmarks.compare_orchestration import paired_summary
        for arm in (current, previous):
            arm.update(full_tokens_s=8., tail_tokens_s=8., first_step_s=.1, training_s=1., validation_loss=2.)
        live_pair = {"previous": previous, "dynamic": current}
        live = paired_summary([live_pair], "previous", "dynamic", live_policies=True)
        self.assertEqual(live["full_throughput_change"]["percent"], 0.)
        self.assertEqual(live["pairs"][0]["order"], ["previous", "dynamic"])
        with patch.dict(previous, {"actual_batches_sha256": "different"}), self.assertRaisesRegex(ValueError, "actual_batches"):
            paired_summary([live_pair], "previous", "dynamic", live_policies=True)
        for target, field in ((previous["metadata"], "chip"), (previous["package_source_sha256"], "kernel.py"),
                              (record, "route_sha256"), (previous, "final_sampler_sha256")):
            with self.subTest(field=field), patch.dict(target, {field: "different"}), self.assertRaises(ValueError):
                previous_choices(current, previous)
        record["steps"][0]["calls"].reverse()
        record["route_sha256"] = digest([record["steps"][0]["calls"]])
        with self.assertRaisesRegex(ValueError, "different eligible operators"):
            previous_choices(current, previous)

    def test_fixed_cadence_records_after_every_eighth_optimizer_update(self):
        experiment = FixedEvents("cpu", self.optimizer)
        with experiment.instrument():
            hook, = self.optimizer.register_step_post_hook.call_args.args
            for step in range(1, 18):
                experiment.begin(step)
                self.actions.append(step)
                hook(self.optimizer, (), {})
                experiment.end()
        self.assertEqual(experiment.report()["post_update_steps"], [8, 16])
        self.assertEqual(self.actions, [*range(1, 9), "event", *range(9, 17), "event", 17])

    def test_variable_shapes_without_policy_markers_share_real_events_and_syncs(self):
        def run(arm, plan=None, trace=MatchedRoutes):
            instrument = trace("cpu", self.optimizer, arm, plan, variable_lengths=True)
            self.actions.clear()
            with instrument.instrument():
                for step in range(1, 18):
                    instrument.begin(step)
                    tensor = SimpleNamespace(shape=(2, 16 * (1 + step % 3), 256), dtype="float32")
                    self.ops._route("mlp", tensor)
                    self.actions.append(step)
                    if plan is not None:
                        hook, = self.optimizer.register_step_post_hook.call_args.args
                        hook(self.optimizer, (), {})
                    instrument.end()
            return instrument.report()

        capture = run("capture")
        expected = [*range(1, 9), "event", *range(9, 17), "event", 17]
        self.assertEqual(self.actions, expected)
        self.assertEqual(capture["policy_events"], 0)
        self.assertEqual(capture["common_events"], 2)
        self.assertEqual(capture["calibration_barriers"], 0)
        self.assertEqual([i for i, row in enumerate(capture["steps"], 1) if row["timing"]], [8, 16])
        for arm in ("dynamic", "static"):
            replay = run(arm, capture["steps"])
            self.assertEqual(self.actions, expected)
            self.assertEqual(replay["timing_sha256"], capture["timing_sha256"])
            indexed = run(arm, capture["steps"], trace=IndexedRoutes)
            self.assertEqual(self.actions, expected)
            self.assertEqual(indexed, replay)
        self.assertEqual(run("capture", trace=IndexedRoutes), capture)
        plan = deepcopy(capture["steps"])
        plan[7]["timing"] = [[None, "event"]]
        with self.assertRaisesRegex(ValueError, "Timing or dispatch count diverged"):
            run("dynamic", plan)

    def test_decisions_follow_local_workload_occurrences_and_eligible_routes(self):
        norm, mlp, attention = "residual_rms_norm", "gelu_mlp", "packed_causal_attention"
        sizes = [16, 32, 16, 32, 16, 16, 32, 16]
        batches = [{"sequence_length": size} for size in sizes]
        rows = []
        for step, size in enumerate(sizes, 1):
            # Only the 32-token shape is eligible for fused MLP. Native norm
            # on 3 and 5 is a trial, followed by learned use on 6 and 8.
            calls = [[norm, step not in (3, 5, 6, 8)]] * 2
            if size == 32:
                calls += [[mlp, True]] * 2
            rows.append(dict(calls=calls, workload=str(size)))
        policy = {"workloads": [
            dict(workload="16", steps=4, selected={norm: "native"}, decisions=[
                dict(step=2, operator=norm, previous="fused", selected="native", reason="initial")]),
            dict(workload="32", steps=3, selected={norm: "fused", mlp: "fused"}, decisions=[])]}
        report = variable_decisions(rows, batches, policy, 2)
        decision, = report["decisions"]
        self.assertEqual((decision["physical_step"], decision["workload_step"], decision["first_used_step"]),
                         (5, 2, 6))
        self.assertTrue(decision["first"] and decision["changed"])
        self.assertEqual(report["challenger_steps_by_operator"], {norm: [3, 5]})
        self.assertEqual(report["challenger_steps"], [3, 5])
        counts = report["calls_by_sequence_length"]
        self.assertEqual(counts[16][norm], dict(fused=2, native_eligible=8, native_ineligible=0))
        self.assertEqual(counts[16][mlp]["native_ineligible"], 10)
        self.assertEqual(counts[32][mlp]["fused"], 6)
        self.assertEqual(counts[32][attention]["native_ineligible"], 6)
        self.assertEqual(report["profiles"][1]["without_completed_comparison"], sorted([norm, mlp]))
        policy["workloads"][0]["steps"] -= 1
        with self.assertRaisesRegex(ValueError, "Missing or evicted"):
            variable_decisions(rows, batches, policy, 2)

    def test_combined_layout_counts_carried_residuals_and_first_norm(self):
        calls = [["residual_rms_norm", True]] * 8 + [["rms_norm", False]]
        rows = [dict(calls=calls, workload=None)]
        batches = [dict(sequence_length=32)]
        result = variable_decisions(rows, batches, {"workloads": []}, 4, norm_layout="combined")
        counts = result["calls_by_sequence_length"][32]
        self.assertEqual(counts["residual_rms_norm"]["fused"], 8)
        self.assertEqual(counts["rms_norm"]["native_eligible"], 1)
        with self.assertRaisesRegex(ValueError, "call count"):
            variable_decisions(rows, batches, {"workloads": []}, 4, norm_layout="standalone")

    def test_inherited_routes_are_incumbents_with_no_local_measurements(self):
        op = "gelu_mlp"
        rows = [dict(calls=[[op, fused]], workload="32") for fused in (True, True, False, True)]
        batches = [dict(sequence_length=32) for _ in rows]
        decisions = [dict(step=1, operator=op, previous="fused", selected="native",
                          reason="neighbor", valid_pairs=0, source_length=48)]
        workload = dict(workload="32", steps=3, selected={op: "native"}, decisions=decisions)
        policy = {"workloads": [workload]}
        report = variable_decisions(rows, batches, policy, 1)
        decision, = report["decisions"]
        self.assertFalse(decision["local_comparison"])
        self.assertEqual((decision["physical_step"], decision["first_used_step"]), (2, 3))
        self.assertEqual(report["profiles"][0]["without_completed_comparison"], [op])
        # The subsequent trial of fused is counted; using the inherited native path is not.
        self.assertEqual(report["challenger_steps"], [4])
        decisions.append(dict(step=3, operator=op, previous="native", selected="native",
                              reason="neighbor_check"))
        report = variable_decisions(rows, batches, policy, 1)
        self.assertTrue(report["decisions"][-1]["first_local_comparison"])
        self.assertEqual(report["profiles"][0]["without_completed_comparison"], [])
