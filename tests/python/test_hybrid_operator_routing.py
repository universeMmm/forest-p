"""Check rank-local operator feedback without requiring accelerator hardware."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from contextvars import copy_context
from threading import Event, local
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks._test_support import local_test_store, setUpModule, torch
from forest_p import hybrid

if torch is not None:
    from forest_p import _automatic_training as automatic, _orchestration, _torch_ops


def feedback_workloads(trainer):
    return trainer.report().get("operator_routing", {}).get("workloads", [])


def feedback_steps(trainer):
    return sum(workload["steps"] for workload in feedback_workloads(trainer))


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires torch.distributed Store")
class HybridOperatorRoutingTests(unittest.TestCase):
    def work_group(self, phases, *, accelerator_ranks=(0, 1), mode=None, fail_phase=None,
                   fused_seconds=.030, native_seconds=.010, operator="rms_norm",
                   dynamic=False, legacy_rank=None, marker_mode=None, changed_signature=None):
        store = local_test_store(timeout=4)
        lane = local()
        mps, cpu = torch.device("mps:0"), torch.device("cpu")
        cpu_to = torch.Tensor.to
        groups = [[0], [1, 2]]
        slots = {rank: SimpleNamespace(buf=bytearray(16), size=16) for rank in (1, 2)}
        failure_ack_ready = Event()
        prefix = "operator-feedback"
        operator_shape = {"rms_norm": (16, 256), "packed_causal_attention": (48, 3, 4, 16)}[operator]

        def transfer(tensor, *args, **kwargs):
            if args and isinstance(args[0], torch.device) and args[0] == mps:
                args = (cpu, *args[1:])
            if kwargs.get("device") == mps:
                kwargs["device"] = cpu
            return cpu_to(tensor, *args, **kwargs)

        def discover(shared_store, prefix, rank, world_size, weight_bytes, grad_bytes, *, group_fallback):
            assert group_fallback and world_size == 3 and weight_bytes == grad_bytes == 4
            local_memory = hybrid._HostMemory(rank, shared_store)
            local_memory.slots = dict(slots) if rank else {}
            return groups, local_memory

        class WatchedStore:
            def __getattr__(self, name):
                return getattr(store, name)

            def multi_get(self, keys):
                if len(keys) == 2 and keys[0] == f"{prefix}/{lane.phase}/ack1":
                    lane.before_ack.append((lane.phase, feedback_steps(lane.trainer), len(lane.updates)))
                    if marker_mode is not None:
                        decisions = tuple(decision["stop_reason"] for workload in feedback_workloads(lane.trainer)
                                          for decision in workload["decisions"])
                        lane.screen_before_ack.append((lane.phase, len(lane.marker_intervals), decisions))
                    if lane.rank == 0 and lane.phase == fail_phase:
                        failure_ack_ready.set()
                    # A long collective must not influence the local operator timing pair.
                    lane.now += .25
                return store.multi_get(keys)

        class Trainer(hybrid.HybridTrainer):
            def _exchange(self, phase, local, combine):
                if phase != "init" or self.rank != legacy_rank:
                    return super()._exchange(phase, local, combine)

                def legacy_offer():
                    header, body = local()
                    header.pop(hybrid._ROUTE_FEEDBACK)
                    return header, body

                return super()._exchange(phase, legacy_offer, combine)

        class Marker:
            def __init__(self):
                self.phase, self.time, self.fences = lane.phase, lane.now, lane.synchronizations
                self.ready = False

            def query(marker):
                self.assertEqual(lane.phase, marker.phase)
                self.assertEqual(lane.synchronizations, marker.fences + 1)
                marker.ready = marker_mode != "unready"
                return marker.ready

            def elapsed_time(first, last):
                self.assertTrue(first.ready and last.ready)
                self.assertEqual(first.phase, last.phase)
                milliseconds = 1000 * (last.time - first.time)
                lane.marker_intervals.append((first.phase, milliseconds))
                return milliseconds

        def mark(device):
            self.assertEqual(device, mps)
            if marker_mode is None:
                return None
            lane.marker_attempts.append(lane.phase)
            return None if marker_mode == "unavailable" else Marker()

        def work(rank):
            lane.rank, lane.phase = rank, None
            lane.device = mps if rank in accelerator_ranks else cpu
            lane.before_ack, lane.updates, lane.synchronizations, lane.now = [], [], 0, 1.
            lane.marker_attempts, lane.marker_intervals, lane.screen_before_ack = [], [], []
            weight = torch.nn.Parameter(torch.tensor([.25]))
            model = torch.nn.ParameterDict({"weight": weight})
            optimizer = torch.optim.SGD(model.parameters(), lr=.125, foreach=False) if rank == 0 else None
            if optimizer is not None:
                optimizer.register_step_post_hook(lambda *_: lane.updates.append(lane.phase))
            trainer = Trainer(model, optimizer, WatchedStore(), rank=rank, world_size=3,
                              prefix=prefix, device=lane.device, dynamic=dynamic, _cluster_nodes=(0, 1, 1))
            lane.trainer = trainer
            self.assertEqual(trainer._groups, groups)
            if rank == 2 and fail_phase is not None:
                load = trainer._load

                def apply(data):
                    if lane.phase == fail_phase:
                        assert failure_ack_ready.wait(timeout=2), "root never waited for the failed application"
                        raise RuntimeError("injected replica apply failure")
                    load(data)

                trainer._load = apply
            explicit = nullcontext()
            if mode == "explicit" and rank in accelerator_ranks:
                controller = _orchestration.TrainingOrchestrator(device=mps)
                state = _orchestration._Workload()
                state.selected["rms_norm"] = False
                controller._workloads["manual"] = state
                explicit = controller.step("manual")

            by_step, choices, records, rates = [], [], [], []
            weights = (weight, weight) if operator == "rms_norm" else ()
            error = None
            try:
                with explicit:
                    for phase, (total, cap) in enumerate(phases):
                        lane.phase = phase
                        intervals, paths = [], []

                        def loss(start, stop):
                            intervals.append((start, stop))
                            if rank in accelerator_ranks:
                                shape = operator_shape
                                if (phase, len(intervals)) == changed_signature:
                                    shape = (32, *shape[1:])
                                tensor = SimpleNamespace(device=mps, dtype=torch.float32, requires_grad=True,
                                                         shape=(stop - start, *shape))
                                fused = _torch_ops._route(operator, tensor, *weights)
                                paths.append(fused)
                                native_time = native_seconds(phase) if callable(native_seconds) else native_seconds
                                lane.now += fused_seconds if fused else native_time
                            elif dynamic:
                                lane.now += fused_seconds
                            target = torch.arange(start, stop, dtype=torch.float32) / 8
                            return (weight - target).square().mean()

                        records.append(trainer.step(total, loss, microbatch_size=cap,
                                                    sequence_length=operator_shape[0]))
                        rates.append(tuple(trainer._rates))
                        by_step.append(intervals)
                        choices.append(paths)
            except RuntimeError as exc:
                if fail_phase is None:
                    raise
                error = str(exc)
                self.assertTrue(trainer._failed)
            finally:
                trainer.close()
            return dict(workloads=feedback_workloads(trainer), optimizer=optimizer is not None,
                        intervals=by_step, paths=choices, records=records, error=error,
                        syncs=lane.synchronizations, before_ack=lane.before_ack, updates=lane.updates,
                        rates=rates, route_feedback=trainer._route_feedback, weight=weight.detach().item(),
                        marker_attempts=lane.marker_attempts, marker_intervals=lane.marker_intervals,
                        screen_before_ack=lane.screen_before_ack)

        def synchronize():
            lane.synchronizations += 1

        with ExitStack() as scope:
            scope.enter_context(patch.object(torch.nn.Parameter, "device", property(lambda _: lane.device)))
            scope.enter_context(patch.object(torch.Tensor, "to", transfer))
            scope.enter_context(patch.object(torch.mps, "synchronize", synchronize))
            scope.enter_context(patch.object(hybrid, "_is_apple_m5", return_value=False))
            scope.enter_context(patch.object(hybrid, "_m5_split_copy", return_value=None))
            scope.enter_context(patch.object(hybrid, "_MIN_HOST_STATE_BYTES", 0))
            scope.enter_context(patch.object(hybrid, "_discover_host_memory", discover))
            scope.enter_context(patch.object(hybrid._host_signal, "available", return_value=False))
            scope.enter_context(patch.object(hybrid, "time", SimpleNamespace(perf_counter=lambda: lane.now)))
            scope.enter_context(patch.object(automatic, "perf_counter", lambda: lane.now))
            scope.enter_context(patch.object(automatic, "_screen_marker", mark))
            scope.enter_context(patch.object(automatic, "static_dispatch", mode == "static"))
            pool = scope.enter_context(ThreadPoolExecutor(max_workers=3))
            futures = [pool.submit(work, rank) for rank in range(3)]
            rows = [future.result(timeout=10) for future in futures]

        self.assertEqual(store.num_keys(), 0)
        for phase in range(len(rows[0]["records"])):
            self.assertEqual([i for row in rows for begin, end in row["intervals"][phase] for i in range(begin, end)],
                             list(range(phases[phase][0])))
            self.assertTrue(all(row["records"][phase] == rows[0]["records"][phase] for row in rows))
        return rows

    def test_rank_local_feedback_commits_after_ack_and_switches_without_an_optimizer(self):
        phases = [(12, 2)] * 16 + [(15, 2), (0, 2), (12, 2)]
        root, worker, cpu = self.work_group(phases)
        self.assertTrue(root["optimizer"])
        self.assertFalse(worker["optimizer"])
        self.assertFalse(cpu["workloads"])
        for row in (root, worker):
            workloads = row["workloads"]
            self.assertEqual(sorted(workload["steps"] for workload in workloads), [1, 17])
            settled = max(workloads, key=lambda workload: workload["steps"])
            self.assertEqual(settled["selected"]["rms_norm"], "native")
            switch = next(decision for decision in settled["decisions"] if decision["selected"] == "native")
            self.assertTrue(switch["pairs"])
            for pair in switch["pairs"]:
                self.assertAlmostEqual(pair["incumbent_ms"], 60.)
                self.assertAlmostEqual(pair["challenger_ms"], 20.)
            self.assertEqual(row["paths"][-1], [False, False])
            self.assertEqual(row["syncs"], 2 * sum(total > 0 for total, _ in phases))
            self.assertEqual([steps for phase, steps, _ in row["before_ack"]],
                             [sum(total > 0 for total, _ in phases[:phase]) for phase in range(len(phases))])
        self.assertEqual([updates for phase, _, updates in root["before_ack"]],
                         [sum(total > 0 for total, _ in phases[:phase + 1]) for phase in range(len(phases))])
        self.assertEqual(len({row["weight"] for row in (root, worker, cpu)}), 1)
        expected_weight = .25
        for total, _ in phases:
            if total:
                expected_weight = .75 * expected_weight + .25 * ((total - 1) / 16)
        self.assertAlmostEqual(root["weight"], expected_weight, places=6)

    def test_failed_replica_application_discards_the_pending_observation(self):
        root, worker, failing = self.work_group([(12, 2)] * 3, fail_phase=2)
        for row in (root, worker, failing):
            self.assertEqual(row["error"], "rank 2 could not apply weights: injected replica apply failure")
            self.assertEqual(len(row["records"]), 2)
        self.assertEqual(root["updates"], [0, 1, 2])
        for row in (root, worker):
            self.assertEqual(sum(workload["steps"] for workload in row["workloads"]), 2)
            self.assertEqual(row["before_ack"][-1][1], 2)
            self.assertEqual(row["syncs"], 6)

    def test_matching_first_use_and_warm_pair_drop_a_slow_native_route(self):
        _, worker, _ = self.work_group([(12, 2)] * 12, accelerator_ranks=(1,),
                                      fused_seconds=.010, native_seconds=.030)
        workload, = worker["workloads"]
        decision, = workload["decisions"]
        self.assertEqual(decision["selected"], "fused")
        self.assertEqual(decision["stop_reason"], "confirmed_slow_first_use")
        self.assertEqual(decision["valid_pairs"], 1)
        self.assertEqual(workload["measured_steps"], 2)
        self.assertEqual(workload["challenger_steps"], 2)
        self.assertEqual(worker["syncs"], 24)

    def test_confirmed_loss_defers_a_nearby_d16_trial_only(self):
        for operator, deferred in (("packed_causal_attention", True), ("rms_norm", False)):
            with self.subTest(operator=operator):
                _, worker, _ = self.work_group([(12, 2)] * 9 + [(9, 2)] * 8, accelerator_ranks=(1,),
                                               fused_seconds=.010, native_seconds=.030, operator=operator)
                settled, nearby = worker["workloads"]
                self.assertEqual(settled["decisions"][0]["stop_reason"], "confirmed_slow_first_use")
                self.assertEqual(nearby["challenger_steps"] == 0, deferred)
                self.assertEqual(nearby["selected"][operator], "fused")
                self.assertEqual(all(all(paths) for paths in worker["paths"][9:]), deferred)

    def test_d16_early_loss_brackets_opposite_orders_and_keeps_the_tail_fused(self):
        _, worker, _ = self.work_group([(108, 16)] * 8, accelerator_ranks=(1,), operator="packed_causal_attention",
                                      fused_seconds=.010, native_seconds=.030, marker_mode="ready")
        mixed_steps = [phase for phase, paths in enumerate(worker["paths"]) if not all(paths)]
        self.assertEqual(mixed_steps, [3, 4])
        self.assertEqual({tuple(worker["paths"][phase]) for phase in mixed_steps},
                         {(False, True, True), (True, False, True)})
        for phase in mixed_steps:
            times = [duration for seen_phase, duration in worker["marker_intervals"] if seen_phase == phase]
            self.assertEqual(sorted(round(duration) for duration in times), [10, 30])
        workload, = worker["workloads"]
        decision, = workload["decisions"]
        self.assertEqual(decision["stop_reason"], "microbatch_early_loss")
        self.assertEqual(decision["selected"], "fused")
        self.assertEqual(decision["valid_pairs"], 0)
        self.assertFalse(decision["challenger_over_incumbent"])
        self.assertIsNone(decision.get("shared_control"))
        self.assertEqual(len(decision["microbatch_pairs"]), 2)
        for pair in decision["microbatch_pairs"]:
            self.assertAlmostEqual(pair["incumbent_ms"], 10.)
            self.assertAlmostEqual(pair["challenger_ms"], 30.)
        self.assertEqual(worker["screen_before_ack"][4], (4, 4, ()))
        self.assertEqual(worker["screen_before_ack"][5], (5, 4, ("microbatch_early_loss",)))
        self.assertEqual(worker["syncs"], 16)

    def test_d16_early_loss_cannot_commit_the_failed_second_order(self):
        root, worker, failing = self.work_group([(108, 16)] * 5, accelerator_ranks=(1,),
                                               operator="packed_causal_attention", fused_seconds=.010,
                                               native_seconds=.030, marker_mode="ready", fail_phase=4)
        self.assertEqual(root["updates"], [0, 1, 2, 3, 4])
        for row in (root, worker, failing):
            self.assertEqual(row["error"], "rank 2 could not apply weights: injected replica apply failure")
            self.assertEqual(len(row["records"]), 4)
        self.assertEqual(worker["screen_before_ack"][-1], (4, 4, ()))
        workload, = worker["workloads"]
        self.assertEqual(workload["steps"], 4)
        self.assertFalse(workload["decisions"])
        self.assertEqual(worker["syncs"], 10)

    def test_d16_inconclusive_or_unavailable_markers_resume_whole_trials(self):
        for markers, native_seconds in (("ready", .0102), ("unavailable", .030), ("unready", .030)):
            with self.subTest(markers=markers):
                _, worker, _ = self.work_group([(108, 16)] * 14, accelerator_ranks=(1,),
                                               operator="packed_causal_attention", fused_seconds=.010,
                                               native_seconds=native_seconds, marker_mode=markers)
                self.assertTrue(worker["marker_attempts"])
                self.assertIn([False, False, False], worker["paths"])
                workload, = worker["workloads"]
                self.assertGreater(workload["measured_steps"], 0)
                self.assertFalse(any(d["stop_reason"] == "microbatch_early_loss" for d in workload["decisions"]))
                self.assertEqual(worker["syncs"], 28)

    def test_d16_mismatched_second_callback_does_not_confirm_early_loss(self):
        _, worker, _ = self.work_group([(108, 16)] * 5, accelerator_ranks=(1,), operator="packed_causal_attention",
                                      fused_seconds=.010, native_seconds=.030, marker_mode="ready",
                                      changed_signature=(4, 2))
        self.assertTrue(any(phase == 4 for phase in worker["marker_attempts"]))
        workload, = worker["workloads"]
        self.assertFalse(workload["decisions"])
        self.assertEqual(worker["syncs"], 10)

    def test_d16_early_loss_expires_and_periodic_trial_can_change_route(self):
        with patch.object(_orchestration, "_REVISIT", 8):
            _, worker, _ = self.work_group(
                [(108, 16)] * 26, accelerator_ranks=(1,), operator="packed_causal_attention",
                fused_seconds=.010, native_seconds=lambda phase: .030 if phase < 5 else .005, marker_mode="ready",
            )
        workload, = worker["workloads"]
        early, promoted = workload["decisions"][:2]
        self.assertEqual(early["stop_reason"], "microbatch_early_loss")
        self.assertEqual(early["revisit_after_steps"], 8)
        self.assertEqual(promoted["reason"], "periodic")
        self.assertEqual(promoted["selected"], "native")
        self.assertGreaterEqual(promoted["valid_pairs"], 3)
        self.assertEqual(set(worker["marker_attempts"]), {3, 4})
        self.assertEqual(worker["paths"][-1], [False, False, False])
        self.assertEqual(worker["syncs"], 52)

    def test_d16_unreadable_pair_still_marks_the_actual_challenger(self):
        root, worker, _ = self.work_group([(108, 16)] * 10, accelerator_ranks=(1,),
                                         operator="packed_causal_attention", fused_seconds=.010,
                                         native_seconds=.030, marker_mode="unready", dynamic=True)
        phase, = [i for i, paths in enumerate(worker["paths"]) if 0 < paths.count(False) < len(paths)]
        record = root["records"][phase]
        self.assertEqual(record["route_challengers"], [1])
        self.assertAlmostEqual(record["times_s"][1], .050)
        self.assertEqual(record["next_allocations"], [36, 36, 36])
        self.assertEqual(root["rates"][phase][1], root["rates"][phase - 1][1])
        self.assertFalse(worker["marker_intervals"])
        self.assertEqual(worker["syncs"], 20)

    def test_grouped_challenger_reports_real_time_without_reducing_its_rate(self):
        rows = self.work_group([(12, 2)] * 10, accelerator_ranks=(1,), dynamic=True,
                               fused_seconds=.010, native_seconds=.050)
        self.assertTrue(all(row["route_feedback"] for row in rows))
        worker = rows[1]
        challengers = [phase for phase, record in enumerate(worker["records"]) if record.get("route_challengers")]
        self.assertEqual(challengers, [6, 9])
        for phase in challengers:
            record = worker["records"][phase]
            self.assertEqual(record["route_challengers"], [1])
            self.assertEqual(worker["paths"][phase], [False, False])
            self.assertAlmostEqual(record["times_s"][1], .100)
            self.assertEqual(record["allocations"], [4, 4, 4])
            self.assertEqual(record["next_allocations"], [4, 4, 4])
            self.assertEqual(record["slow_rank_probe"]["action"], "public")
            for row in rows:
                self.assertEqual(row["rates"][phase][1], row["rates"][phase - 1][1])
        workload, = worker["workloads"]
        decision, = workload["decisions"]
        self.assertEqual(workload["measured_steps"], 2)
        self.assertEqual(decision["selected"], "fused")
        pair, = decision["pairs"]
        self.assertAlmostEqual(pair["challenger_ms"], 100.)
        self.assertAlmostEqual(pair["incumbent_ms"], 20.)

    def test_legacy_peer_keeps_ordinary_rate_updates(self):
        rows = self.work_group([(12, 2)] * 8, accelerator_ranks=(1,), dynamic=True, legacy_rank=2,
                               fused_seconds=.010, native_seconds=.050)
        self.assertTrue(all(not row["route_feedback"] for row in rows))
        worker = rows[1]
        phase = 6
        self.assertEqual(worker["paths"][phase], [False, False])
        self.assertAlmostEqual(worker["records"][phase]["times_s"][1], .100)
        self.assertTrue(all("route_challengers" not in record for record in worker["records"]))
        self.assertLess(worker["rates"][phase][1], worker["rates"][phase - 1][1])
        self.assertLess(worker["records"][phase]["next_allocations"][1], 4)

    def test_dynamic_routing_waits_for_a_stable_microbatch_layout(self):
        phases = [(12, 2), (9, 2), (15, 2)] * 5
        _, worker, _ = self.work_group(phases, accelerator_ranks=(1,), dynamic=True)
        self.assertFalse(worker["workloads"])
        self.assertTrue(all(all(paths) for paths in worker["paths"]))

    def test_static_dispatch_and_an_explicit_orchestrator_take_precedence(self):
        for mode, expected in (("static", True), ("explicit", False)):
            with self.subTest(mode=mode):
                _, worker, _ = self.work_group([(12, 2)] * 3, accelerator_ranks=(1,), mode=mode)
                self.assertFalse(worker["workloads"])
                self.assertEqual(worker["paths"], [[expected, expected]] * 3)
                self.assertEqual(worker["syncs"], 6)

    def test_copied_closed_window_cannot_suppress_an_ordinary_optimizer(self):
        state = automatic.CollectiveRouting(torch.device("mps:0"), ())
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=.1)
        with state.capture((16, 2, 2, ())) as window:
            compute = copy_context()
            self.assertIs(compute.run(automatic._owned_collective), window)
        self.assertIsNone(compute.run(automatic._owned_collective))
        self.assertFalse(compute.run(automatic._collective_manages, optimizer))
        with automatic.collective_optimizer(optimizer):
            update = copy_context()
            self.assertTrue(update.run(automatic._collective_manages, optimizer))
        self.assertFalse(update.run(automatic._collective_manages, optimizer))

    def test_copied_closed_explicit_window_allows_collective_feedback(self):
        device = torch.device("mps:0")
        controller = _orchestration.TrainingOrchestrator(device=device)
        weight = torch.nn.Parameter(torch.ones(1))
        state = automatic.CollectiveRouting(device, (id(weight),))
        tensor = SimpleNamespace(device=device, dtype=torch.float32, requires_grad=True, shape=(2, 16, 256))

        with controller.step("manual"):
            saved = copy_context()

        def visit():
            with state.capture((16, 2, 2, ())) as window:
                self.assertTrue(_torch_ops._route("rms_norm", tensor, weight, weight))
            state.commit((16, 2, 2, ()), window, .010, (True,), (True,))

        with patch.object(automatic, "static_dispatch", False):
            saved.run(visit)
        workload, = state.report()["workloads"]
        self.assertEqual(workload["steps"], 1)
