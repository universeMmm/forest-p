"""Guard history suggestions and exercise a real two-rank CPU update."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

from benchmarks._test_support import local_test_store, setUpModule, torch
from forest_p import _history_partition as hints
from forest_p import cluster
from forest_p.cluster import ClusterContext, ClusterMembership, ClusterRank


def membership(rank, *, remote=False):
    nodes = (0, int(remote))
    ranks = tuple(ClusterRank(i, i if not remote else 0, node, f"host-{node}", "cpu")
                  for i, node in enumerate(nodes))
    roster = [dict(rank=0, node=0, device="mps")]
    roster.extend(dict(rank=i + 1, node=node, device="cpu") for i, node in enumerate(nodes))
    hint = dict(ranks=[1, 2], runs=3, reference=[16, 16], allocations=[20, 12])
    selection = dict(source="manual", selected_ranks=[1, 2], roster=roster, history_key="test",
                     partition_hint=hint)
    return ClusterMembership(len(set(nodes)), nodes[rank], ranks, selection=selection)


def trainer(ctx, **kwargs):
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.5 if ctx.rank == 0 else -1.)
    optimizer = torch.optim.SGD(model.parameters(), lr=.125) if ctx.rank == 0 else None
    return ctx.trainer(model, optimizer, **kwargs)


class PartitionGuards(unittest.TestCase):
    def test_original_rank_order_is_checked_before_compaction(self):
        pool = membership(0)
        offer = hints.offer(pool.selection, pool.ranks)
        self.assertEqual(offer, pool.selection["partition_hint"])
        self.assertEqual(hints.offer(pool.selection, pool.ranks[:1]), "requires_pair")
        self.assertEqual(hints.offer(pool.selection, pool.ranks + pool.ranks), "requires_pair")
        for change in (dict(rank=0), dict(rank=True), dict(node=1), dict(device="mps")):
            selection = deepcopy(pool.selection)
            selection["roster"][1].update(change)
            self.assertEqual(hints.offer(selection, pool.ranks), "rank_mismatch")
        for change, reason in ((dict(ranks=[0, 1]), "rank_mismatch"), (dict(ranks=[2, 1]), "rank_mismatch"),
                               (dict(ranks=[True, 2]), "rank_mismatch"), (dict(runs=2), "invalid_hint"),
                               (dict(runs=float("nan")), "invalid_hint"), (dict(reference=[0, 32]), "invalid_hint"),
                               (dict(allocations=[32, 0]), "invalid_hint"), (dict(allocations=[20., 12]), "invalid_hint"),
                               (dict(allocations=[21, 12]), "invalid_hint"), (dict(allocations=[16, 16]), "unchanged"),
                               (dict(allocations=[21, 11]), "large_shift")):
            selection = deepcopy(pool.selection)
            selection["partition_hint"].update(change)
            self.assertEqual(hints.offer(selection, pool.ranks), reason)

    def test_actual_cold_reference_and_both_caps_must_be_compatible(self):
        hint = dict(reference=[48, 16], allocations=[40, 24])
        for base, caps, reason in (([0, 0], [16, 8], "empty_batch"),
                                   ([32, 32], [16, 8], "reference_mismatch"),
                                   ([48, 16], [16, None], "missing_caps"),
                                   ([48, 16], [16, 32], "increased_peak_microbatch"),
                                   ([48, 16], [16, 1], "extra_microbatches"),
                                   ([48, 16], [16, 8], "history")):
            counts, note = hints.decide(hint, base, caps)
            self.assertEqual(note["reason"], reason)
            self.assertEqual(note["applied"], reason == "history")
            self.assertEqual(counts, [40, 24] if note["applied"] else base)


class PartitionExecution(unittest.TestCase):
    def run_pair(self, worker, *, remote=False):
        store = local_test_store(timeout=5)

        def run(rank):
            pool = membership(rank, remote=remote)
            return worker(ClusterContext(pool.ranks[rank], pool, torch.device("cpu"), store))

        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(run, (0, 1)))
        self.assertEqual(store.num_keys(), 0)
        return results

    @unittest.skipUnless(torch is not None and hasattr(torch.distributed, "HashStore"), "requires HashStore")
    def test_worker_receipt_carries_application_only_when_requested(self):
        for requested in (False, True):
            store = local_test_store(timeout=5)
            endpoint = SimpleNamespace(connect=lambda dist, timeout: store)

            def train(ctx):
                session = trainer(ctx)
                try:
                    session.step(32, lambda a, b: session.model.weight.sum(), microbatch_size=4)
                finally:
                    session.close()

            def run(rank):
                view = membership(rank)
                if not requested:
                    del view.selection["partition_hint"]
                cluster._worker(train, (), view, view.ranks[rank], endpoint, "job", 5)

            with ThreadPoolExecutor(2) as pool:
                list(pool.map(run, (0, 1)))
            scope = torch.distributed.PrefixStore("job", store)
            self.assertEqual(int(scope.get("selection/completed_steps")), 1)
            observation = json.loads(scope.get("selection/first_batch"))
            if requested:
                self.assertIs(observation["partition_applied"], True)
                self.assertEqual(observation["allocations"], [20, 12])
            else:
                self.assertEqual(set(observation), {"allocations", "times_s"})
                self.assertEqual(observation["allocations"], [16, 16])

    def test_uneven_first_step_matches_full_batch_with_both_normalizations(self):
        for mode in ("samples", "tokens", "masked"):
            with self.subTest(mode=mode):
                def objective(weight, start, stop):
                    ids = torch.arange(start, stop)
                    losses = (weight - ids * .125).square()
                    if mode == "samples":
                        return losses.mean()
                    keep = ids >= (20 if mode == "tokens" else 32)
                    return losses[keep].sum(), int(keep.sum())

                initial = torch.tensor(1.5, requires_grad=True)
                expected = objective(initial, 0, 32)
                if mode != "samples":
                    expected = expected[0] / max(1, expected[1])
                expected.backward()
                updated = (initial - .125 * initial.grad).item()

                def worker(ctx):
                    session = trainer(ctx)
                    seen = []

                    def loss(start, stop):
                        seen.append((start, stop))
                        return objective(session.model.weight.sum(), start, stop)

                    try:
                        row = session.step(32, loss, microbatch_size=4,
                                           normalization="samples" if mode == "samples" else "tokens")
                        visits = seen.copy()
                        weight = session.model.weight.item()
                        other = session.step(32, loss, microbatch_size=4,
                                             normalization="samples" if mode == "samples" else "tokens")
                        self.assertNotIn("partition_hint", other)
                        self.assertEqual(other["allocations"], row["next_allocations"])
                        if ctx.rank == 0:
                            self.assertEqual(ctx._first_batch["allocations"], [20, 12])
                            self.assertIs(ctx._first_batch["partition_applied"], True)
                        return row, visits, weight
                    finally:
                        session.close()

                runs = self.run_pair(worker, remote=mode == "tokens")
                self.assertEqual(runs[0][0], runs[1][0])
                self.assertEqual([p for _, visits, _ in runs for p in visits], [(i, i+4) for i in range(0, 32, 4)])
                for row, _, weight in runs:
                    self.assertEqual(row["allocations"], [20, 12])
                    self.assertTrue(row["partition_hint"]["applied"])
                    self.assertAlmostEqual(weight, updated, places=6)
                    if mode == "masked":
                        self.assertIsNone(row["loss"])
                    else:
                        self.assertAlmostEqual(row["loss"], expected.item(), places=6)

    def test_recheck_the_live_cold_reference_and_report_actual_application(self):
        # The same [40, 24] outcome can be an applied hint or the ordinary
        # cap-aware plan. Only mark the former as a trial in the feedback.
        for caps, expected_applied in (((16, 8), True), ((20, 12), False)):
            def worker(ctx):
                ctx.membership.selection["partition_hint"].update(reference=[48, 16], allocations=[40, 24])
                session = trainer(ctx)
                try:
                    # Use both real CPU autograd workers with the existing
                    # local-pair cap policy selected on Apple M5.
                    session._cold_cpu, session._cold_fill_tail = 1, True
                    row = session.step(64, lambda a, b: session.model.weight.sum(), microbatch_size=caps[ctx.rank])
                    self.assertEqual(row["allocations"], [40, 24])
                    self.assertIs(row["partition_hint"]["applied"], expected_applied)
                    if ctx.rank == 0:
                        self.assertIs(ctx._first_batch["partition_applied"], expected_applied)
                    else:
                        self.assertFalse(ctx._first_batch)
                finally:
                    session.close()

            self.run_pair(worker)

    def test_no_hint_on_probes_fixed_schedules_or_subsequent_trainers(self):
        for change, options, reason in ((dict(source="probe"), {}, "not_training"),
                                        ({}, dict(dynamic=False), "fixed_schedule"),
                                        ({}, dict(first_batch_calibration=True), "incompatible_mode")):
            def worker(ctx):
                ctx.membership.selection.update(change)
                for i in range(2):
                    session = trainer(ctx, **options)
                    try:
                        row = session.step(32, lambda a, b: session.model.weight.sum(), microbatch_size=4)
                        self.assertEqual(row["allocations"], [16, 16])
                        if i:
                            self.assertNotIn("partition_hint", row)
                        else:
                            self.assertEqual(row["partition_hint"], dict(applied=False, reason=reason))
                    finally:
                        session.close()

            self.run_pair(worker)

    def test_disagreeing_hints_skip_the_additional_exchange_on_both_workers(self):
        def worker(ctx):
            if ctx.rank:
                ctx.membership.selection["partition_hint"]["allocations"] = [12, 20]
            session = trainer(ctx)
            try:
                row = session.step(32, lambda a, b: session.model.weight.sum(), microbatch_size=4)
                self.assertEqual(row["allocations"], [16, 16])
                self.assertEqual(row["partition_hint"]["reason"], "worker_disagreement")
            finally:
                session.close()

        self.run_pair(worker)

    def test_empty_step_and_graceful_rejection_on_changed_caps(self):
        for size, caps, reason in ((0, (4, 4), "empty_batch"), (16, (4, 4), "reference_mismatch"),
                                    (32, (None, 4), "missing_caps"), (32, (32, 4), "increased_peak_microbatch")):
            def worker(ctx):
                session = trainer(ctx)
                try:
                    row = session.step(size, lambda a, b: session.model.weight.sum(), microbatch_size=caps[ctx.rank])
                    self.assertEqual(row["allocations"], [size // 2] * 2)
                    self.assertEqual(row["partition_hint"]["reason"], reason)
                finally:
                    session.close()

            self.run_pair(worker)

    def test_invalid_caps_or_batch_are_collective_failures(self):
        for sizes, caps in (((32, 32), (4, -1)), ((None, 32), (4, 4)), ((32, 31), (4, 4))):
            def worker(ctx):
                session = trainer(ctx)
                try:
                    with self.assertRaises(RuntimeError):
                        session.step(sizes[ctx.rank], lambda *_: self.fail("must not train"),
                                     microbatch_size=caps[ctx.rank])
                    self.assertTrue(session._failed)
                finally:
                    session.close()

            self.run_pair(worker)
