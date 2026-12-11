"""Real CPU grouped training, with deterministic transport clocks and mapped-slot fixtures."""
from concurrent.futures import ThreadPoolExecutor
from threading import local
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks._test_support import local_test_store, setUpModule, torch
from forest_p import _quantized_weight as codec, _weight_link, hybrid


GROUPS = [[0, 1], [2, 3]]
NODES = (0, 0, 1, 1)
VALUES = 1 << 19
SIZE = 2 * VALUES * 4


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), 'requires torch.distributed Store')
class GroupedBlock8Tests(unittest.TestCase):
    def setUp(self):
        if _weight_link._optional_numpy() is None:
            self.skipTest('block8 needs NumPy')

    def collective(self, case):
        shared = local_test_store(timeout=15)
        lane = local()
        slots = {rank: SimpleNamespace(buf=bytearray(SIZE), size=SIZE) for rank in range(4)}
        original_commit = codec.QuantizedWeightLink.commit
        trace = []

        class Store:
            def __getattr__(self, name):
                return getattr(shared, name)

            def get(self, key):
                data = shared.get(key)
                if '/result/' in key:
                    lane.seconds += len(data) / 1_100_000
                return data

        class Trainer(hybrid.HybridTrainer):
            def _exchange(self, phase, make, combine):
                self.phase = phase
                return super()._exchange(phase, make, combine)

            def _load(self, data):
                if case == 'apply-failure' and self.phase == '3' and self.rank == 3:
                    raise ValueError('injected block8 application error')
                return super()._load(data)

        def discover(store, prefix, rank, world, weights, grads, *, group_fallback):
            self.assertTrue(group_fallback)
            self.assertEqual((world, weights, grads), (4, SIZE, SIZE))
            memory = hybrid._HostMemory(rank, store)
            memory.slots = {r: slots[r] for r in GROUPS[rank//2]}
            return GROUPS, memory

        def commit(link, frame, data):
            trace.append((lane.rank, frame['phase'], frame['mode']))
            return original_commit(link, frame, data)

        seed = torch.Generator().manual_seed(43189)
        base = torch.randn(VALUES, generator=seed, dtype=torch.float32)*.15

        def worker(rank):
            lane.rank, lane.seconds = rank, 1.0
            first = torch.nn.Parameter(base.clone())
            if case == 'init-alias' and rank == 3:
                second = torch.nn.Parameter(first.detach())
            elif case == 'late-alias':
                second = torch.nn.Parameter(base*.77 + .013)
            else:
                second = torch.nn.Parameter(base.clone())
            model = torch.nn.ParameterDict({'first': first, 'second': second})
            optimizer = torch.optim.AdamW([dict(params=[first]), dict(params=[second])], lr=.0007,
                                          foreach=False, fused=False) if rank == 0 else None
            trainer = Trainer(model, optimizer, Store(), rank=rank, world_size=4, device='cpu',
                              prefix='qa-block8', dynamic=False, _cluster_nodes=NODES,
                              approximate_weights=case != 'ordinary-exact')
            try:
                expected = case not in ('init-alias', 'ordinary-exact')
                self.assertIs(trainer._block8_active, expected)
                if trainer._weight_link is not None:
                    self.assertEqual(isinstance(trainer._weight_link, codec.QuantizedWeightLink), expected)
                    # Seed two full downlink observations from the real Store body reads.
                    trainer._weight_link._retry_at = 2

                def loss(start, stop):
                    scale = (start+stop) / 128
                    return (first - scale).square().mean() + (second - scale).square().mean()

                if rank == 0 and case == 'corrupt-packet':
                    publish = trainer._group_weight_put

                    def corrupt(store, key, header, data, **kwargs):
                        if key.endswith('/3/result') and 'error' not in header:
                            self.assertEqual(header['weight_frame']['mode'], codec.MODE)
                            data = data[:-1] + bytes([data[-1] ^ 1])
                        return publish(store, key, header, data, **kwargs)

                    trainer._group_weight_put = corrupt
                reports = [trainer.step(32, loss, microbatch_size=8) for _ in range(3)]
                self.assertEqual([r['weight_wire']['mode'] == codec.MODE for r in reports],
                                 [False, False, expected])
                if case in ('apply-failure', 'corrupt-packet', 'late-alias'):
                    expected_error = {'apply-failure': 'injected block8 application error',
                                      'corrupt-packet': 'Payload checksum mismatch',
                                      'late-alias': codec.LAYOUT_ERROR}[case]
                    if case == 'late-alias':
                        self.assertFalse(torch.equal(first, second))
                        original_storage = second.untyped_storage().data_ptr()
                        if rank == 3:
                            second.data = first.detach()
                            self.assertNotEqual(original_storage, second.untyped_storage().data_ptr())
                        if rank == 0:
                            prior_weights = trainer._weights()
                            prior_updates = [int(optimizer.state[p]['step']) for p in (first, second)]
                            self.assertEqual(prior_updates, [3, 3])
                    with self.assertRaisesRegex(RuntimeError, expected_error) as caught:
                        trainer.step(32, loss, microbatch_size=8)
                    if case == 'late-alias' and rank == 0:
                        self.assertEqual(trainer._weights(), prior_weights)
                        self.assertEqual([int(optimizer.state[p]['step']) for p in (first, second)], prior_updates)
                    self.assertEqual(trainer.report()['steps'], 3)
                    with self.assertRaisesRegex(RuntimeError, 'failed'):
                        trainer.step(32, loss)
                    if trainer._weight_link is not None:
                        self.assertIsNone(trainer._weight_link._previous)
                        self.assertIsNone(trainer._weight_link.residual)
                    return str(caught.exception)
                if case == 'uniform-freeze':
                    second.requires_grad_(False)
                if rank == 0 and case in ('optimizer-subset', 'zero-lr'):
                    group = optimizer.param_groups[1]
                    if case == 'optimizer-subset':
                        group['params'] = []
                    else:
                        group['lr'] = 0
                previous = second.detach().clone()
                if rank == 0 and expected:
                    self.assertTrue(bool(trainer._weight_link.residual.any()))
                fourth = trainer.step(32, loss, microbatch_size=8)
                wire = fourth['weight_wire']
                self.assertNotEqual(wire['mode'], codec.MODE)
                if expected:
                    self.assertEqual(wire['mode'], 'raw')
                    self.assertEqual(wire['reason'], 'block8_eligibility_changed')
                    if trainer._weight_link is not None:
                        self.assertIsNone(trainer._weight_link.residual)
                if case in ('optimizer-subset', 'zero-lr', 'uniform-freeze'):
                    self.assertTrue(torch.equal(previous, second))
                return hybrid._tensor_bytes(first), hybrid._tensor_bytes(second)
            finally:
                trainer.close()

        with (patch.object(hybrid, '_discover_host_memory', discover),
              patch.object(hybrid, 'time', SimpleNamespace(perf_counter=lambda: lane.seconds)),
              patch.object(codec.QuantizedWeightLink, 'commit', commit),
              ThreadPoolExecutor(max_workers=4) as pool):
            rows = list(pool.map(worker, range(4)))
        self.assertEqual(len(set(rows)), 1)
        self.assertEqual(shared.num_keys(), 0)
        if case in ('apply-failure', 'corrupt-packet', 'late-alias'):
            self.assertEqual(sorted(trace), [(rank, phase, mode) for rank in (0, 2)
                                              for phase, mode in [('0', 'raw'), ('1', 'raw'), ('2', codec.MODE)]])

    def test_alias_and_ordinary_exact_do_not_negotiate(self):
        for case in ('init-alias', 'ordinary-exact'):
            with self.subTest(case=case):
                self.collective(case)

    def test_group_keeps_exact_fallback_for_optimization_changes(self):
        for case in ('optimizer-subset', 'zero-lr', 'uniform-freeze'):
            with self.subTest(case=case):
                self.collective(case)

    def test_failed_quantized_generation_never_commits(self):
        for case in ('apply-failure', 'corrupt-packet', 'late-alias'):
            with self.subTest(case=case):
                self.collective(case)

    def test_offset_buffers_and_unsupported_optimizers_are_ineligible(self):
        raw = bytearray(64)
        first = torch.nn.Parameter(torch.frombuffer(raw, dtype=torch.float32, count=8, offset=0))
        overlaps = torch.nn.Parameter(torch.frombuffer(raw, dtype=torch.float32, count=8, offset=4))
        offset = torch.nn.Parameter(torch.zeros(9)[1:])
        self.assertTrue(codec.parameters_safe_layout(torch, [first]))
        self.assertFalse(codec.parameters_safe_layout(torch, [first, overlaps]))
        self.assertFalse(codec.parameters_safe_layout(torch, [offset]))
        optimizer = torch.optim.AdamW([first], lr=.0007, foreach=False, fused=False)
        self.assertTrue(codec.optimizer_eligible(torch, optimizer, [first]))
        for name, value in [('lr', 0), ('lr', float('inf')), ('lr', float('nan')), ('lr', torch.tensor(.01)),
                            ('amsgrad', True), ('foreach', True), ('fused', True), ('differentiable', True)]:
            with self.subTest(name=name, value=value), patch.dict(optimizer.param_groups[0], {name: value}):
                self.assertFalse(codec.optimizer_eligible(torch, optimizer, [first]))


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
