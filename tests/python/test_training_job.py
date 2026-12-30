"""Use the same recipe for an independent reference, probes and production workers."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch
from forest_p.cluster import AutoDevices, launch
from forest_p.training import TrainingJob


def transformer_job():
    from examples import train_transformer as example

    return TrainingJob(example.build_model, example.build_optimizer, example.batch, example.loss,
                       steps=3, batch_size=7, microbatch_size=2, validate=example.validate,
                       seed=120, dynamic=False)


def reference(job):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(job.seed)
        model = job.model_factory()
        opt = job.optimizer_factory(model)
        losses = []
        for index in range(job.steps):
            opt.zero_grad(set_to_none=True)
            value = job.loss(model, job.batch(index, 0, job.batch_size, torch.device("cpu")))
            value.backward()
            opt.step()
            losses.append(value.item())
        return model.state_dict(), losses


def cluster_worker(ctx, job, folder):
    torch.set_num_threads(1)
    with job.probe(ctx, folder) as probe:
        probe(0)
    result = job.run(ctx)
    torch.save(dict(weights=result.model.state_dict(), report=result.report,
                    has_optimizer=result.optimizer is not None, validation=result.validation),
               folder / f"result-{ctx.rank}.pt")


class TrainingJobTests(unittest.TestCase):
    def test_unmodified_transformer_matches_unsharded_updates(self):
        job = transformer_job()
        expected, losses = reference(job)
        result = job.run(device="cpu")
        torch.testing.assert_close(result.model.state_dict(), expected, rtol=1.e-6, atol=1.e-6)
        self.assertEqual(result.report["optimizer_steps"], 3)
        self.assertEqual(result.report["devices"], ["cpu"])
        for row, loss in zip(result.report["history"], losses, strict=True):
            self.assertAlmostEqual(row["loss"], loss, places=5)

    def test_probe_wraps_without_consuming_rng_data_validation_or_optimizer_state(self):
        indices, validations = [], []

        def model_factory():
            return torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Dropout(.3), torch.nn.Linear(3, 1).eval())

        def batch(index, start, stop, device):
            indices.append((index, start, stop))
            return torch.randn(5, 3, generator=torch.Generator().manual_seed(index))[start:stop].to(device)

        def validate(model):
            self.assertFalse(torch.is_grad_enabled())
            self.assertTrue(all(not layer.training for layer in model.modules()))
            validations.append(1)
            return float(model(torch.ones(1, 3)).item())

        job = TrainingJob(model_factory, lambda m: torch.optim.AdamW(m.parameters()),
                          batch, lambda m, x: m(x).square().mean() * random.random(),
                          steps=2, batch_size=5, microbatch_size=3, seed=87, validate=validate)
        rng = torch.get_rng_state(), random.getstate()
        first = job.run(device="cpu")
        indices.clear()
        with job.probe(device="cpu") as step:
            for i in range(3):
                step(i)
        self.assertEqual(indices, [(i, a, b) for i in (0, 1, 0) for a, b in ((0, 3), (3, 5))])
        self.assertEqual(len(validations), 1)
        second = job.run(device="cpu")
        self.assertEqual(len(validations), 2)
        self.assertEqual(first.validation, second.validation)
        self.assertTrue(second.model.training)
        self.assertFalse(second.model[2].training)
        self.assertIsNot(first.model, second.model)
        self.assertIsNot(first.optimizer, second.optimizer)
        torch.testing.assert_close(first.model.state_dict(), second.model.state_dict(), rtol=0., atol=0.)
        torch.testing.assert_close(first.optimizer.state_dict(), second.optimizer.state_dict(), rtol=0., atol=0.)
        self.assertTrue(torch.equal(rng[0], torch.get_rng_state()))
        self.assertEqual(rng[1], random.getstate())

    def test_repeated_probe_respects_scheduler_horizon(self):
        schedulers = []

        def make_scheduler(optimizer):
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.01, total_steps=2)
            schedulers.append(scheduler)
            return scheduler

        job = replace(transformer_job(), steps=2, scheduler_factory=make_scheduler)
        with job.probe(device="cpu") as step:
            for index in range(4):
                step(index)
        self.assertEqual(schedulers[0].last_epoch, 2)
        result = job.run(device="cpu")
        self.assertIsNot(result.scheduler, schedulers[0])
        self.assertEqual(result.scheduler.last_epoch, 2)

    def test_sparse_cycle_does_not_skip_or_reorder_real_transformer_batches(self):
        from types import SimpleNamespace
        from forest_p._device_selection import measure_worker

        seen = []
        original = transformer_job()
        lengths = (3,) * 7 + (6,) * 7

        def batch(index, start, stop, device):
            seen.append(index)
            return original.batch(index, start, stop, device)[:, :lengths[index]]

        def variable_loss(model, source):
            target = torch.eye(source.size(1), source.size(2), device=source.device)
            return torch.nn.functional.mse_loss(model(source, target.expand_as(source)), source)

        job = replace(original, batch=batch, loss=variable_loss, steps=len(lengths), microbatch_size=None)
        expected, losses = reference(job)
        seen.clear()
        # Run the actual sampling loop with an in-process CPU worker.
        store = SimpleNamespace(set=lambda *args: None, wait=lambda keys: None)
        ctx = SimpleNamespace(rank=0, world_size=1, store=store, device=torch.device("cpu"))
        policy = AutoDevices(lambda ctx: job.probe(device=ctx.device), job.steps,
                             "indexed-transformer", repeats=5, step_cycle=lengths)
        measure_worker(ctx, policy)
        self.assertEqual(seen, [0, 1, 2, 7, 8, 9])
        seen.clear()
        result = job.run(device="cpu")
        self.assertEqual(seen, list(range(job.steps)))
        self.assertEqual(result.report["optimizer_steps"], job.steps)
        torch.testing.assert_close(result.model.state_dict(), expected, rtol=1.e-6, atol=1.e-6)
        for row, loss in zip(result.report["history"], losses, strict=True):
            self.assertAlmostEqual(row["loss"], loss, places=5)

    def test_failure_restores_caller_rng(self):
        def fail(model, inputs):
            random.random()
            torch.randn(3)
            raise ValueError("invalid input")

        job = replace(transformer_job(), loss=fail)
        cpu, python = torch.get_rng_state(), random.getstate()
        with self.assertRaisesRegex(RuntimeError, "invalid input"):
            with job.probe(device="cpu") as step:
                step(0)
        self.assertTrue(torch.equal(cpu, torch.get_rng_state()))
        self.assertEqual(python, random.getstate())

    def test_token_weighting_and_all_mask_skip(self):
        def batch(step, start, stop, device):
            targets = torch.tensor([[1., 0., 0.], [2., 2., 2.], [0., 0., 0.]], device=device)
            return targets[start:stop] if step == 0 else torch.zeros_like(targets[start:stop])

        def loss(model, targets):
            values = targets[targets != 0]
            return (model.weight - values).square().sum(), values.numel()

        def model_factory():
            m = torch.nn.Linear(1, 1, bias=False)
            torch.nn.init.zeros_(m.weight)
            return m

        job = TrainingJob(model_factory, lambda m: torch.optim.SGD(m.parameters(), lr=1., momentum=.9),
                          batch, loss, steps=2, batch_size=3, microbatch_size=1, normalization="tokens")
        result = job.run(device="cpu")
        self.assertEqual(result.report["valid_tokens"], 4)
        self.assertEqual(result.report["optimizer_steps"], 1)
        self.assertEqual([row["loss"] for row in result.report["history"]], [3.25, None])
        self.assertEqual(result.model.weight.item(), 3.5)

    @unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires FileStore")
    def test_two_spawned_cpu_workers_match_full_batch_after_probe(self):
        job = transformer_job()
        expected, _ = reference(job)
        with TemporaryDirectory() as tmp, patch("forest_p._cluster_membership.discover_local_devices",
                                                return_value=("cpu",)):
            folder = Path(tmp)
            store = torch.distributed.FileStore(str(folder / "store"), -1)

            def host(node):
                launch(cluster_worker, args=(job, folder), prefix="transformer", store=store, timeout_seconds=30,
                       node_rank=node, num_nodes=2, host=f"cpu-{node}")

            with ThreadPoolExecutor(2) as pool:
                list(pool.map(host, range(2)))
            for rank in range(2):
                result = torch.load(folder / f"result-{rank}.pt", map_location="cpu", weights_only=True)
                torch.testing.assert_close(result["weights"], expected, rtol=1.e-6, atol=1.e-6)
                self.assertEqual(result["has_optimizer"], rank == 0)
                self.assertEqual(result["validation"] is not None, rank == 0)
                self.assertEqual(result["report"]["history"][0]["allocations"], [4, 3])

    def test_invalid_configuration(self):
        job = transformer_job()
        for bad in (dict(steps=0), dict(batch_size=True), dict(microbatch_size=-1), dict(loss=None),
                    dict(normalization="mean"), dict(seed=-1), dict(batch=None), dict(dynamic=1)):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                replace(job, **bad)
        with self.assertRaisesRegex(ValueError, "cluster context"):
            job.run(object(), device="cpu")
