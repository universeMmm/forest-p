"""Checkpoint safety, data cursor, optimizer, scheduler and rank-specific randomness."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks._test_support import local_test_store, setUpModule, torch
from forest_p.cluster import ClusterContext, ClusterMembership, ClusterRank, launch
from forest_p.training import Checkpoints, TrainingJob


def model_factory():
    model = torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.Dropout(.4), torch.nn.Linear(8, 1))
    model.register_buffer("updates", torch.tensor(0), persistent=False)
    return model


def optimizer_factory(model):
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01,
                             foreach=False, fused=False)


def poisoned_optimizer(model):
    opt = optimizer_factory(model)

    def corrupt(optimizer, args, kwargs):
        entry = next(iter(optimizer.state.values()))
        entry["nested"] = [{"bad": torch.tensor(float("nan"))}]

    opt.register_step_post_hook(corrupt)
    return opt


def frozen_model():
    model = model_factory()
    model[0].requires_grad_(False)
    return model


def mutating_optimizer(model):
    optimizer = optimizer_factory(model)

    def mutate_base(optimizer, args, kwargs):
        with torch.no_grad():
            model[0].weight.add_(1.)

    optimizer.register_step_post_hook(mutate_base)
    return optimizer


def scheduler_factory(optimizer):
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=.5)


def get_batch(step, start, stop, device):
    inputs = torch.randn(5, 3, generator=torch.Generator().manual_seed(77 + step))
    return inputs[start:stop].to(device), step


def objective(model, batch):
    x, index = batch
    model.updates.add_(1)
    prediction = model(x)
    if index == 1:
        return prediction.sum() * 0., 0
    return (prediction * random.random()).square().sum(), x.size(0)


def recipe(**kwargs):
    return TrainingJob(model_factory, optimizer_factory, get_batch, objective, scheduler_factory=scheduler_factory,
                       batch_size=5, microbatch_size=2, normalization="tokens", seed=42, **kwargs)


def states(result):
    return dict(model=result.model.state_dict(), buffer=result.model.updates,
                optimizer=result.optimizer.state_dict() if result.optimizer else None,
                scheduler=result.scheduler.state_dict() if result.scheduler else None,
                losses=[row["loss"] for row in result.report["history"]],
                allocations=[row["allocations"] for row in result.report["history"]],
                samples=result.report["samples_by_rank"], changes=result.report["dispatch_changes"],
                tokens=result.report["valid_tokens"], updates=result.report["optimizer_steps"])


def worker(ctx, folder, resume):
    torch.set_num_threads(1)
    root = folder if ctx.rank == 0 else folder / "unused"
    checkpoints = Checkpoints(root, "cluster", interval=3, resume=resume)
    job = replace(recipe(steps=5, dynamic=False), microbatch_size=1 + ctx.rank)
    if not resume:
        reference = job.run(ctx)
        torch.save(states(reference), folder / f"expected-{ctx.rank}.pt")
        replace(job, steps=3, checkpoints=checkpoints).run(ctx)
    else:
        resumed = replace(job, checkpoints=checkpoints).run(ctx)
        expected = torch.load(folder / f"expected-{ctx.rank}.pt", weights_only=True)
        torch.testing.assert_close(states(resumed), expected, rtol=0., atol=0.)
        (folder / f"completed-{ctx.rank}").write_text(str(resumed.report["resumed_from_step"]))

    frozen = replace(recipe(steps=5 if resume else 3, dynamic=False,
                            checkpoints=replace(checkpoints, workload="frozen")),
                     model_factory=frozen_model, frozen_base=True)
    full = frozen.run(ctx)
    compact = replace(frozen, checkpoints=replace(frozen.checkpoints, omit_frozen=True,
                                                  workload="frozen-compact"))
    lean = compact.run(ctx)
    torch.testing.assert_close(states(lean), states(full), rtol=0., atol=0.)
    if lean.report["frozen_base"] != full.report["frozen_base"]:
        raise AssertionError("Frozen fingerprints differ across checkpoint formats")
    if resume:
        def mismatch():
            model = frozen_model()
            if ctx.rank:
                model[0].weight.add_(1.)
            return model

        for checked in (frozen, compact):
            try:
                replace(checked, model_factory=mismatch).run(ctx)
            except RuntimeError as exc:
                if "Frozen base mismatch" not in str(exc):
                    raise
            else:
                raise AssertionError("Accepted different frozen parameters across workers")
    else:
        unsafe = replace(job, optimizer_factory=poisoned_optimizer,
                         checkpoints=replace(checkpoints, workload="overflow", interval=1))
        try:
            unsafe.run(ctx)
        except RuntimeError as exc:
            if "Non-finite checkpoint optimizer state" not in str(exc):
                raise
        else:
            raise AssertionError("Every rank must reject the poisoned optimizer snapshot")


class TrainingCheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.config = Checkpoints(self.folder, "masked-v1", interval=2)

    def test_history_counts_new_batches_even_when_an_optimizer_update_is_masked(self):
        rank = ClusterRank(0, 0, 0, "local", "cpu")
        group = ClusterMembership(1, 0, (rank,), selection={"history_key": "test"})
        for target, resume, new_steps in ((2, False, 2), (5, True, 3), (5, True, 0)):
            with self.subTest(target=target, resume=resume):
                ctx = ClusterContext(rank, group, torch.device("cpu"), local_test_store(timeout=5))
                report = recipe(steps=target, checkpoints=replace(self.config, resume=resume)).run(ctx).report
                self.assertEqual(report["optimizer_steps"], target - 1)
                self.assertEqual(report["resumed_from_step"], target - new_steps)
                self.assertEqual(ctx._selection_steps, [new_steps])
                self.assertEqual(bool(ctx._first_batch), not resume)

    def test_valid_digest_does_not_bypass_state_consistency(self):
        job = recipe(steps=2, checkpoints=self.config)
        job.run(device="cpu")
        path, = self.config.folder.glob("*.pt")
        for edit in (lambda d: d["history"][0].update(step=2),
                     lambda d: d["history"][1].update(valid_tokens=-1),
                     lambda d: d["history"][0].update(allocations=[0]),
                     lambda d: d["history"][0].update(loss=float("inf")),
                     lambda d: d["history"][0].update(valid_tokens=0, loss=0.),
                     lambda d: d["rng"].clear(),
                     lambda d: d["nonpersistent"].clear(),
                     lambda d: d["nonpersistent"].update(updates=torch.zeros(1, 1))):
            data = torch.load(path, weights_only=True)
            edit(data)
            bad = path.with_name("modified")
            torch.save(data, bad)
            name = f"{2:020d}-{'9' * 20}-{sha256(bad.read_bytes()).hexdigest()}.pt"
            bad = bad.rename(path.with_name(name))
            try:
                with self.subTest(edit=edit), self.assertRaises(ValueError):
                    replace(job, steps=3, batch=self.fail, checkpoints=replace(self.config, resume=True)).run(device="cpu")
            finally:
                bad.unlink()

    def test_interruption_resumes_data_rng_scheduler_and_optimizer_after_last_commit(self):
        reference = recipe(steps=5).run(device="cpu")

        def interrupt(step, *args):
            if step == 3:
                raise RuntimeError("training interrupted")
            return get_batch(step, *args)

        job = recipe(steps=5, checkpoints=self.config)
        with self.assertRaisesRegex(RuntimeError, "training interrupted"):
            replace(job, batch=interrupt).run(device="cpu")
        self.assertEqual(len(list(self.config.folder.iterdir())), 1)
        received = []

        def replay(step, *args):
            received.append(step)
            return get_batch(step, *args)

        resume = replace(job, batch=replay, checkpoints=replace(self.config, resume=True))
        with patch.object(torch, "load", wraps=torch.load) as loads:
            result = resume.run(device="cpu")
        self.assertTrue(loads.called)
        self.assertTrue(all(call.kwargs.get("weights_only") is True for call in loads.call_args_list))
        self.assertEqual(set(received), {2, 3, 4})
        self.assertEqual(result.report["resumed_from_step"], 2)
        self.assertEqual(result.report["valid_tokens"], 20)
        self.assertEqual(result.report["optimizer_steps"], 4)
        self.assertEqual(result.scheduler.last_epoch, 4)
        torch.testing.assert_close(states(result), states(reference), rtol=0., atol=0.)
        received.clear()
        complete = resume.run(device="cpu")
        self.assertEqual(received, [])
        self.assertEqual(complete.report["resumed_from_step"], 5)
        torch.testing.assert_close(states(complete), states(reference), rtol=0., atol=0.)

    def test_corrupted_latest_recovers_previous_and_leaves_existing_files_untouched(self):
        (self.folder / "notes.pt").write_text("owned by user")
        result = recipe(steps=4, checkpoints=self.config).run(device="cpu")
        latest = self.config.folder / result.report["checkpoint"]
        latest.write_bytes(b"damaged")
        resume = recipe(steps=5, checkpoints=replace(self.config, resume=True))
        recovered = resume.run(device="cpu")
        self.assertEqual(recovered.report["resumed_from_step"], 2)
        torch.testing.assert_close(states(recovered), states(recipe(steps=5).run(device="cpu")), rtol=0., atol=0.)
        self.assertEqual(latest.read_bytes(), b"damaged")
        self.assertEqual((self.folder / "notes.pt").read_text(), "owned by user")
        for file in self.config.folder.glob("*.pt"):
            file.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "No intact checkpoint"):
            resume.run(device="cpu")

    def test_probe_ignores_missing_checkpoint_and_incompatible_run_is_rejected(self):
        resume = recipe(steps=3, checkpoints=replace(self.config, resume=True))
        with resume.probe(device="cpu") as update:
            update(0)
        self.assertFalse(self.config.folder.exists())
        recipe(steps=2, checkpoints=self.config).run(device="cpu")
        with self.assertRaisesRegex(FileExistsError, "already exist"):
            recipe(steps=4, checkpoints=self.config).run(device="cpu")
        for change in (dict(seed=1), dict(batch_size=1), dict(microbatch_size=1), dict(steps=1),
                       dict(scheduler_factory=None)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "configuration differs"):
                replace(resume, **change).run(device="cpu")

    def test_failure_during_publish_leaves_previous_generation_recoverable(self):
        initial = recipe(steps=2, checkpoints=self.config).run(device="cpu")
        resume = recipe(steps=4, checkpoints=replace(self.config, resume=True))
        with patch("forest_p._training_checkpoint.os.link", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                resume.run(device="cpu")
        self.assertEqual([p.name for p in self.config.folder.iterdir()], [initial.report["checkpoint"]])
        self.assertEqual(resume.run(device="cpu").report["resumed_from_step"], 2)

    def test_finite_gradient_overflow_does_not_publish_invalid_weights(self):
        def model():
            layer = torch.nn.Linear(1, 1, bias=False, dtype=torch.float16)
            torch.nn.init.ones_(layer.weight)
            return layer

        checkpoints = replace(self.config, interval=1)
        job = TrainingJob(model, lambda m: torch.optim.SGD(m.parameters(), lr=2.),
                          lambda step, *args: .5 if not step else 40000.,
                          lambda m, scale: m.weight.sum() * scale, batch_size=1, steps=2, checkpoints=checkpoints)
        with self.assertRaisesRegex(ValueError, "Non-finite checkpoint parameter weight"):
            job.run(device="cpu")
        self.assertEqual(len(list(checkpoints.folder.iterdir())), 1)
        result = replace(job, steps=1, checkpoints=replace(checkpoints, resume=True)).run(device="cpu")
        self.assertEqual(result.report["resumed_from_step"], 1)
        self.assertEqual(result.model.weight.item(), 0.)

    def test_nested_nonfinite_optimizer_state_cannot_be_published(self):
        job = replace(recipe(steps=1, checkpoints=self.config), optimizer_factory=poisoned_optimizer)
        with self.assertRaisesRegex(ValueError, "Non-finite checkpoint optimizer state"):
            job.run(device="cpu")
        self.assertEqual(list(self.config.folder.iterdir()), [])

    def test_resume_skips_unsafe_generations_even_with_a_matching_digest(self):
        for field in ("model", "optimizer"):
            with self.subTest(field=field):
                spec = replace(self.config, workload=field)
                saved = recipe(steps=4, checkpoints=spec).run(device="cpu")
                prior, latest = sorted(spec.folder.glob("*.pt"))
                self.assertEqual(latest.name, saved.report["checkpoint"])
                data = torch.load(latest, weights_only=True)
                if field == "model":
                    data["model"]["0.weight"].fill_(float("inf"))
                else:
                    data["optimizer"]["state"][0]["exp_avg"].fill_(float("nan"))
                torch.save(data, latest)
                head = latest.name.rsplit("-", 1)[0]
                latest.rename(latest.with_name(head + "-" + sha256(latest.read_bytes()).hexdigest() + ".pt"))
                resume = recipe(steps=4, checkpoints=replace(spec, resume=True))
                backup = prior.rename(prior.with_suffix(".backup"))
                with self.assertRaisesRegex(ValueError, "Non-finite checkpoint"):
                    resume.run(device="cpu")
                backup.rename(prior)
                recovered = resume.run(device="cpu")
                self.assertEqual(recovered.report["resumed_from_step"], 2)
                self.assertEqual(recovered.report["checkpoint_summary"]["skipped"], {"nonfinite": 1})
                torch.testing.assert_close(states(recovered), states(saved), rtol=0., atol=0.)

    def test_optimizer_overflow_on_restore_cast_is_rejected(self):
        def optimizer(model):
            opt = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9)

            def fp32_momentum(optimizer, args, kwargs):
                optimizer.state[model.weight]["momentum_buffer"] = torch.tensor([[1.e10]])

            opt.register_step_post_hook(fp32_momentum)
            return opt

        job = TrainingJob(lambda: torch.nn.Linear(1, 1, bias=False, dtype=torch.float16),
                          optimizer, lambda *args: None, lambda model, _: model.weight.sum(),
                          batch_size=1, steps=1, checkpoints=self.config)
        job.run(device="cpu")
        with self.assertRaisesRegex(ValueError, "Non-finite checkpoint optimizer state after reload"):
            replace(job, checkpoints=replace(self.config, resume=True)).run(device="cpu")

    def test_alias_targets_must_match_but_mask_and_scheduler_sentinels_are_legal(self):
        def model(param="a", buffer="left"):
            module = torch.nn.Module()
            module.a = torch.nn.Parameter(torch.tensor([1.]))
            module.b = torch.nn.Parameter(torch.tensor([2.]))
            module.c = getattr(module, param)
            module.register_buffer("left", torch.tensor([float("-inf")]))
            module.register_buffer("right", torch.tensor([0.]))
            module.register_buffer("mask", getattr(module, buffer))
            return module

        def scheduler(optimizer):
            schedule = scheduler_factory(optimizer)
            schedule.best = float("-inf")
            return schedule

        job = TrainingJob(model, optimizer_factory, lambda *args: None,
                          lambda m, _: (m.a + m.b + m.c).sum(), steps=1, batch_size=1,
                          scheduler_factory=scheduler, checkpoints=self.config)
        expected = job.run(device="cpu")
        resume = replace(job, checkpoints=replace(self.config, resume=True))
        resumed = resume.run(device="cpu")
        torch.testing.assert_close(resumed.model.state_dict(), expected.model.state_dict())
        self.assertIs(resumed.model.c, resumed.model.a)
        self.assertIs(resumed.model.mask, resumed.model.left)
        self.assertEqual(resumed.scheduler.best, float("-inf"))
        for changed in (lambda: model(param="b"), lambda: model(buffer="right")):
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                replace(resume, model_factory=changed).run(device="cpu")

    def test_compact_checkpoint_omits_all_frozen_aliases_and_requires_exact_mutable_keys(self):
        def tied():
            model = frozen_model()
            model[0].alias = model[0].weight
            return model

        opt = replace(self.config, omit_frozen=True)
        with self.assertRaisesRegex(ValueError, "requires frozen_base"):
            recipe(steps=2, checkpoints=opt)
        job = replace(recipe(steps=2), model_factory=tied, frozen_base=True, checkpoints=opt)
        result = job.run(device="cpu")
        path = opt.folder / result.report["checkpoint"]
        data = torch.load(path, weights_only=True)
        self.assertEqual(set(data["model"]), {"2.weight", "2.bias"})
        resume = replace(job, checkpoints=replace(opt, resume=True), steps=4)
        expected = replace(job, checkpoints=None, steps=4).run(device="cpu")
        torch.testing.assert_close(states(resume.run(device="cpu")), states(expected), rtol=0., atol=0.)
        path = max(opt.folder.glob("*.pt"))
        data = torch.load(path, weights_only=True)
        data["model"].pop("2.bias")
        torch.save(data, path)
        path.rename(path.with_name(path.name.rsplit("-", 1)[0] + "-" + sha256(path.read_bytes()).hexdigest() + ".pt"))
        with self.assertRaisesRegex(ValueError, "Compact checkpoint state keys differ"):
            resume.run(device="cpu")

    def test_last_local_optimizer_hook_cannot_change_frozen_base(self):
        job = replace(recipe(steps=1), model_factory=frozen_model, frozen_base=True,
                      optimizer_factory=mutating_optimizer)
        compact = replace(self.config, omit_frozen=True)
        for checkpoints in (None, compact):
            with self.subTest(checkpoints=checkpoints), self.assertRaisesRegex(RuntimeError, "Frozen base modified"):
                replace(job, checkpoints=checkpoints).run(device="cpu")
        self.assertEqual(list(compact.folder.iterdir()), [])

    def test_failed_frozen_update_keeps_the_previous_compact_checkpoint(self):
        compact = replace(self.config, omit_frozen=True)
        job = replace(recipe(steps=3, dynamic=False), model_factory=frozen_model, frozen_base=True)
        reference = job.run(device="cpu")
        first = replace(job, steps=2, checkpoints=compact).run(device="cpu")
        resume = replace(job, checkpoints=replace(compact, resume=True))
        with self.assertRaisesRegex(RuntimeError, "Frozen base modified"):
            replace(resume, optimizer_factory=mutating_optimizer).run(device="cpu")
        self.assertEqual(list(compact.folder.iterdir()), [compact.folder / first.report["checkpoint"]])
        result = resume.run(device="cpu")
        self.assertEqual(result.report["resumed_from_step"], 2)
        torch.testing.assert_close(states(result), states(reference), rtol=0., atol=0.)

    def test_changed_local_frozen_base_is_rejected_before_restore(self):
        job = replace(recipe(steps=2, checkpoints=self.config), model_factory=frozen_model, frozen_base=True)
        result = job.run(device="cpu")
        self.assertIn("frozen_base", result.report)

        def changed():
            model = frozen_model()
            model[0].weight.add_(1.)
            return model

        with self.assertRaisesRegex(ValueError, "Frozen base mismatch"):
            replace(job, checkpoints=replace(self.config, resume=True), model_factory=changed).run(device="cpu")

    @unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires FileStore")
    def test_two_cpu_workers_resume_in_fresh_processes_including_remainder_rotation(self):
        store = torch.distributed.FileStore(str(self.folder / "store"), -1)
        with patch("forest_p._cluster_membership.discover_local_devices", return_value=("cpu",)):
            for resume in (False, True):
                def host(node):
                    launch(worker, args=(self.folder, resume), prefix=f"job-{resume}", store=store,
                           node_rank=node, num_nodes=2, host=f"host-{node}", timeout_seconds=30)

                with ThreadPoolExecutor(2) as pool:
                    list(pool.map(host, range(2)))
        for rank in range(2):
            self.assertEqual((self.folder / f"completed-{rank}").read_text(), "3")
        self.assertFalse((self.folder / "unused").exists())
        self.assertEqual(list(Checkpoints(self.folder, "overflow").folder.iterdir()), [])
        with self.assertRaisesRegex(ValueError, "topology"):
            recipe(steps=5, dynamic=False, checkpoints=Checkpoints(self.folder, "cluster", resume=True)).run(
                device="cpu")
