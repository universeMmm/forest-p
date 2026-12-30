"""Run a verified series in one process with CPU workers and real FileStores."""
from dataclasses import replace
import gc
from importlib.util import find_spec
import json
import os
import random
import unittest
from unittest.mock import patch
import weakref

from benchmarks._test_support import setUpModule, torch
from forest_p import _selection_history as history, cluster
from forest_p.training import TrainingJob

if __package__:
    from . import test_local_entry as fixture
else:
    import test_local_entry as fixture


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires FileStore")
class LocalSeriesTests(unittest.TestCase):
    setUp = fixture.LocalEntryTests.setUp
    recipe = fixture.LocalEntryTests.recipe

    def series(self, entry, seeds, check):
        py_state, torch_state = random.getstate(), torch.get_rng_state()
        try:
            rows = entry.run_seeds(seeds, check=check)
        finally:
            self.assertEqual(py_state, random.getstate())
            self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
            self.assertTrue(all(not path.parent.exists() for path in self.stores))
        self.assertIsInstance(rows, list)
        self.assertEqual([r["seed"] for r in rows], list(seeds))
        json.dumps(rows, allow_nan=False)
        for row in rows:
            self.assertEqual(row["devices"], ["cpu"])
            self.assertEqual(row["steps"], entry.job.steps)
            self.assertEqual(row["resumed_from_step"], 0)
            self.assertGreater(row["check_seconds"], 0.)
            self.assertGreaterEqual(row["run_seconds"], row["check_seconds"])
            detail = row["selection"]["explanation"]
            self.assertEqual(detail["execution"]["mode"], "inline")
            self.assertGreaterEqual(detail["actual"]["elapsed_seconds"], row["check_seconds"])
        return rows

    def test_masked_microbatches_match_independent_whole_batch_updates_for_each_seed(self):
        # The first batch is fully masked. At step 2 only the tail contributes.
        def batch(step, start, stop, device):
            rows = torch.arange(1, 4, device=device, dtype=torch.float32)[:, None]
            return rows[start:stop], (rows > (3, 0, 2, 0)[step])[start:stop]

        def loss(model, data):
            x, mask = data
            return (model(x)[mask] - .5).square().sum(), int(mask.sum())

        job = TrainingJob(lambda: torch.nn.Linear(1, 1),
                          lambda m: torch.optim.SGD(m.parameters(), lr=.01, momentum=.5),
                          batch, loss, steps=4, batch_size=3, microbatch_size=2,
                          normalization="tokens", seed=31, validate=lambda m: m(torch.ones(1, 1)).item())
        seeds = [53, 0, 101]

        def check(current, result):
            self.assertEqual(os.getpid(), self.pid)
            random.random()
            torch.rand(1)
            with torch.random.fork_rng(devices=[]), torch.inference_mode(False), torch.enable_grad():
                torch.default_generator.manual_seed(current.seed)
                model = torch.nn.Linear(1, 1)
                optimizer = torch.optim.SGD(model.parameters(), lr=.01, momentum=.5)
                for values in ([1., 2., 3.], [3.], [1., 2., 3.]):
                    optimizer.zero_grad(set_to_none=True)
                    (model(torch.tensor(values)[:, None]) - .5).square().mean().backward()
                    optimizer.step()
                torch.testing.assert_close(result.model.state_dict(), model.state_dict())
                torch.testing.assert_close(result.optimizer.state_dict(), optimizer.state_dict())
                self.assertAlmostEqual(result.validation, model(torch.ones(1, 1)).item(), places=6)
            return dict(quality_ok=True, seed=current.seed, prediction=result.validation)

        rows = self.series(job.local("masked"), seeds, check)
        self.assertEqual(job.seed, 31)
        self.assertEqual(len(set(self.stores)), len(seeds))
        self.assertEqual([r["metrics"]["seed"] for r in rows], seeds)
        self.assertEqual(len({r["metrics"]["prediction"] for r in rows}), len(seeds))
        self.assertEqual([(r["optimizer_steps"], r["valid_tokens"]) for r in rows], [(3, 7)] * len(seeds))

    def test_release_previous_training_objects_before_building_the_next_seed(self):
        base = self.recipe()
        previous = []

        def released():
            if previous:
                gc.collect()
                self.assertTrue(all(ref() is None for ref in previous))

        def build():
            released()
            return base.model_factory()

        def check(current, result):
            previous.extend(weakref.ref(obj) for obj in (result, result.model, result.optimizer, result.scheduler))
            return dict(quality_ok=True, values=[result.validation])

        entry = replace(base, model_factory=build).local("dropout", device="cpu")
        rows = self.series(entry, (8, 3), check)
        released()
        self.assertEqual(self.validations, [1, 2])
        self.assertEqual(len(previous), 8)
        for row in rows:
            direct = replace(base, seed=row["seed"]).run(device="cpu")
            self.assertEqual(row["metrics"], dict(quality_ok=True, values=[direct.validation]))
            self.assertEqual(row["optimizer_steps"], base.steps)
            self.assertIsNone(row["valid_tokens"])

    def test_single_seed_detaches_metrics_from_the_callback(self):
        entry = self.recipe().local("detached", device="cpu")
        metrics = dict(quality_ok=True, scores=[])

        def check(current, result):
            metrics["scores"].append(result.validation)
            return metrics

        row, = self.series(entry, [17], check)
        self.assertEqual(self.validations, [1])
        self.assertEqual(row["metrics"], metrics)
        metrics["scores"].clear()
        self.assertEqual(len(row["metrics"]["scores"]), 1)

    def test_cache_and_history_are_separate_for_single_first_and_later_runs(self):
        register = cluster.register_cluster

        def two_slots(*args, **kwargs):
            kwargs["cpu_workers"] = 2
            return register(*args, **kwargs)

        entry = self.recipe().local("reuse", history_dir=self.root / "history",
                                    cache_dir=self.root / "cache", max_probe_fraction=None)
        checked = []

        def check(current, result):
            self.assertNotIn("history_write", result.selection)
            checked.append(result.selection["history_key"])
            return dict(quality_ok=True)

        with patch.object(cluster, "register_cluster", two_slots):
            single = entry.run().selection
            previews = entry.preview_seeds([41, 42, 43])
            self.assertEqual([r["preview"]["source"] for r in previews], ["pending"] * 3)
            rows = self.series(entry, (41, 42, 43), check)
            self.assertEqual(entry.preview()["history_key"], single["history_key"])
        decisions = [r["selection"] for r in rows]
        self.assertEqual([d["source"] for d in decisions], ["measured", "measured", "cache"])
        self.assertEqual([d["history_key"] for d in decisions], checked)
        self.assertEqual([r["preview"]["history_key"] for r in previews], checked)
        self.assertEqual(len(set([single["history_key"], *checked])), 3)
        self.assertEqual(checked[1], checked[2])
        self.assertEqual(len(list(entry.policy.cache_dir.glob("*.json"))), 3)
        self.assertEqual(self.validations, [3, 6, 9, 10])
        if find_spec("sqlite3"):
            self.assertEqual([d["history_write"]["full_calibration"] for d in decisions], [True, True, False])

    def test_failed_checks_abort_before_recording_success_or_starting_the_next_seed(self):
        for failure, kind, message in (("quality", ValueError, "quality_ok"),
                                       ("encoding", ValueError, "JSON"),
                                       ("exception", LookupError, "quality check crashed")):
            with self.subTest(failure=failure):
                entry = self.recipe().local(failure, device="cpu", history_dir=self.root / failure)
                keys = []

                def check(current, result):
                    random.random()
                    torch.rand(1)
                    keys.append(result.selection["history_key"])
                    if find_spec("sqlite3"):
                        snapshot = history.inspect(entry.policy.history_dir, keys[-1], current.steps, [(0,)])
                        self.assertEqual(snapshot["observations"], [])
                    if current.seed == 1:
                        return dict(quality_ok=True)
                    if failure == "quality":
                        return dict(quality_ok=False)
                    if failure == "encoding":
                        return dict(quality_ok=True, model=result.model)
                    raise LookupError("quality check crashed")

                before = len(self.calls)
                with self.assertRaisesRegex(kind, message):
                    self.series(entry, [1, 2, 3], check)
                self.assertEqual(len(self.calls), before + 2)
                self.assertEqual(len(keys), 2)
                if find_spec("sqlite3"):
                    first, failed = [history.inspect(entry.policy.history_dir, key, entry.job.steps, [(0,)])
                                     for key in keys]
                    self.assertEqual(first["observations"][0]["runs"], 1)
                    self.assertEqual(failed["reason"], "recent_failure")
                    record, = failed["observations"]
                    self.assertEqual((record["runs"], record["failures"]), (0, 1))
