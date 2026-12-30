"""Prior observations are separate from the current job and its stopping condition."""
from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch


class QualityPriorTests(unittest.TestCase):
    def setUp(self):
        from benchmarks import quality_prior
        self.prior = quality_prior
        self.cli = quality_prior.decoder
        self.sources = self.cli.source_hashes()
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.args = SimpleNamespace(fixture=self.folder / "input.pt", target_loss=2.5,
                                    validate_every=2, steps=8, batch=2, seed=17)
        # Small, randomly initialized schema for order and RNG isolation tests.
        constructor = patch.object(self.cli.tiny, "TinyDecoder", side_effect=lambda *a, **kw: torch.nn.Linear(1, 1))
        constructor.start()
        self.addCleanup(constructor.stop)
        self.fixture = dict(batch=2, steps=8, seed=17, corpus_sha256=self.cli.train.CORPUS_SHA,
                            train=torch.zeros((8, 2, 129), dtype=torch.uint8),
                            valid=torch.zeros((16, 129), dtype=torch.uint8),
                            weights={"weight": torch.zeros(1, 1), "bias": torch.ones(1)})
        torch.save(self.fixture, self.args.fixture)

    def report(self, seed=3, hit=2, limit=10):
        """Small synthetic worker report. Hit is the first reaching observation."""
        n = hit or limit
        token = lambda k: sha256(f"{seed}-{k}".encode()).hexdigest()
        identity = dict(corpus=self.cli.train.CORPUS_SHA, train=token("train"), initial_weights=token("initial"),
                        valid=self.cli.common.tensor_digest([("valid", self.fixture["valid"])]))
        points = [dict(step=i, tokens=i*256, loss=2.5 if i == hit else 3., seconds=.01, elapsed_seconds=i)
                  for i in [*range(2, n, 2), n]]
        goal = dict(target_loss=2.5, max_steps=limit, validate_every=2, reached=hit is not None,
                    validation_seconds=.01*len(points), training_with_validation_seconds=n,
                    trajectory=points, first_hit_step=hit, first_hit_seconds=hit,
                    first_hit_tokens=hit*256 if hit else None)
        shared = dict(fixture_identity=identity, source_sha256=self.sources, final_weights_sha256=token("final"),
                      samples=n*2, tokens=n*256)
        worker = dict(**shared, rank=0, device="cpu", microbatch_size=2, microbatch_ranges=[[[0, 2]]] * n)
        return dict(**shared, model="TinyDecoder", workload="tiny", precision="float32", norm_layout="legacy",
                    workload_config=self.cli.workload_signature(self.cli.tiny.TINY),
                    parameter_count=self.cli.PARAMETER_COUNTS["tiny"], announce_next_length=False,
                    sequence_length=128, sequence_lengths=[128]*n, batch=2, steps=n, seed=seed,
                    validation=dict(device="cpu", operators="native", tokens=2048, loss=points[-1]["loss"]),
                    optimizer=dict(name="AdamW", lr=self.cli.tiny.LR, steps=n, fused=False, foreach=False),
                    quality_target=goal, training_seconds=n-.01*len(points), workers=[worker],
                    devices=["cpu"], microbatches=[2],
                    history=[dict(step=i+1, allocations=[2], loss=3.) for i in range(n)])

    def store(self, row):
        path = self.folder / f"{row['seed']}.json"
        path.write_text(json.dumps(row))
        return path

    def test_independent_reports_upper_median_and_cap(self):
        paths = [self.store(self.report(i, hit)) for i, hit in enumerate((2, 4, 6, 10))]
        prior = self.prior.estimate(self.args, paths)
        self.assertEqual(prior["expected_steps"], 6)
        self.assertFalse(prior["single_seed"])
        self.assertEqual([row["used_steps"] for row in prior["observations"]], [2, 4, 6, 8])
        self.assertEqual(prior["observations"][-1]["reason"], "capped")
        self.assertEqual(self.prior.estimate(self.args, paths[::-1])["expected_steps"], 6)
        self.assertNotIn(str(self.folder), json.dumps(prior))
        self.assertEqual(self.args.steps, 8)

    def test_unreached_and_off_interval_stop_do_not_shorten_budget(self):
        for hit, reason in ((None, "not_reached"), (3, "off_schedule")):
            observed = self.store(self.report(4, hit, 3))
            result = self.prior.estimate(self.args, [self.store(self.report()), observed])
            self.assertEqual(result["expected_steps"], 8)
            self.assertEqual(result["observations"][1]["reason"], reason)
            self.assertEqual(result["observations"][1]["first_hit_step"], hit)

    def test_allow_barrier_after_check_but_reject_impossible_clocks(self):
        for hit, limit in ((4, 8), (3, 3), (None, 3)):
            row = self.report(hit=hit, limit=limit)
            # Last check and training end use separate clocks in the worker.
            end = row["steps"] + .25
            row["quality_target"]["training_with_validation_seconds"] = end
            row["training_seconds"] += .25
            row["phase_clock"] = dict(training_start=10., training_end=10.+end,
                                      validation_start=11.+end, validation_end=11.+end)
            self.prior.estimate(self.args, [self.store(row)])
            for change in (lambda r: r.update(training_seconds=1.),
                           lambda r: r["quality_target"].update(training_with_validation_seconds=True),
                           lambda r: r["quality_target"].update(validation_seconds=.005),
                           lambda r: r["quality_target"]["trajectory"][0].update(seconds=.005),
                           lambda r: r["quality_target"]["trajectory"][0].update(seconds=0),
                           lambda r: r["phase_clock"].update(training_start=10.1),
                           lambda r: r["phase_clock"].update(validation_start=10.)):
                bad = json.loads(json.dumps(row))
                change(bad)
                with self.subTest(hit=hit, change=change), self.assertRaises(ValueError):
                    self.prior.estimate(self.args, [self.store(bad)])
            # All totals agree, but the last observed validation is after the claimed end.
            del row["phase_clock"]
            row["training_seconds"] -= .5
            row["quality_target"]["training_with_validation_seconds"] -= .5
            with self.assertRaisesRegex(ValueError, "validation times"):
                self.prior.estimate(self.args, [self.store(row)])

    def test_reordering_fixture_keys_does_not_hide_reused_weights_or_consume_rng(self):
        weights = self.fixture["weights"]
        canonical = self.cli.common.tensor_digest(weights.items())
        reordered = dict(reversed(list(weights.items())))
        self.assertNotEqual(canonical, self.cli.common.tensor_digest(reordered.items()))
        torch.save(dict(self.fixture, weights=reordered), self.args.fixture)
        before = torch.get_rng_state()
        self.prior.estimate(self.args, [self.store(self.report())])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        forged = self.report()
        forged["fixture_identity"]["initial_weights"] = canonical
        with self.assertRaisesRegex(ValueError, "independent"):
            self.prior.estimate(self.args, [self.store(forged)])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        for broken in ({"weight": weights["weight"]}, dict(weights, bias=torch.zeros(2))):
            torch.save(dict(self.fixture, weights=broken), self.args.fixture)
            with self.assertRaisesRegex(ValueError, "names or shapes"):
                self.prior.estimate(self.args, [self.store(self.report())])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_reject_same_seed_relabelled_data_and_missing_evidence(self):
        earlier = self.store(self.report())
        repeated = self.report()
        repeated["seed"] += 1
        for paths in ([], [earlier, earlier], [earlier, self.store(repeated)],
                      [self.store(self.report(self.args.seed))], [self.folder / "missing"]):
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                self.prior.estimate(self.args, paths)
        for key, tensors in (("initial_weights", self.fixture["weights"].items()),
                             ("train", [("train", self.fixture["train"])])):
            forged = self.report()
            forged["fixture_identity"][key] = self.cli.common.tensor_digest(tensors)
            with self.assertRaisesRegex(ValueError, "independent"):
                self.prior.estimate(self.args, [self.store(forged)])

    def test_reject_changed_task_and_incomplete_training(self):
        for change in (lambda r: r.update(source_sha256={}), lambda r: r.update(precision="float16"),
                       lambda r: r["fixture_identity"].update(valid="0"*64),
                       lambda r: r["fixture_identity"].update(corpus="0"*64),
                       lambda r: r["optimizer"].update(lr=.1), lambda r: r["optimizer"].update(steps=1),
                       lambda r: r.update(batch=1), lambda r: r.update(sequence_lengths=[64, 128]),
                       lambda r: r["quality_target"].update(target_loss=2.1),
                       lambda r: r["quality_target"].update(validate_every=4),
                       lambda r: r["quality_target"].update(first_hit_step=1),
                       lambda r: r["quality_target"].update(reached=1),
                       lambda r: r["workers"][0]["microbatch_ranges"].pop(),
                       lambda r: r["workers"][0].update(samples=5),
                       lambda r: r["history"][0].update(loss=float("nan")),
                       lambda r: r["quality_target"]["trajectory"].clear()):
            row = self.report()
            change(row)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.prior.estimate(self.args, [self.store(row)])

    def test_invalid_json_and_schedule(self):
        path = self.store(self.report())
        for data in ("{}", '{"a":1,"a":1}', '[]', '{"a":1e900}', 'bad json'):
            path.write_text(data)
            with self.assertRaises(ValueError):
                self.prior.estimate(self.args, [path])
        path = self.store(self.report())
        for key, value in (("lengths", [128]), ("fixture", None), ("num_nodes", 2), ("target_loss", None)):
            with patch.object(self.args, key, value, create=True), self.assertRaises(ValueError):
                self.prior.estimate(self.args, [path])

    def test_cli_preserves_limit_and_does_not_pass_paths_to_workers(self):
        from forest_p import cluster
        path = self.store(self.report())
        flags = ["scaling", "--fixture", str(self.args.fixture), "--steps", "8", "--batch", "2", "--seed", "17",
                 "--mode", "cluster", "--device-policy", "auto", "--target-loss", "2.5", "--validate-every", "2",
                 "--output", str(self.folder / "new.json"), "--prior-quality", str(path)]
        with patch("sys.argv", flags), patch.object(cluster, "launch") as launch:
            self.cli.main()
        args, = launch.call_args.kwargs["args"]
        policy = launch.call_args.kwargs["device_selection"]
        self.assertEqual((args.steps, policy.steps, policy.expected_steps), (8, 8, 2))
        self.assertIsNone(args.prior_quality)
        self.assertTrue(args.quality_prior["single_seed"])
        self.assertEqual(args.quality_prior["observations"][0]["sha256"], sha256(path.read_bytes()).hexdigest())
        for extra in (["--prior-quality", str(path)], ["--expected-steps", "4"], ["--length-cycle", "128"]):
            with (patch("sys.argv", flags+extra), patch.object(cluster, "launch") as blocked,
                  redirect_stderr(StringIO()), self.assertRaises(SystemExit)):
                self.cli.main()
            blocked.assert_not_called()

    def test_manual_estimate_respects_first_possible_validation(self):
        from forest_p import cluster
        args = ["scaling", "--fixture", str(self.args.fixture), "--steps", "8", "--batch", "2", "--seed", "17",
                "--mode", "cluster", "--device-policy", "auto", "--target-loss", "2.5", "--validate-every", "2",
                "--output", str(self.folder / "new.json")]
        for estimate in ("1", "9"):
            with (patch("sys.argv", [*args, "--expected-steps", estimate]), patch.object(cluster, "launch") as launch,
                  redirect_stderr(StringIO()), self.assertRaises(SystemExit)):
                self.cli.main()
            launch.assert_not_called()
        with patch("sys.argv", [*args, "--expected-steps", "3"]), patch.object(cluster, "launch") as launch:
            self.cli.main()
        policy = launch.call_args.kwargs["device_selection"]
        self.assertEqual((policy.expected_steps, policy.steps), (3, 8))
