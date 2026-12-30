"""First-observed quality timing, deterministic validation and collective stopping."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks._test_support import local_test_store, setUpModule, torch


class QualityTargetTests(unittest.TestCase):
    def setUp(self):
        from benchmarks import hybrid_decoder_scaling as cli
        self.cli = cli
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.flags = ["scaling", "--batch", "2", "--steps", "3", "--seed", "907",
                      "--length-cycle", "8,12,16", "--microbatches", "1", "--cpu-threads", "1",
                      "--fixture", str(self.path / "input.pt")]
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(907)
            data = dict(batch=2, steps=3, seed=907, corpus_sha256=cli.train.CORPUS_SHA,
                        train=torch.randint(65, (3, 2, 129), dtype=torch.uint8),
                        valid=torch.randint(65, (16, 129), dtype=torch.uint8),
                        weights=cli.tiny.TinyDecoder(65, enabled=True).state_dict())
            torch.save(data, self.path / "input.pt")

    def native(self, name, *extra):
        out = self.path / f"{name}.json"
        with patch("sys.argv", [*self.flags, "--output", str(out), *extra]), redirect_stdout(StringIO()):
            self.cli.main()
        return json.loads(out.read_bytes())

    def test_full_budget_and_off_interval_final_check_do_not_change_updates(self):
        baseline = self.native("ordinary")
        measured = self.native("target", "--target-loss", "0", "--validate-every", "2")
        self.assertNotIn("quality_target", baseline)
        for key in ("steps", "tokens", "history", "source_sha256", "fixture_identity",
                    "optimizer", "final_weights_sha256", "validation"):
            self.assertEqual(measured[key], baseline[key], key)
        goal = measured["quality_target"]
        self.assertFalse(goal["reached"])
        for name in ("first_hit_step", "first_hit_tokens", "first_hit_seconds"):
            self.assertIsNone(goal[name])
        self.assertEqual([(row["step"], row["tokens"]) for row in goal["trajectory"]], [(2, 40), (3, 72)])
        self.assertEqual(goal["trajectory"][-1]["loss"], baseline["validation"]["loss"])
        self.assertGreater(goal["validation_seconds"], 0)
        self.assertAlmostEqual(goal["training_with_validation_seconds"],
                               measured["training_seconds"] + goal["validation_seconds"])

    def test_native_stops_at_first_qualifying_check_even_on_exact_threshold(self):
        reference = self.native("observe", "--target-loss", "0", "--validate-every", "2")
        target = reference["quality_target"]["trajectory"][0]["loss"]
        early = self.native("early", "--target-loss", str(target), "--validate-every", "2")
        self.assertEqual(early["fixture_identity"], reference["fixture_identity"])
        self.assertEqual(early["history"], reference["history"][:2])
        self.assertEqual((early["steps"], early["optimizer"]["steps"], early["samples"]), (2, 2, 4))
        self.assertEqual(early["sequence_lengths"], [8, 12])
        self.assertEqual(early["tokens"], 40)
        self.assertEqual(early["validation"]["loss"], target)
        goal = early["quality_target"]
        self.assertTrue(goal["reached"])
        self.assertEqual(goal["max_steps"], 3)
        self.assertEqual((goal["first_hit_step"], goal["first_hit_tokens"]), (2, 40))
        self.assertEqual(goal["first_hit_seconds"], goal["trajectory"][0]["elapsed_seconds"])
        self.assertGreater(goal["first_hit_seconds"], goal["validation_seconds"])

    def test_cpu_validation_preserves_training_rng_and_propagates_nonfinite_failure(self):
        store = local_test_store()
        args = SimpleNamespace(rank=0, target_loss=1., steps=2, validate_every=1, batch=1)
        root = self.cli.QualityTarget(args, store)
        args.rank = 1
        peer = self.cli.QualityTarget(args, store)
        model = self.cli.tiny.TinyDecoder(65, enabled=True)
        before = torch.get_rng_state()
        with patch.object(self.cli, "loss_on", return_value=torch.tensor(float("nan"))):
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                root.check(1, 8, model, None, 0.)
        with self.assertRaisesRegex(RuntimeError, "validation failed"):
            peer.check(1, 8, None, None, 0.)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(model.training)
        self.assertIsNot(model, root.replica)
        self.assertFalse(root.replica.training)
        self.assertTrue(all(not b.enabled for b in root.replica.blocks))

    @unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires CPU Store")
    def test_selection_cache_is_isolated_and_probes_never_check_targets(self):
        from copy import deepcopy
        from forest_p import cluster

        output = self.path / "selected.json"
        flags = [*self.flags, "--mode", "cluster", "--device-policy", "auto", "--output", str(output)]

        def options(*extra):
            with patch("sys.argv", [*flags, *extra]), patch.object(cluster, "launch") as captured:
                self.cli.main()
            return captured.call_args.kwargs

        target = ["--target-loss", "100", "--validate-every", "2"]
        candidate = options(*target)
        policy = candidate["device_selection"]
        for changes in ([], [*target, "--seed", "908"], [*target, "--validate-every", "1"],
                        [*target, "--target-loss", "90"]):
            self.assertNotEqual(policy.workload, options(*changes)["device_selection"].workload)
        args, = candidate["args"]
        rank = cluster.ClusterRank(0, 0, 0, "host", "cpu")

        def context(source):
            membership = cluster.ClusterMembership(1, 0, (rank,), selection=dict(
                source=source, selected_ranks=[0], roster=[{}]))
            return cluster.ClusterContext(rank, membership, torch.device("cpu"), local_test_store())

        with (patch.object(self.cli.QualityTarget, "check", side_effect=AssertionError("probe validated")),
              policy.probe(context("probe"), deepcopy(args)) as step):
            for index in range(policy.repeats + 1):
                step(index)
        self.assertFalse(output.exists())
        with redirect_stdout(StringIO()):
            self.cli.cluster_worker(context("budget"), args)
        actual = json.loads(output.read_bytes())
        expected = self.native("direct", *target)
        for field in ("steps", "tokens", "fixture_identity", "validation", "optimizer"):
            self.assertEqual(actual[field], expected[field], field)

    @unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires FileStore")
    def test_explicit_pair_uses_one_decision_and_no_extra_update(self):
        from forest_p import cluster
        output = self.path / "paired.json"
        flags = [*self.flags, "--mode", "cluster", "--device-policy", "auto", "--fixed-ranks", "0", "1",
                 "--target-loss", "100", "--validate-every", "2", "--output", str(output)]
        with patch("sys.argv", flags), patch.object(cluster, "launch") as captured:
            self.cli.main()
        args, = captured.call_args.kwargs["args"]
        selection = captured.call_args.kwargs["device_selection"]
        store = torch.distributed.FileStore(str(self.path / "store"), -1)

        def host(node):
            return cluster.launch(self.cli.cluster_worker, args=(args,), prefix="quality", store=store,
                                  node_rank=node, num_nodes=2, host=f"host-{node}", timeout_seconds=30,
                                  device_selection=selection)

        with (patch("forest_p._cluster_membership.discover_local_devices", return_value=("cpu",)),
              ThreadPoolExecutor(2) as pool):
            views = list(pool.map(host, (0, 1)))
        self.assertEqual([m.world_size for m in views], [2, 2])
        result = json.loads(output.read_bytes())
        self.assertEqual(result["device_selection"]["source"], "manual")
        self.assertEqual(result["steps"], 2)
        self.assertEqual(result["quality_target"]["first_hit_tokens"], 40)
        self.assertEqual([len(w["microbatch_ranges"]) for w in result["workers"]], [2, 2])
        self.assertEqual(sum(w["tokens"] for w in result["workers"]), 40)
        self.assertEqual(len({w["final_weights_sha256"] for w in result["workers"]}), 1)
        self.assertEqual(result["remote_weight_read_coverage"]["by_rank"][0]["expected_steps"], 2)
        reference = self.native("reference", "--target-loss", "100", "--validate-every", "2")
        self.assertEqual(result["fixture_identity"], reference["fixture_identity"])
        self.assertAlmostEqual(result["validation"]["loss"], reference["validation"]["loss"], delta=2e-4)

    def test_cli_rejects_invalid_quality_settings(self):
        for extra in (["--target-loss", "1"], ["--validate-every", "2"],
                      ["--target-loss", "nan", "--validate-every", "1"],
                      ["--target-loss", "-1", "--validate-every", "1"],
                      ["--target-loss", "1", "--validate-every", "0"],
                      ["--target-loss", "1", "--validate-every", "1", "--make-fixture"]):
            with self.subTest(extra=extra), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.native("invalid", *extra)
