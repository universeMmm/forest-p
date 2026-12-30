"""Exercise the benchmark's managed Linux worker through its normal CLI."""
from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import Mock, patch

from benchmarks._test_support import local_test_store, setUpModule, torch


class CpuCapacityTests(unittest.TestCase):
    def test_probe_checks_other_threads_before_reducing_the_cpu_budget(self):
        from forest_p.hybrid import _cpu_capacity

        os_api = Mock()
        os_api.getpid.return_value = 17
        masks = {17: {0, 1, 2, 3}, 18: {2, 3}}
        os_api.sched_getaffinity.side_effect = masks.__getitem__
        with patch("forest_p.hybrid.os", os_api):
            self.assertEqual(_cpu_capacity(4), 4)
            os_api.listdir.assert_not_called()

            masks[17] = {0}
            os_api.listdir.return_value = ["17", "18"]
            self.assertEqual(_cpu_capacity(4), 3)
            os_api.listdir.side_effect = [["17", "18"], ["17", "18", "19"]]
            self.assertIsNone(_cpu_capacity(4))
            os_api.sched_getaffinity.side_effect = PermissionError()
            self.assertIsNone(_cpu_capacity(4))


@unittest.skipUnless(torch is not None, "requires PyTorch benchmark imports")
class DecoderPhysicalTopologyTests(unittest.TestCase):
    def test_requires_distinct_matching_hosts_and_work_on_every_rank(self):
        from benchmarks.hybrid_decoder_scaling import verify_physical_topology
        from forest_p.cluster import ClusterRank

        members = (ClusterRank(0, 0, 0, "mac", "mps"), ClusterRank(1, 1, 0, "mac", "cpu"),
                   ClusterRank(2, 0, 1, "ubuntu", "cpu"), ClusterRank(3, 0, 2, "windows", "cuda:0"),
                   ClusterRank(4, 1, 2, "windows", "cpu"))
        workers = [dict(rank=member.rank, local_rank=member.local_rank, node_rank=member.node_rank,
                        device=member.device, host_id=sha256(member.host.encode()).hexdigest(),
                        microbatch_ranges=[[[member.rank, member.rank + 1]]]) for member in members]
        topology = verify_physical_topology(workers, members, 3, 1)
        self.assertEqual([node["ranks"] for node in topology], [[0, 1], [2], [3, 4]])
        self.assertEqual(len({node["host_id"] for node in topology}), 3)

        collocated = workers[:2] + [dict(workers[2], host_id=workers[0]["host_id"])] + workers[3:]
        with self.assertRaisesRegex(ValueError, "does not match its registered node"):
            verify_physical_topology(collocated, members, 3, 1)
        duplicate = members[:2] + (ClusterRank(2, 0, 1, "mac", "cpu"),) + members[3:]
        with self.assertRaisesRegex(ValueError, "requires 3 distinct hosts"):
            verify_physical_topology(collocated, duplicate, 3, 1)
        idle = workers[:3] + [dict(workers[3], microbatch_ranges=[[]])] + workers[4:]
        with self.assertRaisesRegex(ValueError, "did not process a shard"):
            verify_physical_topology(idle, members, 3, 1)
        changed_device = workers[:3] + [dict(workers[3], device="cpu")] + workers[4:]
        with self.assertRaisesRegex(ValueError, "Rank 3 host or device receipt does not match"):
            verify_physical_topology(changed_device, members, 3, 1)

    def test_expected_mixed_roster_counts_devices_and_requires_acknowledged_compute(self):
        from benchmarks.hybrid_decoder_scaling import verify_acknowledged_compute, verify_device_mix

        expected = ("mps", "cpu", "cpu", "cuda", "cpu")
        devices = ("mps", "cpu", "cpu", "cuda:0", "cpu")
        self.assertEqual(verify_device_mix(devices, expected), {"cpu": 3, "cuda": 1, "mps": 1})
        for discovered in (("cpu",) * 5, (*devices, "cpu"), ("cuda:0", *devices[1:])):
            with self.subTest(discovered=discovered):
                with self.assertRaisesRegex(ValueError, "roster does not match --expect-devices"):
                    verify_device_mix(discovered, expected)

        committed = dict(times_s=[.01, .02, .03, .04, .05])
        verify_acknowledged_compute([committed, committed], len(devices))
        for seconds in (0., -.01, float("nan"), float("inf"), True, None):
            with self.subTest(seconds=seconds):
                with self.assertRaisesRegex(ValueError, "Rank 3 has invalid compute time at update 2"):
                    verify_acknowledged_compute([committed, dict(times_s=[.01, .02, .03, seconds, .05])], len(devices))
        with self.assertRaisesRegex(ValueError, "Missing per-rank compute timings at update 2"):
            verify_acknowledged_compute([committed, dict(times_s=[.01])], len(devices))

    def test_expected_device_flag_requires_physical_cluster_and_canonicalizes_roster(self):
        from benchmarks import hybrid_decoder_scaling as cli
        from forest_p import cluster

        with TemporaryDirectory() as td:
            base = ["scaling", "--mode", "cluster", "--num-nodes", "3", "--master-port", "12345",
                    "--store-prefix", "mixed-decoder", "--cpu-threads", "1", "--output", str(Path(td, "result.json"))]
            for flags, error in ((["--expect-devices", "mps,cpu,cpu,cuda,cpu"], "requires --verify-physical-hosts"),
                                 (["--verify-physical-hosts", "--expect-devices", "cpu,cuda:0"],
                                  "accepts only cpu, mps and cuda")):
                with (self.subTest(flags=flags), patch("sys.argv", [*base, *flags]),
                      patch.object(cluster, "launch") as launch, redirect_stderr(StringIO()) as errors):
                    with self.assertRaises(SystemExit):
                        cli.main()
                    self.assertIn(error, errors.getvalue())
                    launch.assert_not_called()
            with (patch("sys.argv", [*base, "--verify-physical-hosts", "--expect-devices", "mps,cpu,cpu,cuda,cpu"]),
                  patch.object(cluster, "launch") as launch):
                cli.main()
            self.assertEqual(launch.call_args.kwargs["args"][0].expect_devices, ["cpu", "cpu", "cpu", "cuda", "mps"])


@unittest.skipUnless(torch is not None, "requires PyTorch benchmark imports")
class DecoderFixtureWorkloadTests(unittest.TestCase):
    def test_sparse_probe_uses_the_same_rng_rows_with_or_without_a_fixture(self):
        from benchmarks import hybrid_decoder_scaling as cli

        args = SimpleNamespace(workload="tiny", seed=7, steps=20, batch=2, data=Mock(), fixture=None)
        text = "".join(map(chr, range(32, 97))) * 500
        rows = [0, 1, 2, 7, 12, 19]
        model = SimpleNamespace(state_dict=lambda: {"weight": torch.rand(2)})
        with (torch.random.fork_rng(devices=[]), patch.object(cli.train, "checked_data", return_value=text),
              patch.object(cli.tiny, "TinyDecoder", return_value=model)):
            full = cli.make_fixture(args)
            generated = cli._probe_fixture(args, rows)
        args.fixture = Path("fixture.pt")
        with patch.object(cli.torch, "load", return_value=full):
            loaded = cli._probe_fixture(args, rows)
        for sample in (generated, loaded):
            self.assertEqual(sample["steps"], len(rows))
            self.assertTrue(torch.equal(sample["train"], full["train"][rows]))
            self.assertTrue(torch.equal(sample["valid"], full["valid"]))
            self.assertTrue(torch.equal(sample["weights"]["weight"], full["weights"]["weight"]))

    def test_probe_sends_each_selected_row_once_and_announces_the_actual_next_step(self):
        from benchmarks import hybrid_decoder_scaling as cli

        def compute_step(trainer, rank, batch, compute, cap, *, length, following):
            return compute(0, batch), length, following

        cycle = [16] * 7 + [128] * 7
        for steps, indices in ((28, [0, 1, 2, 7, 8, 9]), (2, [0, 1, 0, 1, 0, 1])):
            args = SimpleNamespace(length_cycle=",".join(map(str, cycle)), lengths=(cycle * 2)[:steps],
                                   microbatches=[8], schedule="dynamic", steps=steps, batch=2,
                                   announce_next_length=True, fixture=Path("fixture.pt"))
            context = SimpleNamespace(rank=0, world_size=2, devices=[SimpleNamespace(device="cpu")] * 2,
                                      device=torch.device("cpu"), _cpu_thread_budget=1, store=Mock(), trainer=Mock())
            raw = torch.arange(steps, dtype=torch.uint8)[:, None, None].expand(steps, 2, 129)
            with (self.subTest(steps=steps), patch.object(cli, "fixture", return_value=dict(train=raw, weights={})),
                  patch.object(cli.tiny, "TinyDecoder"), patch.object(torch.optim, "AdamW"),
                  patch.object(torch, "set_float32_matmul_precision"),
                  patch.object(cli, "share_tokens", side_effect=lambda store, rank, key, data, shape: data) as send,
                  patch.object(cli, "measured_trainer_step", side_effect=compute_step),
                  patch.object(cli, "loss_on", side_effect=lambda model, batch: batch),
                  cli.decoder_probe(context, args) as update):
                self.assertEqual(cli._probe_schedule(args)[1], indices)
                sent, shape = send.call_args.args[-2:]
                self.assertEqual(shape, (len(set(indices)), 2, 129))
                self.assertTrue(torch.equal(sent, raw[sorted(set(indices))]))
                for index in indices:
                    batch, length, following = update(index)
                    self.assertEqual(length, args.lengths[index])
                    self.assertEqual(following, args.lengths[index + 1] if index + 1 < steps else None)
                    self.assertTrue(torch.equal(batch, raw[index, :, :length + 1].long()))
            context.trainer.return_value.close.assert_called_once_with()

    def test_full_length_presets_cover_distinct_collective_sizes(self):
        from benchmarks import hybrid_decoder_scaling as cli
        from forest_p import _block_weight_policy, _wide_gradient

        for label, expected_bytes in (("tiny", 12_856_320), ("wide", 79_326_720)):
            with self.subTest(label=label), torch.device("meta"):
                config = cli.WORKLOADS[label]
                self.assertEqual((config.layers, config.length), (4, 128))
                model = cli.tiny.TinyDecoder(65, enabled=True, config=config)
                state_bytes = sum(t.numel() * t.element_size() for t in model.state_dict().values())
                gradient_bytes = sum(p.numel() * 4 for p in model.parameters() if p.requires_grad)
                self.assertEqual((state_bytes, gradient_bytes), (expected_bytes, expected_bytes))
                self.assertEqual(_block_weight_policy.supported_size(state_bytes), label == "wide")
                self.assertEqual(_wide_gradient.supports(gradient_bytes), label == "wide")

    def test_fixture_metadata_must_match_workload_seed_and_shape(self):
        from benchmarks import hybrid_decoder_scaling as cli

        args = SimpleNamespace(workload="tiny", fixture=Path("fixture.pt"), seed=1, batch=1, steps=1)
        legacy = dict(seed=1, batch=1, steps=1, corpus_sha256=cli.train.CORPUS_SHA,
                      train=torch.zeros(1, 1, 129, dtype=torch.uint8),
                      valid=torch.zeros(16, 129, dtype=torch.uint8), weights={"weight": torch.ones(1)})
        with patch.object(cli.torch, "load", return_value=legacy):
            self.assertIs(cli.fixture(args), legacy)
            args.workload = "wide"
            with self.assertRaisesRegex(ValueError, "different study configuration"):
                cli.fixture(args)

        wide = dict(legacy, workload_config=cli.workload_signature(cli.WIDE))
        with patch.object(cli.torch, "load", return_value=wide):
            self.assertIs(cli.fixture(args), wide)
            for field, value in (("seed", 2), ("train", wide["train"][..., :-1]),
                                 ("workload_config", dict(wide["workload_config"], width=256))):
                with self.subTest(field=field), patch.dict(wide, {field: value}):
                    with self.assertRaisesRegex(ValueError, "different study configuration"):
                        cli.fixture(args)


@unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires CPU PyTorch Store")
class DecoderBudgetTests(unittest.TestCase):
    def test_cache_signature_tracks_lengths_actually_used_in_probes(self):
        from benchmarks import hybrid_decoder_scaling as cli

        def signature(steps, cycle, announce=False):
            lengths = list(map(int, cycle.split(","))) if cycle else None
            args = SimpleNamespace(batch=8, steps=steps, microbatches=None, schedule="dynamic", length_cycle=cycle,
                                   lengths=(lengths * steps)[:steps] if cycle else None, announce_next_length=announce,
                                   cpu_threads=4, auto_cpu_threads=False, cuda_host_threads=None, calibrate=True,
                                   selection_cache=None)
            return cli._selection_policy(args).workload

        self.assertNotEqual(signature(1, "1,128"), signature(128, "1,128"))
        self.assertEqual(signature(12, "1,128"), signature(128, "1,128"))
        self.assertEqual(signature(1, None), signature(128, None))
        cycle = ",".join(["16"] * 7 + ["128"] * 7)
        # Both sample through index 9. Only the longer job has a next step to announce.
        self.assertEqual(signature(10, cycle), signature(11, cycle))
        self.assertNotEqual(signature(10, cycle, True), signature(11, cycle, True))
        self.assertNotEqual(signature(10, cycle), signature(10, cycle + ",16"))

    def test_auto_policy_preserves_per_device_caps_and_pins_data_host(self):
        from benchmarks import hybrid_decoder_scaling as cli
        from forest_p import cluster

        with TemporaryDirectory() as td:
            flags = ["scaling", "--mode", "cluster", "--device-policy", "auto", "--microbatches", "16,8",
                     "--calibrate", "--selection-cache", td, "--output", str(Path(td, "result.json"))]
            with patch("sys.argv", flags), patch.object(cluster, "launch") as launch:
                cli.main()
            options = launch.call_args.kwargs
            policy = options["device_selection"]
            self.assertEqual(policy.root_node, 0)
            self.assertTrue(policy.inline_single)
            self.assertIsNone(policy.max_probe_fraction)
            self.assertEqual(policy.cache_dir, Path(td))
            args, = options["args"]
            selection = dict(roster=[{}, {}], selected_ranks=[1])
            ctx = SimpleNamespace(rank=0, world_size=1, devices=[SimpleNamespace(device="cpu")],
                                  membership=SimpleNamespace(selection=selection))
            cli._cluster_args(ctx, args)
            self.assertEqual(args.microbatches, [8])
            manual = [flag for flag in flags if flag != "--calibrate"]
            with patch("sys.argv", [*manual, "--fixed-ranks", "0", "1", "--probe-cost-seconds", "6",
                                    "--saving-per-run-seconds", "2"]), patch.object(cluster, "launch") as launch:
                cli.main()
                policy = launch.call_args.kwargs["device_selection"]
                self.assertEqual(policy.fixed_ranks, (0, 1))
                self.assertEqual((policy.probe_cost_seconds, policy.saving_per_run_seconds), (6., 2.))
            for extra in (["--expect-devices", "mps,cpu"], ["--cuda-bulk-gradients"], ["--native-operators"],
                          ["--fixed-ranks", "0"], ["--saving-per-run-seconds", "2"],
                          ["--probe-cost-seconds", "nan"]):
                with (patch("sys.argv", [*flags, *extra]), redirect_stderr(StringIO()),
                      self.assertRaises(SystemExit)):
                    cli.main()

    def test_single_host_cuda_pair_checks_workers_and_selects_role_threads(self):
        from benchmarks import hybrid_decoder_scaling as cli
        from forest_p import cluster

        with TemporaryDirectory() as td:
            base = ["scaling", "--mode", "cluster", "--expect-devices", "cuda,cpu",
                    "--cpu-threads", "12", "--output", str(Path(td, "result.json"))]
            for flags, cuda_threads in (([], 12), (["--cuda-host-threads", "4", "--cuda-bulk-gradients"], 4)):
                with patch("sys.argv", [*base, *flags]), patch.object(cluster, "launch") as launch:
                    cli.main()
                args, = launch.call_args.kwargs["args"]
                self.assertEqual(args.expect_devices, ["cpu", "cuda"])
                self.assertEqual(cli._worker_threads(args, torch.device("cpu")), 12)
                self.assertEqual(cli._worker_threads(args, torch.device("cuda:0")), cuda_threads)
                self.assertEqual(args.cuda_bulk_gradients, bool(flags))
                args.batch = 1
                ctx = SimpleNamespace(rank=0, world_size=2, devices=[SimpleNamespace(device=name)
                                                                   for name in ("cuda:0", "cpu")])
                with self.assertRaisesRegex(ValueError, "one sample per worker"):
                    cli.cluster_worker(ctx, args)
                if flags:
                    args.rank, args.devices = 0, ["cpu", "cpu"]
                    with self.assertRaisesRegex(ValueError, "CUDA root"):
                        cli.worker(args)

            with (patch("sys.argv", [*base, "--cuda-host-threads", "0"]),
                  redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit)):
                cli.main()
            self.assertIn("--cuda-host-threads must be positive", errors.getvalue())

    def test_bulk_option_reaches_the_public_trainer(self):
        from benchmarks import hybrid_decoder_scaling as cli
        from forest_p import cluster

        rank = cluster.ClusterRank(0, 0, 0, "local", "cuda:0")
        peer = cluster.ClusterRank(1, 1, 0, "local", "cpu")
        membership = cluster.ClusterMembership(1, 0, (rank, peer))
        ctx = cluster.ClusterContext(rank, membership, torch.device(rank.device), local_test_store())
        with patch.object(cluster, "HybridTrainer") as ctor:
            cli.make_measured_trainer(ctx, object(), object(), ctx.store, rank=0, world=2, device=ctx.device,
                                      dynamic=True, cuda_bulk_gradients=True)
        self.assertIs(ctor.call_args.kwargs["cuda_bulk_gradients"], True)

    def test_default_cluster_cli_delegates_the_budget_once(self):
        import os
        from benchmarks import hybrid_decoder_scaling as cli
        from forest_p import cluster, hybrid

        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(4)
        model = cli.tiny.TinyDecoder(65, enabled=True)
        fixture = dict(train=torch.zeros(3, 1, 129, dtype=torch.uint8),
                       valid=torch.zeros(16, 129, dtype=torch.uint8), weights=model.state_dict())
        observed = []
        def loss(model, rows):
            if model.training:
                observed.append(torch.get_num_threads())
            return sum(p.reshape(-1)[0].square() for p in model.parameters())
        def launch(worker, *, args, cpu_thread_budget=None, **kwargs):
            self.assertEqual(cpu_thread_budget, 4)
            policy = cluster._WorkerCPUBudget(torch, cpu_thread_budget)
            rank = cluster.ClusterRank(0, 0, 0, "local", "cpu")
            membership = cluster.ClusterMembership(1, 0, (rank,))
            ctx = cluster.ClusterContext(rank, membership, torch.device("cpu"), local_test_store(),
                                         _cpu_thread_budget=policy)
            try:
                worker(ctx, *args)
            finally:
                policy.close()
        with TemporaryDirectory() as td:
            out = Path(td, "result.json")
            argv = ["scaling", "--mode", "cluster", "--batch", "1", "--steps", "3", "--output", str(out)]
            with (patch.dict(os.environ, {}, clear=True), patch("sys.argv", argv),
                  patch.object(cli, "sys", SimpleNamespace(platform="linux")),
                  patch.object(cluster, "launch", launch), patch.object(cli, "fixture", return_value=fixture),
                  patch.object(cli, "loss_on", loss), patch.object(cluster, "_cpu_capacity", side_effect=[2, 2, 4]),
                  patch.object(hybrid, "_cpu_capacity", side_effect=AssertionError("second owner"))):
                cli.main()
            self.assertEqual(observed, [2, 2, 4])
            result = json.loads(out.read_bytes())
            self.assertEqual(result["validation"]["cpu_threads"], 4)
            self.assertEqual(result["workload"], "tiny")
            self.assertEqual(result["raw_weight_bytes"], 12_856_320)
            self.assertEqual(result["raw_gradient_bytes"], 12_856_320)
            self.assertIsNone(result["workers"][0]["collective_negotiation"]["group_latency_policy"])
            self.assertNotIn("verified_device_mix", result)

    def test_worker_observes_default_capacity_and_preserves_exact_thread_options(self):
        from benchmarks import hybrid_decoder_scaling as cli
        from forest_p import hybrid

        steps = 4
        weights = cli.tiny.TinyDecoder(65, enabled=True).state_dict()
        data = dict(train=torch.zeros(steps, 1, 129, dtype=torch.uint8),
                    valid=torch.zeros(16, 129, dtype=torch.uint8), weights=weights)
        # Run the real collective and AdamW update with a cheap per-parameter scalar loss.
        original = torch.get_num_threads()
        try:
            with TemporaryDirectory() as td:
                for label, options, expected in (
                        ("default", [], [2, 2, 4, 4]),
                        ("exact", ["--cpu-threads", "4"], [4, 4, 4, 4]),
                        ("scheduled", ["--cpu-thread-change", "2=3"], [4, 3, 3, 3]),
                        ("unknown", [], [2, 2, 4, 4]),
                        ("initial-unknown", [], [4, 2, 2, 4]),
                        ("fails", [], [2]),
                        ("old-package", [], [4, 4, 4, 4])):
                    with self.subTest(label=label):
                        observed = []
                        states = iter((None, None, 2, None, 4) if label == "initial-unknown" else
                                      (4, 2, None if label == "unknown" else 2, 4, 4))
                        def probe(limit):
                            self.assertIn(label, ("default", "unknown", "initial-unknown", "fails"))
                            self.assertEqual(limit, 4)
                            return next(states)
                        def objective(model, batch):
                            if model.training:
                                observed.append(torch.get_num_threads())
                                if label == "fails":
                                    raise ValueError("controlled loss failure while budget is reduced")
                            return sum(p.reshape(-1)[0].square() for p in model.parameters())
                        output = Path(td) / (label + ".json")
                        argv = ["scaling", "--mode", "hybrid", "--devices", "cpu", "--rank", "0", "--batch", "1",
                                "--steps", str(steps), "--output", str(output), *options]
                        available_probe = None if label == "old-package" else probe
                        with (patch.object(cli, "sys", SimpleNamespace(argv=argv, platform="linux")),
                              patch("sys.argv", argv),
                              patch.object(hybrid, "_cpu_capacity", available_probe, create=True),
                              patch.object(cli, "make_store", return_value=local_test_store()),
                              patch.object(cli, "fixture", return_value=data), patch.object(cli, "loss_on", objective)):
                            if label=="fails":
                                with self.assertRaisesRegex(RuntimeError, "controlled loss failure"):
                                    cli.main()
                            else:
                                cli.main()
                        self.assertEqual(torch.get_num_threads(), 4)
                        self.assertEqual(observed, expected)
                        if label=="fails":
                            self.assertFalse(output.exists())
                            continue
                        record = json.loads(output.read_text())
                        expected_history = [[i+1,n] for i,n in enumerate(expected) if i==0 or n!=expected[i-1]]
                        self.assertEqual(record["workers"][0]["cpu_thread_history"], expected_history)
                        self.assertEqual(record["validation"]["cpu_threads"], 4)
        finally:
            torch.set_num_threads(original)
