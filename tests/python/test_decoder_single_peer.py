"""A one-rank TinyDecoder run should retain the trainer but skip benchmark traffic."""

from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from benchmarks._test_support import local_test_store, setUpModule, torch


class SinglePeerDecoderTests(unittest.TestCase):
    def setUp(self):
        from benchmarks import hybrid_decoder_scaling as cli
        from forest_p import cluster

        self.cli = cli
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
        torch.set_num_threads(1)
        member = cluster.ClusterRank(0, 0, 0, "local", "cpu")
        membership = cluster.ClusterMembership(1, 0, (member,), selection=dict(history_key="a" * 64))
        self.store = Mock(wraps=local_test_store())
        self.context = cluster.ClusterContext(member, membership, torch.device("cpu"), self.store)
        self.args = SimpleNamespace(output=Path(directory.name) / "result.json", mode="cluster", seed=102, steps=4,
                                    batch=3, cpu_threads=1, cpu_thread_changes={}, schedule="dynamic",
                                    lengths=[4, 8, 4, 8], announce_next_length=True, microbatches=[2],
                                    expected_trainer_sha=None, target_loss=100., validate_every=2)

    def run_worker(self):
        cli = self.cli
        config = replace(cli.tiny.TINY, layers=1, heads=2, width=16, ffn=32, length=8)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(102)
            model = cli.tiny.TinyDecoder(65, enabled=True, config=config)
            count = sum(p.numel() for p in model.parameters())
            data = dict(train=torch.randint(65, (4, 3, 9), dtype=torch.uint8),
                        valid=torch.randint(65, (cli.VALIDATION_TOKENS // 8, 9), dtype=torch.uint8),
                        weights=model.state_dict())
            with (patch.dict(cli.WORKLOADS, tiny=config), patch.dict(cli.PARAMETER_COUNTS, tiny=count),
                  patch.object(cli, "fixture", return_value=data), redirect_stdout(StringIO()),
                  patch.object(cli, "native_step", side_effect=AssertionError("bypassed trainer")),
                  patch.object(cli, "share_tokens", side_effect=AssertionError("copied local tokens")),
                  patch.object(cli.common, "check_sources", side_effect=AssertionError("compared with self"))):
                cli.cluster_worker(self.context, self.args)

    def test_single_rank_preserves_early_stop_and_actual_update_counts_without_peer_exchange(self):
        self.run_worker()
        result = json.loads(self.args.output.read_bytes())
        self.assertEqual(self.context._trainers, 1)
        self.assertEqual(self.context._selection_steps, [2])
        self.assertEqual(result["optimizer"]["steps"], 2)
        self.assertEqual(result["quality_target"]["first_hit_step"], 2)
        self.assertEqual(result["quality_target"]["first_hit_tokens"], 36)
        self.assertEqual((result["steps"], result["samples"], result["tokens"]), (2, 6, 36))
        self.assertEqual(result["workers"][0]["microbatch_ranges"], [[[0, 2], [2, 3]]] * 2)
        self.assertNotEqual(result["fixture_identity"]["initial_weights"], result["final_weights_sha256"])
        self.assertEqual(len(result["history"]), 2)
        for row in result["history"]:
            self.assertEqual(row["allocations"], [3])
            self.assertIn("rank0_trainer_step_seconds", row)
            self.assertEqual(row["remote_store_payload_bytes"], 0)
        for method, args, _ in self.store.method_calls:
            if method in ("get", "set", "delete_key", "wait", "multi_get", "check"):
                keys = [args[0]] if isinstance(args[0], str) else args[0]
                for key in keys:
                    self.assertTrue(key.startswith("training/"), (method, key))

    def test_missing_optimizer_updates_cannot_publish_a_successful_report(self):
        with patch.object(torch.optim.AdamW, "step", return_value=None):
            with self.assertRaisesRegex(ValueError, "AdamW did not update"):
                self.run_worker()
        self.assertFalse(self.args.output.exists())
