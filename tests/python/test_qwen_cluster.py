"""Offline launch arguments, participant evidence, and optional tiny CPU integration."""

from contextlib import redirect_stderr
from copy import deepcopy
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks import qwen_cluster as bench


class QwenValidationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.common = ["--model-dir", str(self.path), "--output", str(self.path / "result.json")]

    def test_epoch_budget_counts_complete_documents_without_padding_rows(self):
        data = self.path / "docs.txt"
        data.write_text("oak\n\nelm\n", encoding="utf-8")
        options = [*self.common, "--train", str(data), "--epochs", "3"]
        self.assertEqual(bench.parse_args(options).steps, 3)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            bench.parse_args([*options, "--batch-size", "3"])

    @unittest.skipUnless(find_spec("torch"), "needs forest-p[torch]")
    def test_old_adapter_in_base_directory_rejected_before_launch_or_publication(self):
        from forest_p.hf import QwenLoRAFactory

        args = bench.parse_args([*self.common, "--save-adapter", str(self.path / "export")])
        marker = self.path / "adapter_config.json"
        marker.write_text('{"base_model_name_or_path":"old-base"}', encoding="utf-8")
        with patch("forest_p.cluster.launch") as launch:
            for factory in (None, QwenLoRAFactory(self.path)):
                with self.subTest(inline=factory is not None):
                    with self.assertRaisesRegex(ValueError, r"adapter_config\.json"):
                        bench.run(args, inline=factory is not None, factory=factory)
                    self.assertFalse(args.output.exists())
                    self.assertFalse(args.save_adapter.exists())
            launch.assert_not_called()
        self.assertTrue(marker.is_file())

    def test_local_modes_reject_rendezvous_and_ambiguous_or_missing_devices(self):
        for invalid in (["--node-rank", "1"], ["--mode", "local-pair"], ["--devices", "cuda"],
                        ["--devices", "mps", "cpu"], ["--devices", "cpu", "cpu", "--mode", "local-pair",
                                                         "--batch-size", "1"], ["--lr", "nan"], ["--steps", "0"]):
            with self.subTest(args=invalid), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                bench.parse_args([*self.common, *invalid])

    def test_physical_requires_explicit_endpoint_and_checks_local_identity(self):
        opts = [*self.common, "--mode", "physical", "--devices", "mps", "cuda:0", "--node-rank", "0",
                "--master-port", "29501", "--prefix", "fresh"]
        with patch.object(bench, "_identity", return_value="a"):
            valid = [*opts, "--master-addr", "host-a"]
            args = bench.parse_args([*valid, "--host", "A"])
            self.assertEqual(args.devices, ["mps", "cuda:0"])
            for invalid in (opts, [*opts, "--master-addr", "127.0.0.1"], [*valid, "--host", "wrong"]):
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    bench.parse_args(invalid)

    def test_loopback_rehearsal_requires_preflight_and_a_fixed_local_address(self):
        opts = [*self.common, "--mode", "loopback", "--devices", "cpu", "cpu",
                "--node-rank", "0", "--master-port", "29501", "--prefix", "fresh"]
        args = bench.parse_args([*opts, "--preflight"])
        self.assertEqual(args.master_addr, "127.0.0.1")
        for extra in ([], ["--preflight", "--master-addr", "host-a"],
                      ["--preflight", "--save-adapter", "out"], ["--preflight", "--interrupt-after", "1"]):
            with self.subTest(extra=extra), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                bench.parse_args([*opts, *extra])

    def test_offline_comparison_scripts_import_without_checkout_on_pythonpath(self):
        import os
        import subprocess
        import sys

        for name in ("compare_qwen_cluster.py", "summarize_qwen_trials.py"):
            script = Path(bench.__file__).resolve().with_name(name)
            result = subprocess.run([sys.executable, "-B", "-S", str(script), "--help"], cwd=self.path,
                                    env=dict(os.environ, PYTHONPATH=""), capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_disagreement_names_the_setting_without_revealing_values(self):
        members = [SimpleNamespace(rank=i, node_rank=i, device="cpu") for i in range(2)]
        rows = [dict(rank=i, node_rank=i, host_sha256="same", device="cpu",
                     contract=dict(seed=1), checkpoint=dict(interval=4)) for i in range(2)]
        for group, key, value in (("contract", "seed", True), ("contract", "train_sha256", "secret"),
                                  ("checkpoint", "interval", 127)):
            different = deepcopy(rows)
            different[1][group][key] = value
            with self.assertRaisesRegex(ValueError, f"{group} settings disagree.*{key}") as err:
                bench._verify_start(different, "loopback", ["cpu"] * 2, members)
            self.assertNotIn(str(value), str(err.exception))
        rows[1]["host_sha256"] = "another"
        with self.assertRaisesRegex(ValueError, "same OS"):
            bench._verify_start(rows, "loopback", ["cpu"] * 2, members)

    def test_no_alias_can_replace_two_observed_hostnames(self):
        members = [SimpleNamespace(rank=i, node_rank=i, host=name, device="cpu")
                   for i, name in enumerate(("host-a", "host-b"))]
        contract = dict(train_sha256="t", frozen_sha256="f", initial_adapter_sha256="a")
        rows = [dict(rank=i, node_rank=i, host_sha256=bench._digest(m.host), device="cpu", contract=contract)
                for i, m in enumerate(members)]
        devices = ["cpu", "cpu"]
        bench._verify_start(rows, "physical", devices, members)
        for field in contract:
            wrong = dict(rows[1], contract=dict(contract, **{field: "changed"}))
            with self.assertRaisesRegex(ValueError, "disagree"):
                bench._verify_start([rows[0], wrong], "physical", devices, members)
        rows[1]["host_sha256"] = rows[0]["host_sha256"]
        with self.assertRaisesRegex(ValueError, "registration"):
            bench._verify_start(rows, "physical", devices, members)
        members[1].host = members[0].host
        with self.assertRaisesRegex(ValueError, "distinct"):
            bench._verify_start(rows, "physical", devices, members)
        bench._verify_start(rows, "local-pair", devices, members)

    def test_final_receipts_require_each_replica_and_exact_shard_coverage(self):
        contract = dict(steps=1, devices=["cpu", "cpu"], batch_size=4, frozen_sha256="base",
                        initial_adapter_sha256="before")
        workers = [dict(rank=i, starts=[i * 2], samples=[2], frozen_sha256="base", adapter_sha256="trained",
                        trajectory_sha256="same") for i in range(2)]
        history = [dict(allocations=[2, 2], valid_tokens=7, loss=.4)]
        bench._verify_end(contract, workers, history)
        for change in (dict(samples=[0]), dict(starts=[1]), dict(adapter_sha256="before"),
                       dict(frozen_sha256="changed"), dict(trajectory_sha256="different")):
            wrong = deepcopy(workers)
            wrong[1].update(change)
            with self.assertRaises(ValueError):
                bench._verify_end(contract, wrong, history)


@unittest.skipUnless(all(find_spec(m) for m in ("torch", "peft", "transformers")), "needs forest-p[lora]")
class QwenLocalIntegrationTests(unittest.TestCase):
    def tiny_qwen(self, path):
        import torch
        from examples.train_hf import make_model
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        if not torch.distributed.is_available():
            self.skipTest("requires FileStore")
        base = path / "qwen"
        vocab = ["[PAD]", "[UNK]", "[EOS]", "oak", "elm", "ash", "pine"]
        backend = Tokenizer(WordLevel({t: i for i, t in enumerate(vocab)}, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="[EOS]", pad_token="[PAD]",
                                            unk_token="[UNK]")
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(451)
            make_model("qwen2").save_pretrained(base)
        tokenizer.save_pretrained(base)
        train, valid = path / "train.txt", path / "valid.txt"
        train.write_text("oak elm\nash\npine elm oak\nelm pine\n", encoding="utf-8")
        valid.write_text("oak pine\nelm\n", encoding="utf-8")
        return base, train, valid

    def test_preflight_skips_model_optimizer_and_checkpoint_io(self):
        import torch

        with TemporaryDirectory() as tmp, patch.dict("os.environ", TOKENIZERS_PARALLELISM="false"):
            path = Path(tmp)
            base, train, valid = self.tiny_qwen(path)
            args = bench.parse_args(["--preflight", "--model-dir", str(base), "--train", str(train),
                                     "--validation", str(valid), "--max-length", "6", "--resume",
                                     "--checkpoint-dir", str(path / "missing"), "--output", str(path / "ok.json")])
            self.addCleanup(torch.set_num_threads, torch.get_num_threads())
            self.addCleanup(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
            with patch("transformers.Qwen2ForCausalLM.from_pretrained") as build, \
                    patch("forest_p.training.TrainingJob") as job, patch("forest_p.training.Checkpoints") as ckpt:
                result = bench.run(args, inline=True)
                for call in (build, job, ckpt):
                    call.assert_not_called()
            self.assertTrue(result["passed"])
            self.assertEqual(result["weights"]["bytes"], (base / "model.safetensors").stat().st_size)
            self.assertTrue(result["checkpoint"]["resume"])
            self.assertFalse(args.checkpoint_dir.exists())
            self.assertNotIn(tmp, args.output.read_text())
            self.assertNotIn("validation_loss", result)

    def test_both_inspection_and_training_reject_missing_frozen_projection(self):
        from benchmarks.qwen_weights import fingerprint
        from examples.finetune_qwen import load_qwen_base
        from safetensors.torch import load_file, save_file
        from transformers import AutoConfig

        with TemporaryDirectory() as tmp:
            base, _, _ = self.tiny_qwen(Path(tmp))
            config = AutoConfig.from_pretrained(base, local_files_only=True, trust_remote_code=False)
            file = base / "model.safetensors"
            weights = {name: value.clone() for name, value in load_file(file).items()}
            del weights["model.layers.0.mlp.gate_proj.weight"]
            save_file(weights, file, metadata={"format": "pt"})
            with self.assertRaises(ValueError):
                fingerprint(base, config)
            with self.assertRaisesRegex(ValueError, "missing_keys"):
                load_qwen_base(base, config)

    def test_ordinary_pair_rejects_token_disagreement_before_loading_weights(self):
        import torch

        with TemporaryDirectory() as tmp, patch.dict("os.environ", TOKENIZERS_PARALLELISM="false"):
            path = Path(tmp)
            base, train, valid = self.tiny_qwen(path)
            args = bench.parse_args(["--mode", "local-pair", "--devices", "cpu", "cpu", "--model-dir", str(base),
                                     "--train", str(train), "--validation", str(valid), "--max-length", "6",
                                     "--output", str(path / "result.json")])
            self.addCleanup(torch.set_num_threads, torch.get_num_threads())
            self.addCleanup(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
            members = [SimpleNamespace(rank=i, node_rank=i, device="cpu") for i in range(2)]
            ctx = SimpleNamespace(rank=0, node_rank=0, device="cpu", devices=members)

            def peer(context, phase, row):
                self.assertEqual(phase, "preflight")
                other = dict(row, rank=1, node_rank=1, contract=dict(row["contract"], train_sha256="changed"))
                return [row, other]

            with patch.object(bench, "_exchange", peer), patch("transformers.Qwen2ForCausalLM.from_pretrained") as load:
                with self.assertRaisesRegex(ValueError, "train_sha256"):
                    bench._worker(ctx, args, args.output)
                load.assert_not_called()
                self.assertFalse(args.output.exists())

    def test_remote_file_failure_and_digest_disagreement_are_rejected(self):
        ctx = SimpleNamespace(device="cpu")
        args = SimpleNamespace(model_dir=Path("unused"))
        good = dict(weights=dict(sha256="abc"))
        for remote, msg in ((dict(failed="weights"), "failed at rank 1"),
                            (dict(weights=dict(sha256="def")), "weight files disagree")):
            with patch("benchmarks.qwen_weights.fingerprint", return_value=good["weights"]), \
                    patch.object(bench, "_exchange", return_value=[good, remote]):
                with self.assertRaisesRegex(ValueError, msg):
                    bench._check_weights(ctx, args, None)

    def test_two_loopback_launchers_publish_only_on_agreement(self):
        from concurrent.futures import ThreadPoolExecutor
        import os
        import socket
        import subprocess
        import sys
        import uuid

        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            base, train, valid = self.tiny_qwen(path)
            env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1")
            for mismatch in (True, False):
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                result = path / f"checked-{mismatch}.json"
                common = [sys.executable, "-B", str(Path(bench.__file__).resolve()), "--preflight",
                          "--mode", "loopback", "--devices", "cpu", "cpu", "--max-length", "6",
                          "--model-dir", str(base), "--train", str(train), "--validation", str(valid),
                          "--master-port", str(port), "--prefix", uuid.uuid4().hex, "--timeout", "60"]

                def start(rank):
                    opts = ["--output", str(result)] if rank == 0 else []
                    return subprocess.run([*common, "--node-rank", str(rank), "--cpu-threads", str(rank + 1),
                                           "--seed", str(47 + rank * mismatch), *opts],
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120, env=env)

                with ThreadPoolExecutor(2) as pool:
                    runs = list(pool.map(start, (0, 1)))
                logs = b"\n".join(run.stdout for run in runs)
                if mismatch:
                    self.assertTrue(all(run.returncode for run in runs), logs)
                    self.assertIn(b"disagree at rank 1 (seed)", logs)
                    self.assertFalse(result.exists())
                else:
                    self.assertEqual([run.returncode for run in runs], [0, 0], logs)
                    report = json.loads(result.read_bytes())
                    self.assertEqual(report["contract"]["mode"], "loopback")
                    self.assertEqual(report["transport"], "TCPStore")
                    self.assertTrue(report["passed"])
                    self.assertFalse(report["physical_hosts_checked"])
                    self.assertNotIn("host_sha256", result.read_text())

    def test_inline_rejects_wrong_rank_or_alpha_without_publishing_results(self):
        import torch
        from forest_p.hf import QwenLoRAFactory

        with TemporaryDirectory() as tmp, patch.dict("os.environ", TOKENIZERS_PARALLELISM="false"):
            path = Path(tmp)
            base, train, valid = self.tiny_qwen(path)
            args = bench.parse_args(["--model-dir", str(base), "--train", str(train), "--validation", str(valid),
                                     "--max-length", "6", "--output", str(path / "result.json"),
                                     "--save-adapter", str(path / "export"), "--timeout", "60"])
            self.addCleanup(torch.set_num_threads, torch.get_num_threads())
            self.addCleanup(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
            for options in (dict(rank=4), dict(alpha=32)):
                with self.subTest(options=options), QwenLoRAFactory(base, **options) as factory:
                    with self.assertRaisesRegex(ValueError, "rank 8 and alpha 16"):
                        bench.run(args, inline=True, factory=factory)
                    self.assertEqual(factory.base_loads, 1)
                    self.assertFalse(args.output.exists())
                    self.assertFalse(args.save_adapter.exists())

    def test_two_logical_hosts_match_single_cpu_with_a_local_tiny_qwen(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            base, train, valid = self.tiny_qwen(path)

            def run(mode, devices, *extra, name=None, steps=2):
                output = path / ((name or mode) + ".json")
                args = bench.parse_args(["--model-dir", str(base), "--train", str(train), "--validation", str(valid),
                                         "--mode", mode, "--devices", *devices, "--max-length", "6", "--steps", str(steps),
                                         "--output", str(output), "--timeout", "60", *extra])
                result = bench.run(args)
                self.assertEqual(result, json.loads(output.read_bytes()))
                self.assertFalse(result["physical_hosts_checked"])
                self.assertEqual(result["optimizer_steps"], steps)
                self.assertEqual(result["valid_tokens"], 8 if steps == 2 else 3)
                self.assertEqual(result["validation_tokens"], 3)
                self.assertGreater(result["training_seconds"], 0.)
                return result

            single, pair = run("single", ["cpu"]), run("local-pair", ["cpu", "cpu"])
            for key in ("train_sha256", "validation_sha256", "frozen_sha256", "initial_adapter_sha256"):
                self.assertEqual(single["contract"][key], pair["contract"][key])
            self.assertAlmostEqual(single["validation_loss"], pair["validation_loss"], delta=2.e-4)
            self.assertIsNone(single["workers"][0]["gradient_upload_bytes"])
            self.assertEqual(pair["workers"][0]["adapter_sha256"], pair["workers"][1]["adapter_sha256"])
            for field in ("gradient_upload_bytes", "weights_download_bytes"):
                self.assertGreater(pair["workers"][1][field], 0)

            save = ["--checkpoint-dir", str(path / "checkpoints"), "--checkpoint-interval", "1"]
            first = run("local-pair", ["cpu", "cpu"], *save, name="first", steps=1)
            restored = run("single", ["cpu"], *save, "--resume", "--allow-shrink",
                           "--save-adapter", str(path / "export"), name="restored")
            self.assertEqual(first["history"], restored["history"][:1])
            self.assertEqual(restored["workers"][0]["samples"], [2])
            self.assertEqual(restored["recovery"]["retired_samples_by_rank"], [1])
            self.assertEqual(restored["recovery"]["resumed_from_step"], 1)
            self.assertEqual(restored["adapter_export"]["parameter_count"], restored["contract"]["trainable_parameters"])
            self.assertAlmostEqual(restored["validation_loss"], pair["validation_loss"], delta=2.e-4)
