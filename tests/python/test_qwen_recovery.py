"""Replay boundaries, offline recovery evidence, and failure accounting."""
from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks import qwen_cluster as runner, run_qwen_trials
from benchmarks.validate_qwen_recovery import verify

if __package__:
    from .test_compare_qwen_cluster import _rehash, _report
else:
    from test_compare_qwen_cluster import _rehash, _report


def evidence():
    ref = _report("local-pair", ["mps", "cpu"], ["mac", "mac"], 50.)
    reports = {}
    for name, cursor, shrink in (("reference", 0, False), ("same", 1, False), ("shrink", 1, True), ("repeat", 2, True)):
        r = deepcopy(ref)
        if shrink:
            r["contract"].update(mode="single", devices=["mps"])
            r["history"][1].update(allocations=[2], loss=3.10001)
            r["workers"] = r["workers"][:1]
            r["workers"][0]["samples"][1] = 2
            r["workers"][0]["adapter_sha256"] = runner._digest("shrink")
        for w in r["workers"]:
            w["starts"] = w["starts"][cursor:]
            w["samples"] = w["samples"][cursor:]
            w["resumed_from_step"] = cursor
        _rehash(r)
        r["recovery"] = dict(resumed_from_step=cursor, executed_steps=2 - cursor, omit_frozen=True,
                             checkpoint_bytes=128, checkpoint_sha256=runner._digest("checkpoint"),
                             retired_samples_by_rank=[1] if shrink else [])
        reports[name] = r
    return reports


class RecoveryEvidenceTests(unittest.TestCase):
    def test_restart_receipts_have_only_actual_new_samples(self):
        result = verify(evidence(), 1)
        self.assertEqual(result["shrink"]["new_steps"], 1)
        self.assertEqual(result["repeat"]["new_steps"], 0)
        self.assertFalse(result["shrink"]["adapter_matches_reference"])
        self.assertAlmostEqual(result["shrink"]["max_step_loss_gap"], .00001)

    def test_shrink_does_not_fabricate_or_drop_old_work(self):
        for mutate in (lambda r: r["workers"][0].update(samples=[1, 2]),
                       lambda r: r["workers"][0].update(starts=[1]),
                       lambda r: r["workers"][0].update(resumed_from_step=0),
                       lambda r: r["recovery"].update(retired_samples_by_rank=[]),
                       lambda r: r["history"][0].update(allocations=[2]),
                       lambda r: r["history"][1].update(valid_tokens=8),
                       lambda r: r["history"][0].update(loss=3.500001),
                       lambda r: r.update(validation_loss=float("nan")),
                       lambda r: r.update(validation_loss=3.01)):
            reports = evidence()
            mutate(reports["shrink"])
            _rehash(reports["shrink"])
            with self.assertRaises(ValueError):
                verify(reports, 1)

    def test_same_topology_and_repeat_require_exact_adapter_identity(self):
        for label in ("same", "repeat"):
            reports = evidence()
            for worker in reports[label]["workers"]:
                worker["adapter_sha256"] = runner._digest("unexpected")
            with self.assertRaisesRegex(ValueError, "Non-identical replay"):
                verify(reports, 1)

    def test_checkpoint_namespace_binds_the_objective_and_token_order(self):
        contract = _report("local-pair", ["cpu", "cpu"], ["a", "a"], 4.)["contract"]
        digest = runner._checkpoint_key(contract)
        self.assertEqual(digest, runner._checkpoint_key(dict(contract, devices=["cpu"], steps=800, mode="single")))
        for key in ("seed", "lr", "train_sha256", "validation_sha256", "lora_rank", "config_sha256", "peft"):
            self.assertNotEqual(digest, runner._checkpoint_key(dict(contract, **{key: "different"})))

    def test_interruption_requires_fresh_local_checkpoint_at_intermediate_boundary(self):
        with TemporaryDirectory() as tmp, redirect_stderr(StringIO()):
            root = Path(tmp)
            base = ["--model-dir", tmp, "--steps", "8", "--output", str(root / "output.json")]
            ckpt = ["--checkpoint-dir", str(root / "progress"), "--checkpoint-interval", "4"]
            pair = ["--mode", "local-pair", "--devices", "cpu", "cpu"]
            for bad in (["--resume"], ["--allow-shrink"], [*ckpt, "--allow-shrink"],
                        [*ckpt, *pair, "--resume", "--allow-shrink"],
                        ["--checkpoint-interval", "0"], [*ckpt, "--interrupt-after", "4"],
                        [*ckpt, *pair, "--interrupt-after", "3"], [*ckpt, *pair, "--interrupt-after", "8"],
                        [*ckpt, *pair, "--resume", "--interrupt-after", "4"]):
                with self.assertRaises(SystemExit):
                    runner.parse_args(base + bad)
            ok = [*base, *ckpt, *pair, "--interrupt-after", "4"]
            self.assertEqual(runner.parse_args(ok).interrupt_after, 4)
            (root / "progress").mkdir()
            with self.assertRaises(SystemExit):
                runner.parse_args(ok)

    def test_trial_plan_reverses_order_and_retains_failed_launch_with_output(self):
        with self.assertRaises(ValueError):
            run_qwen_trials.plan([7, 7])
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"
            args = SimpleNamespace(output=root, seeds=[3, 4], accelerator="mps", cpu_threads=4,
                                   epochs=1, prepare_only=False, corpus=None, model_dir=Path(tmp))
            def create(command, **kwargs):
                dest = Path(command[-1])
                dest.write_text("{}", encoding="utf-8")
                return SimpleNamespace(returncode=2 if dest.stem == "3-pair" else 0)
            with patch.object(run_qwen_trials, "prepare", side_effect=lambda _, p: p.mkdir()), \
                    patch.object(run_qwen_trials.subprocess, "run", side_effect=create), \
                    patch("builtins.print"), self.assertRaises(SystemExit):
                run_qwen_trials.run(args)
            first, second = json.loads((root / "manifest.json").read_bytes())["trials"]
            self.assertEqual(first["order"], second["order"][::-1])
            self.assertIn("exit 2", first["errors"][0])
            self.assertNotIn("errors", second)
