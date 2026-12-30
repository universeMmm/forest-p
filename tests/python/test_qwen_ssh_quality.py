"""Exercise the SSH recovery quality gate on archived real Qwen training reports."""
from copy import deepcopy
from pathlib import Path
import unittest

from benchmarks.check_qwen_macs import HOSTS
from benchmarks.qwen_cluster import _digest
from benchmarks.qwen_ssh_quality import verify_runs
from benchmarks.summarize_qwen_trials import TOLERANCE, _load


class QwenSSHQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        archive = Path(__file__).resolve().parents[2] / "benchmarks" / "qwen-link-dev51.json"
        # These are real control and takeover reports with the same recipe.
        # Only the numerical gate is under test, not how the link went down.
        cls.trials = _load(archive)["trials"]

    def setUp(self):
        jobs = self.trials[0]["jobs"]
        self.ref = deepcopy(jobs["reference"]["report"])
        self.shrink = deepcopy(jobs["shrink"]["report"])

    def test_verified_metrics(self):
        for trial in self.trials:
            for label in ("jobs", "fast"):
                with self.subTest(seed=trial["seed"], route=label):
                    ref = trial["jobs"]["reference"]["report"]
                    shrink = trial[label]["shrink"]["report"]
                    before = deepcopy((ref, shrink))
                    result = verify_runs(ref, shrink, HOSTS)
                    self.assertEqual((ref, shrink), before)
                    self.assertEqual((result["cursor"], result["new_steps"]), (16, 16))
                    self.assertEqual(result["valid_tokens"], 2978)
                    self.assertEqual(result["retired_samples_by_rank"], [16])
                    self.assertEqual(result["validation_gap"], abs(ref["validation_loss"] - shrink["validation_loss"]))
                    self.assertEqual(result["max_step_loss_gap"], max(
                        abs(r["loss"] - s["loss"]) for r, s in zip(ref["history"], shrink["history"], strict=True)))
                    self.assertLessEqual(max(result["max_step_loss_gap"], result["validation_gap"]), TOLERANCE)

    def reject(self, mutate, *, control=False, rehash=False):
        ref, shrink = deepcopy((self.ref, self.shrink))
        report = ref if control else shrink
        mutate(report)
        if rehash:
            for worker in report["workers"]:
                worker["trajectory_sha256"] = _digest(report["history"])
        with self.assertRaises(ValueError):
            verify_runs(ref, shrink, HOSTS)

    def test_fixed_recipe_and_same_seed(self):
        self.reject(lambda r: r["contract"].update(seed=self.trials[1]["seed"]))
        self.reject(lambda r: r["contract"].update(steps=32.0))
        self.reject(lambda r: r["contract"].update(initial_adapter_sha256="a" * 64))
        for report in (self.ref, self.shrink):
            report["contract"]["max_length"] += 1
        with self.assertRaises(ValueError):
            verify_runs(self.ref, self.shrink, HOSTS)

    def test_original_root_and_ssh_control(self):
        for hosts in (HOSTS[::-1], HOSTS[:1], HOSTS[:1] * 2, None):
            with self.subTest(hosts=hosts), self.assertRaises(ValueError):
                verify_runs(self.ref, self.shrink, hosts)
        self.reject(lambda r: r["workers"][0].update(node_rank=1))
        self.reject(lambda r: r["workers"][0].update(host_sha256=HOSTS[1]))
        self.reject(lambda r: r["workers"][0].update(cpu_threads=2))
        self.reject(lambda r: r.update(ssh_tunnel=False), control=True)
        self.reject(lambda r: r.update(ssh_tunnel=True))
        self.reject(lambda r: r.update(transport="TCPStore"))

    def test_commit_boundary_and_remaining_shards(self):
        self.reject(lambda r: r["recovery"].update(interval=16), control=True)
        self.reject(lambda r: r["recovery"].update(resumed_from_step=8))
        self.reject(lambda r: r["recovery"].update(retired_samples_by_rank=[]))
        self.reject(lambda r: r["recovery"].update(executed_steps=32))
        self.reject(lambda r: r["workers"][0]["starts"].pop())
        self.reject(lambda r: r["workers"][0]["samples"].append(2))
        self.reject(lambda r: r["history"][16].update(allocations=[1, 1]), rehash=True)
        self.reject(lambda r: r["history"][16].update(valid_tokens=77), rehash=True)

    def test_loss_prefix_exact_and_remaining_losses_bounded(self):
        def change_step(r, i, offset):
            r["history"][i]["loss"] += offset

        self.reject(lambda r: change_step(r, 15, TOLERANCE / 100), rehash=True)
        self.reject(lambda r: change_step(r, 16, TOLERANCE * 2), rehash=True)
        self.reject(lambda r: r.update(validation_loss=self.ref["validation_loss"] + TOLERANCE * 2))
        self.reject(lambda r: r.update(validation_loss=float("nan")))

    def test_frozen_base_and_adapter_receipts(self):
        self.reject(lambda r: r["workers"][0].update(frozen_sha256="0" * 64))
        self.reject(lambda r: r["workers"][0].update(adapter_sha256="short"))
        self.reject(lambda r: r["workers"][0].update(adapter_sha256=r["contract"]["initial_adapter_sha256"]))
        self.reject(lambda r: r["adapter_export"].update(config_sha256="0" * 64))
        self.reject(lambda r: r["adapter_export"].update(sha256="z" * 64))
        self.reject(lambda r: r["adapter_export"].update(tensor_count=1))
        self.reject(lambda r: r.pop("adapter_export"), control=True)
        self.reject(lambda r: r.pop("recovery"))
