"""Use real dev51 and dev52 reports to test the quality gate independently of fault injection."""
from copy import deepcopy
from pathlib import Path
import unittest

from benchmarks.check_qwen_macs import HOSTS
from benchmarks.qwen_cluster import _digest
from benchmarks.qwen_reconnect_quality import verify_runs
from benchmarks.summarize_qwen_trials import TOLERANCE, _load


class ReconnectQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2] / "benchmarks"
        cls.link = _load(root / "qwen-link-dev51.json")["trials"]
        cls.ssh = _load(root / "qwen-ssh-dev52.json")["trials"]

    def setUp(self):
        jobs = self.link[0]["jobs"]
        self.ref, self.pair, self.single = (deepcopy(jobs[k]["report"]) for k in ("reference", "same", "shrink"))

    def test_exact_pair_and_bounded_single(self):
        cases = [(t["reference"], t["shrink"], True) for t in self.ssh]
        for t in self.link:
            jobs = t["jobs"]
            for name in ("same", "shrink"):
                cases.append((jobs["reference"]["report"], jobs[name]["report"], name == "shrink"))
        for ref, run, single in cases:
            with self.subTest(seed=ref["contract"]["seed"], single=single):
                before = deepcopy((ref, run))
                result = verify_runs(ref, run, HOSTS, single=single)
                self.assertEqual((ref, run), before)
                self.assertEqual((result["cursor"], result["new_steps"], result["valid_tokens"]), (16, 16, 2978))
                self.assertEqual(result["retired_samples_by_rank"], [16] if single else [])
                self.assertEqual(result["max_step_loss_gap"], max(
                    abs(a["loss"] - b["loss"]) for a, b in zip(ref["history"], run["history"], strict=True)))
                self.assertEqual(result["validation_gap"], abs(ref["validation_loss"] - run["validation_loss"]))
                self.assertLessEqual(max(result["max_step_loss_gap"], result["validation_gap"]),
                                     TOLERANCE if single else 0.)
                if not single:
                    self.assertTrue(result["adapter_matches_reference"])

    def test_topology_must_be_explicit_and_match(self):
        for run, single in ((self.pair, True), (self.single, False), (self.pair, 0),
                            (self.single, "single"), (self.pair, None)):
            with self.subTest(single=single), self.assertRaises(ValueError):
                verify_runs(self.ref, run, HOSTS, single=single)
        for hosts in (HOSTS[::-1], HOSTS[:1], HOSTS[:1] * 2, None):
            with self.subTest(hosts=hosts), self.assertRaises(ValueError):
                verify_runs(self.ref, self.pair, hosts, single=False)

    def reject_pair(self, change):
        run = deepcopy(self.pair)
        change(run)
        with self.assertRaises(ValueError):
            verify_runs(self.ref, run, HOSTS, single=False)

    def test_pair_receipts_are_for_the_original_hosts_and_remaining_steps(self):
        self.reject_pair(lambda r: r["contract"].update(steps=32.0))
        self.reject_pair(lambda r: r["workers"][1].update(node_rank=0))
        self.reject_pair(lambda r: r["workers"][0].update(host_sha256=HOSTS[1]))
        self.reject_pair(lambda r: r["recovery"].update(resumed_from_step=8))
        self.reject_pair(lambda r: r["workers"][0]["samples"].append(1))
        self.reject_pair(lambda r: r["workers"][1]["starts"].__setitem__(3, 0))
        self.reject_pair(lambda r: r["workers"][1].update(
            gradient_upload_bytes=self.ref["workers"][1]["gradient_upload_bytes"]))
        self.reject_pair(lambda r: r.update(ssh_tunnel=False))
        self.reject_pair(lambda r: r.pop("history"))
        for r in (self.ref, self.pair):
            r["contract"]["max_length"] += 1
        with self.assertRaises(ValueError):
            verify_runs(self.ref, self.pair, HOSTS, single=False)

    def test_pair_rejects_small_loss_changes_and_different_weights(self):
        def change_loss(r):
            r["history"][20]["loss"] += TOLERANCE / 10
            for worker in r["workers"]:
                worker["trajectory_sha256"] = _digest(r["history"])

        def change_parameters(r):
            for worker in r["workers"]:
                worker["adapter_sha256"] = "a" * 64

        self.reject_pair(change_loss)
        self.reject_pair(change_parameters)
        self.reject_pair(lambda r: r.update(validation_loss=r["validation_loss"] + TOLERANCE / 10))
        self.reject_pair(lambda r: r["adapter_export"].update(sha256="a" * 64))
        self.reject_pair(lambda r: r["adapter_export"].update(config_sha256="b" * 64))

    def test_single_still_requires_the_committed_prefix_and_bounded_suffix(self):
        for step, difference in ((15, TOLERANCE / 10), (16, TOLERANCE * 2)):
            run = deepcopy(self.single)
            run["history"][step]["loss"] += difference
            run["workers"][0]["trajectory_sha256"] = _digest(run["history"])
            with self.subTest(step=step), self.assertRaises(ValueError):
                verify_runs(self.ref, run, HOSTS, single=True)
