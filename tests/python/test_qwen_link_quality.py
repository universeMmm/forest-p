"""Offline physical restart checks using synthetic cuts of public dev51 receipts."""
from copy import deepcopy
from pathlib import Path
import unittest

from benchmarks.check_qwen_macs import HOSTS
from benchmarks.qwen_cluster import _digest
from benchmarks.qwen_link_quality import verify_quality
from benchmarks.summarize_qwen_trials import TOLERANCE, _load


def _rehash(report):
    for worker in report["workers"]:
        worker["trajectory_sha256"] = _digest(report["history"])


def _reports():
    # The archived measurements were full runs. Only the test fixtures below
    # splice the committed prefix, cursors, checkpoints and traffic counters.
    archive = Path(__file__).resolve().parents[2] / "benchmarks" / "qwen-cold-dev51.json"
    controls = {row["requested"]: row["execution"]["tasks"][0]["attempts"][0]["result"]["report"]
                for row in _load(archive)["trials"][0]["requests"]}
    ref = controls["joint"]
    cases = {}
    for name, cursor in (("reference", 0), ("same", 16), ("shrink", 16), ("repeat", 32)):
        single = name in ("shrink", "repeat")
        report = deepcopy(controls["local"] if single else ref)
        report["recovery"] = dict(resumed_from_step=cursor, executed_steps=32 - cursor, interval=8,
                                  omit_frozen=True, retired_samples_by_rank=[16] if single else [],
                                  checkpoint_bytes=8000000, checkpoint_sha256=_digest("single" if single else name))
        if single:
            report["history"][:16] = deepcopy(ref["history"][:16])
        if name == "repeat":
            del report["adapter_export"]
        for w in report["workers"]:
            w["resumed_from_step"] = cursor
            w["starts"] = w["starts"][cursor:]
            w["samples"] = w["samples"][cursor:]
            if name == "same" and w["rank"] == 1:
                w["gradient_upload_bytes"] //= 2
                w["weights_download_bytes"] //= 2
        _rehash(report)
        cases[name] = report
    return cases


class PhysicalQwenRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reports = _reports()
        cls.seed = cls.reports["reference"]["contract"]["seed"]

    def setUp(self):
        self.data = deepcopy(self.reports)

    def reject(self, phase, change, *, rehash=False):
        with self.subTest(phase=phase):
            data = deepcopy(self.data)
            change(data[phase])
            if rehash:
                _rehash(data[phase])
            with self.assertRaises(ValueError):
                verify_quality(data, self.seed, HOSTS)

    def test_recovery_routes_and_repeat(self):
        result = verify_quality(self.data, self.seed, HOSTS)
        self.assertEqual([r["new_steps"] for r in result.values()], [32, 16, 16, 0])
        self.assertEqual(result["same"]["max_step_loss_gap"], 0.)
        self.assertEqual(result["repeat"]["compared_with"], "shrink")
        self.assertEqual(result["repeat"]["validation_gap"], 0.)
        self.assertEqual(result["shrink"]["retired_samples_by_rank"], [16])
        self.assertLessEqual(result["shrink"]["validation_gap"], TOLERANCE)
        self.assertEqual(self.reports, self.data)

    def test_required_hosts_phases_and_seed(self):
        for hosts in (HOSTS[::-1], HOSTS[:1], HOSTS[:1] * 2):
            with self.assertRaises(ValueError):
                verify_quality(self.data, self.seed, hosts)
        with self.assertRaises(ValueError):
            verify_quality(self.data, self.seed + 1, HOSTS)
        del self.data["repeat"]
        with self.assertRaises(ValueError):
            verify_quality(self.data, self.seed, HOSTS)

    def test_fixed_recipe_even_if_all_phases_changed(self):
        for r in self.data.values():
            r["contract"]["max_length"] += 1
        with self.assertRaisesRegex(ValueError, "max_length"):
            verify_quality(self.data, self.seed, HOSTS)

    def test_host_workload_and_execution_identity(self):
        self.reject("same", lambda r: r["workers"][1].update(host_sha256=HOSTS[0]))
        self.reject("same", lambda r: r["workers"][1].update(torch="2.0.0"))
        self.reject("same", lambda r: r["workers"][1].update(cpu_threads=8))
        self.reject("shrink", lambda r: r["workers"][0].update(microbatch_size=True))
        self.reject("same", lambda r: r["contract"].update(mode="local-pair"))
        self.reject("shrink", lambda r: r.update(transport="TCPStore"))
        self.reject("same", lambda r: r.update(ssh_tunnel=False))
        self.reject("shrink", lambda r: r["contract"].update(initial_adapter_sha256="1" * 64))

    def test_commit_boundary_and_retired_samples(self):
        for field, value in (("interval", 16), ("executed_steps", 32), ("omit_frozen", False),
                             ("retired_samples_by_rank", [32]), ("resumed_from_step", 8)):
            self.reject("shrink", lambda r: r["recovery"].update({field: value}))
        self.reject("same", lambda r: r["workers"][0].update(resumed_from_step=0))
        self.reject("repeat", lambda r: r["recovery"].update(executed_steps=False))

    def test_old_prefix_immutable_even_within_loss_tolerance(self):
        self.reject("shrink", lambda r: r["history"][15].update(loss=r["history"][15]["loss"] + 1.e-7),
                    rehash=True)
        self.reject("shrink", lambda r: r["history"][0].update(allocations=[2]), rehash=True)
        self.reject("shrink", lambda r: r["history"][16].update(allocations=[1, 1]), rehash=True)

    def test_replayed_or_missing_samples_and_shifted_tokens(self):
        self.reject("same", lambda r: r["workers"][0]["samples"].append(1))
        self.reject("same", lambda r: r["workers"][1]["starts"].__setitem__(0, 0))
        self.reject("shrink", lambda r: r["workers"][0]["samples"].pop())
        self.reject("repeat", lambda r: r["workers"][0]["starts"].append(0))
        self.reject("shrink", lambda r: r["history"][17].update(valid_tokens=78), rehash=True)
        self.reject("same", lambda r: r["workers"][0].update(trajectory_sha256="a" * 64))

    def test_same_must_be_exact(self):
        self.reject("same", lambda r: r["history"][-1].update(loss=r["history"][-1]["loss"] + 1.e-7),
                    rehash=True)
        self.reject("same", lambda r: r.update(validation_loss=r["validation_loss"] + 1.e-7))
        self.reject("same", lambda r: r["adapter_export"].update(sha256="2" * 64))
        for worker in self.data["same"]["workers"]:
            worker["adapter_sha256"] = "3" * 64
        with self.assertRaisesRegex(ValueError, "Non-identical"):
            verify_quality(self.data, self.seed, HOSTS)

    def test_shrink_is_bounded_and_repeat_is_exact(self):
        self.reject("shrink", lambda r: r["history"][-1].update(loss=r["history"][-1]["loss"] + 0.01),
                    rehash=True)
        self.reject("shrink", lambda r: r.update(validation_loss=r["validation_loss"] + 0.01))
        self.reject("repeat", lambda r: r.update(validation_loss=r["validation_loss"] + 1.e-7))
        self.reject("repeat", lambda r: r["recovery"].update(checkpoint_sha256="1" * 64))
        self.reject("repeat", lambda r: r["recovery"].update(checkpoint_bytes=1234))

    def test_frames_only_for_new_traffic(self):
        original = self.data["reference"]["workers"][1]
        self.reject("same", lambda r: r["workers"][1].update(gradient_upload_bytes=original["gradient_upload_bytes"]))
        self.reject("same", lambda r: r["workers"][1].update(weights_download_bytes=0))
        self.reject("same", lambda r: r["workers"][1].update(weight_store_seconds=float("nan")))
        self.reject("repeat", lambda r: r["workers"][0].update(gradient_upload_bytes=128))

    def test_nonfinite_or_malformed_measurements(self):
        self.reject("repeat", lambda r: r.update(validation_loss=float("nan")))
        self.reject("shrink", lambda r: r.update(wall_seconds=float("inf")))
        self.reject("same", lambda r: r.update(training_seconds=r["wall_seconds"]))
        self.reject("shrink", lambda r: r["workers"][0].update(trainer_init_seconds=float("nan")))
        self.reject("shrink", lambda r: r["history"][-1].update(loss=float("nan")))

    def test_export_contract_and_presence(self):
        self.reject("reference", lambda r: r.pop("adapter_export"))
        self.reject("shrink", lambda r: r["adapter_export"].update(parameter_count=0))
        self.reject("shrink", lambda r: r["adapter_export"].update(config_sha256="bad"))
        self.reject("repeat", lambda r: r.update(adapter_export=self.data["shrink"]["adapter_export"]))


if __name__ == "__main__":
    unittest.main()
