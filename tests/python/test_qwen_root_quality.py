"""Exercise the public dev53 gate on old physical jobs and a synthetic CLI envelope.

These tests do not run a trainer, load model weights or contact remote hosts.
"""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import unittest

from benchmarks.check_qwen_macs import HOSTS
from benchmarks.qwen_cluster import _digest
from benchmarks.qwen_root_quality import RECIPE, verify_trial
from benchmarks.summarize_qwen_trials import TOLERANCE, _load


def _seal(receipt):
    receipt["sha256"] = _digest({k: v for k, v in receipt.items() if k != "sha256"})


def _fixture(old):
    seed = old["seed"]
    # Keep matching checkpoint digests and losses from one study. Simulate
    # a prompt early-exit request and the CLI's new, non-cluster receipt.
    jobs = {k: deepcopy(old["jobs"][k]) for k in ("reference", "fault", "same", "shrink")}
    cmd = jobs["fault"]["command"]
    when = cmd["cut"]["disconnected_seconds"]
    cmd["peer_failure"] = dict(exit_code=cmd["exit_codes"][1], observed_seconds=when + .5,
                               requested_seconds=when + 2.)
    job, state = jobs["shrink"], deepcopy(old["states"])
    original = job["report"]
    job["history"] = original["history"]
    worker, = original["workers"]
    check = {k: worker[k] for k in ("adapter_sha256", "trajectory_sha256", "frozen_sha256")}
    check.update(quality_ok=True, validation_tokens=375, validation_before=original["validation_before"],
                 adapter_parameters=540672, executed_steps=16)
    root = dict(command="resume-root", protocol="forest-p-local-v1", trainer_version="0.5.0.dev53",
                recipe_sha256=sha256(RECIPE.read_bytes()).hexdigest(), workload=state["workload_sha256"],
                devices=["mps"], seed=seed, steps=32, optimizer_steps=32, valid_tokens=2978,
                has_check=True, quality_ok=True, omit_frozen=True, resumed_from_step=16,
                selection=dict(source="manual", action="direct", reason="explicit_group", candidates=[],
                               selected_ranks=[0], roster=[dict(rank=0, node=0, device="mps")]),
                validation=original["validation_loss"], elapsed_seconds=original["wall_seconds"],
                recovery=dict(initial_ranks=2, executed_steps=16, batch_size=2, checkpoint_interval=8,
                              samples_by_rank=[48], retired_samples_by_rank=[16]),
                check=check, check_seconds=.1, export_seconds=.2,
                export=dict(original["adapter_export"], format="peft_qv"))
    _seal(root)
    job["report"] = root
    order = [phase for phase in old["order"] if phase in jobs]
    return dict(seed=seed, order=order, jobs=jobs, states=state)


class RootStudyQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[2] / "benchmarks/qwen-link-dev51.json"
        cls.trials = [_fixture(t) for t in _load(path)["trials"]]

    def test_exact_pair_and_root_trajectory(self):
        for trial in self.trials:
            before = deepcopy(trial)
            summary = verify_trial(trial, HOSTS)
            self.assertEqual(before, trial)
            self.assertTrue(summary["same"]["adapter_matches_reference"])
            self.assertEqual(summary["same"]["validation_gap"], 0.)
            root, jobs = summary["shrink"], trial["jobs"]
            self.assertEqual(root["cursor"], 16)
            self.assertEqual(root["new_steps"], 16)
            self.assertEqual(root["valid_tokens"], 2978)
            self.assertEqual(root["retired_samples_by_rank"], [16])
            ref = jobs["reference"]["report"]
            gap = max(abs(a["loss"] - b["loss"])
                      for a, b in zip(jobs["shrink"]["history"], ref["history"], strict=True))
            self.assertEqual(root["max_step_loss_gap"], gap)
            self.assertLessEqual(gap, TOLERANCE)
            self.assertEqual(root["validation_gap"], abs(root["validation_loss"] - ref["validation_loss"]))
            self.assertEqual(summary["timings"], {k: v["command"]["seconds"] for k, v in jobs.items()})
            fault = jobs["fault"]["command"]
            self.assertEqual(summary["stopped_seconds"], fault["seconds"] - fault["cut"]["disconnected_seconds"])
            self.assertEqual(summary["peer_exit_seconds"], .5)

    def reject(self, path, value):
        with self.subTest(path=path), self.assertRaises(ValueError):
            trial = deepcopy(self.trials[0])
            item = trial
            *keys, field = path.split(".")
            for key in keys:
                item = item[int(key)] if isinstance(item, list) else item[key]
            item[int(field) if isinstance(item, list) else field] = value
            if field != "sha256":
                _seal(trial["jobs"]["shrink"]["report"])
            verify_trial(trial, HOSTS)

    def test_fault_must_stop_after_a_confirmed_peer_failure(self):
        for key, value in (("exit_codes.0", 0), ("exit_codes.1", 255),
                           ("cut.closed", 0), ("cut.step", 8), ("cut.disconnected_seconds", .01),
                           ("peer_failure.requested_seconds", 1.), ("peer_failure.exit_code", True),
                           ("seconds", 0.), ("report_published", True), ("adapter_published", True)):
            self.reject("jobs.fault.command." + key, value)
        self.reject("jobs.fault.failure.network_error", False)
        self.reject("jobs.fault.command.after.0.intact", False)

    def test_job_boundaries_and_workload_identity(self):
        for path, value in (("order", []), ("seed", 96001), ("states.seed", 541),
                            ("states.workload_sha256", "1" * 64), ("jobs.same.command.before.1.bytes", 12),
                            ("jobs.shrink.command.after.0.bytes", 12), ("jobs.same.report.contract.seed", 0),
                            ("jobs.same.report.workers.1.starts.4", 0), ("jobs.reference.report.valid_tokens", 1),
                            ("jobs.same.command.seconds", .0001), ("jobs.shrink.command.seconds", .0001),
                            ("jobs.shrink.command.pair", True), ("jobs.reference.command.exit_codes.0", False),
                            ("jobs.shrink.command.exit_codes.0", 1), ("jobs.shrink.command.report_published", False)):
            self.reject(path, value)
        with self.assertRaises(ValueError):
            verify_trial(self.trials[0], HOSTS[::-1])

    def test_saved_optimizer_randomness_and_history_must_match(self):
        for path, value in (("fault.prefix_sha256", "1" * 64), ("fault.checkpoint_bytes", 128),
                            ("same.optimizer_sha256", "2" * 64), ("same.rng_sha256", "0" * 64),
                            ("same.model_sha256", "0" * 64), ("shrink.rng_ranks", True),
                            ("shrink.adamw_step", 16), ("shrink.adamw_states", 97),
                            ("shrink.adapter_sha256", "3" * 64), ("shrink.valid_tokens", 42)):
            self.reject("states.phases." + path, value)

    def test_root_cli_receipt_with_checksum_recomputed(self):
        for path, value in (("sha256", "wrong"), ("check.trajectory_sha256", "0" * 64),
                            ("recipe_sha256", "1" * 64), ("workload", "1" * 64), ("devices.0", "cpu"),
                            ("trainer_version", "0.5.0.dev52"), ("command", "resume"), ("omit_frozen", 1),
                            ("selection.source", "history"), ("selection.roster.0.device", "cpu"),
                            ("recovery.samples_by_rank.0", 49), ("recovery.retired_samples_by_rank.0", 0),
                            ("recovery.initial_ranks", 1), ("recovery.executed_steps", 16.),
                            ("recovery.checkpoint_interval", 1), ("optimizer_steps", 31),
                            ("check.quality_ok", False), ("check.frozen_sha256", "1" * 64),
                            ("check.adapter_parameters", 0), ("check.validation_tokens", 376),
                            ("export.tensor_count", 95), ("export.format", "state_dict"),
                            ("export.bytes", 100), ("export.config_sha256", "invalid"),
                            ("elapsed_seconds", -.1), ("export_seconds", 120), ("validation", .2)):
            self.reject("jobs.shrink.report." + path, value)

    def test_root_history_even_when_both_digests_recomputed(self):
        for step, field, value in ((1, "loss", 3.), (22, "loss", 7.), (19, "allocations", [1, 1]),
                                   (24, "allocations", [2.]), (18, "valid_tokens", 1)):
            trial = deepcopy(self.trials[0])
            job = trial["jobs"]["shrink"]
            job["history"][step][field] = value
            digest = _digest(job["history"])
            trial["states"]["phases"]["shrink"]["history_sha256"] = digest
            job["report"]["check"]["trajectory_sha256"] = digest
            _seal(job["report"])
            with self.subTest(step=step, field=field), self.assertRaises(ValueError):
                verify_trial(trial, HOSTS)
