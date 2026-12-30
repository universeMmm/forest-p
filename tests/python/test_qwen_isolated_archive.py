"""Replay and perturb public isolation evidence. No model, SSH or PyTorch needed."""
from copy import deepcopy
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from benchmarks import check_qwen_isolated as checker
from benchmarks.check_qwen_isolated import ARCHIVE, _load, verify
from benchmarks.summarize_qwen_trials import TOLERANCE


class IsolatedEvidenceTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = _load(ARCHIVE)

    def test_replay_distinguishes_offline_branch_from_later_ssh_verification(self):
        original = deepcopy(self.archive)
        summary = verify(self.archive, check_sources=True)
        self.assertEqual(self.archive, original)
        trials = summary["trials"]
        self.assertEqual(len(trials), 3)
        self.assertEqual(summary["median"]["reference_s"], median(r["reference_s"] for r in trials))
        for row, evidence in zip(trials, self.archive["trials"], strict=True):
            same, local = row["same"], row["shrink"]
            self.assertEqual(row["seed"], evidence["seed"])
            self.assertEqual(same["recheck_s"], evidence["same"]["rechecked"]["seconds"])
            self.assertNotIn("recheck_s", local)
            self.assertEqual(local["offline_s"], evidence["isolation"]["offline_seconds"])
            self.assertEqual(local["prepare_s"], evidence["shrink"]["branch"]["prepare_seconds"])
            self.assertEqual(local["completed_s"], evidence["shrink"]["completed"]["seconds"])
            self.assertGreaterEqual(local["offline_s"], local["completed_s"])
            self.assertGreaterEqual(local["completed_s"], local["prepare_s"] + local["trainer_s"])
            self.assertEqual(same["quality"]["max_step_loss_gap"], 0)
            self.assertEqual(same["quality"]["validation_gap"], 0)
            self.assertTrue(same["quality"]["adapter_matches_reference"])
            for branch in (same, local):
                quality = branch["quality"]
                self.assertEqual((quality["cursor"], quality["new_steps"], quality["valid_tokens"]), (16, 16, 2978))
            self.assertEqual(local["quality"]["retired_samples_by_rank"], [16])
        for field in ("prepare_s", "completed_s", "offline_s", "trainer_s"):
            self.assertEqual(summary["median"]["shrink"][field], median(r["shrink"][field] for r in trials))
        self.assertLessEqual(max(summary["max_step_loss_gap"], summary["max_validation_gap"]), TOLERANCE)

    def reject_changes(self, edits):
        for path, value in edits:
            with self.subTest(path=path), self.assertRaises(ValueError):
                data = deepcopy(self.archive)
                target = data["trials"][0]
                *parts, key = path.split(".")
                for part in parts:
                    target = target[int(part)] if isinstance(target, list) else target[part]
                target[key] = value
                verify(data)

    def test_require_consent_and_isolation_with_remote_state_unknown(self):
        self.reject_changes([
            ("isolation.before_reconnect", False), ("isolation.source_unchanged", False),
            ("isolation.pending_after", False), ("isolation.no_ssh", 1),
            ("isolation.denied_without_consent", False), ("isolation.local_path", "private"),
            ("shrink.branch.original_status", "verified"), ("shrink.branch.peer_exit", "confirmed"),
            ("shrink.branch.source_unchanged", False), ("shrink.branch.independent_files", False),
            ("shrink.branch.local_group_gone", False), ("shrink.branch.peer_group", 222),
            ("shrink.completed.automatic", True), ("shrink.command.pair", True),
            ("shrink.command.export", False), ("shrink.report.transport", "TCPStore"),
            ("shrink.report.ssh_tunnel", False), ("shrink.report.workers.0.path", "private"),
            ("shrink.rechecked", self.archive["trials"][0]["same"]["rechecked"]),
        ])

    def test_original_must_still_be_protected_and_rechecked(self):
        self.reject_changes([
            ("same.lost.cut.observer_exit", 1), ("same.lost.cut.committed", 24),
            ("same.lost.exit_codes", [-15, 0]), ("same.lost.groups_gone", True),
            ("same.lost.report_published", True), ("same.lost.adapter_published", True),
            ("same.refusal.single", 0), ("same.refusal.missing", 1), ("same.refusal.unchanged", False),
            ("same.rechecked.hosts_match", False), ("same.rechecked.groups_gone", False),
            ("same.command.after.0.bytes", 17), ("same.completed.resumed_from_step", 0),
            ("same.final.content.optimizer", "0" * 64), ("same.report.workers.1.host_sha256", "c" * 64),
        ])

    def test_require_exact_copy_and_bind_both_commits_to_training(self):
        self.reject_changes([
            ("shrink.branch.source_step", 16.0), ("shrink.branch.seed", -1),
            ("shrink.branch.source_sha256", "1" * 64), ("shrink.branch.inventory_sha256", "f" * 64),
            ("shrink.command.before.0.bytes", 42), ("shrink.command.after.1.expected", "c" * 64),
            ("shrink.split.content.rng", "d" * 64), ("shrink.final.adapter", "b" * 64),
            ("shrink.final.history_sha256", "e" * 64), ("shrink.report.recovery.resumed_from_step", 8),
            ("shrink.report.workers.0.node_rank", 1), ("shrink.report.workers.0.cpu_threads", 3),
            ("shrink.report.history.17.allocations", [1, 1]),
            ("shrink.report.history.14.valid_tokens", 999), ("shrink.report.validation_loss", 8),
        ])
        # Even a consistently renamed isolated snapshot and matching receipts
        # must be rejected when the original still identifies a different file.
        data = deepcopy(self.archive)
        local = data["trials"][0]["shrink"]
        new_digest = "d" * 64
        for field in ("before", "after"):
            local["command"][field][1].update(sha256=new_digest, expected=new_digest)
        local["split"]["sha256"] = local["branch"]["source_sha256"] = new_digest
        local["branch"]["inventory_sha256"] = checker._digest(local["command"]["before"])
        with self.assertRaises(ValueError):
            verify(data)

    def test_isolation_durations_include_copy_launch_and_shutdown(self):
        self.reject_changes([
            ("isolation.offline_seconds", float("inf")), ("isolation.offline_seconds", 0.01),
            ("shrink.branch.prepare_seconds", 0), ("shrink.branch.prepare_seconds", 1e6),
            ("shrink.command.seconds", True), ("shrink.completed.seconds", 0.1),
            ("same.rechecked.seconds", 1e6), ("same.lost.confirmed_seconds", 0.1),
        ])

    def test_wrong_study_or_sources(self):
        for key, value in [("kind", "qwen-reconnect-dev52"), ("trials", self.archive["trials"][:2]),
                           ("inputs", {}), ("sources", dict.fromkeys(self.archive["sources"], "0" * 64))]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify(dict(self.archive, **{key: value}), check_sources=True)
        self.reject_changes([("order", []), ("seed", self.archive["trials"][1]["seed"])])
        data = deepcopy(self.archive)
        for stage in ("reference", "same", "shrink"):
            data["trials"][0][stage]["report"]["time_scope"] += " /local/path"
        with self.assertRaisesRegex(ValueError, "public timing"):
            verify(data)

    def test_reloaded_adapters_are_bound_to_the_isolated_study(self):
        devices = ("cpu", "mps")
        receipts = [_load(ARCHIVE.with_name(f"qwen-isolated-{d}.json")) for d in devices]
        results = verify(self.archive, reloads=receipts)["reloads"]
        self.assertEqual(set(results), set(devices))
        for device in devices:
            self.assertEqual(results[device]["count"], 9)
            self.assertLessEqual(results[device]["max_gap"], TOLERANCE)
        with self.assertRaisesRegex(ValueError, "Duplicate reload device"):
            verify(self.archive, reloads=[receipts[0], receipts[0]])
        with self.assertRaises(ValueError):
            verify(self.archive, reloads=[_load(ARCHIVE.with_name("qwen-reconnect-cpu.json"))])
        for key, value in [("phase", "duplicate"), ("adapter_sha256", "a" * 64), ("validation_loss", 7)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                receipt = deepcopy(receipts[0])
                next(r for r in receipt["deliveries"] if r["phase"] == "shrink")[key] = value
                verify(self.archive, reloads=[receipt])

    def test_collector_rejects_shared_inodes_and_renamed_copies(self):
        with TemporaryDirectory() as tmp:
            source, copy = (Path(tmp) / label for label in ("source", "copy"))
            for row in self.archive["trials"][0]["same"]["command"]["after"]:
                name = f"{row['step']:020d}-{1:020d}-{row['sha256']}.pt"
                for root in (source, copy):
                    directory = root / ("forest-p-v1-" + "a" * 64)
                    directory.mkdir(parents=True, exist_ok=True)
                    (directory / name).touch()
            checker._independent(source, copy)
            path = sorted(copy.glob("*/*.pt"))[0]
            path.rename(path.with_name(path.name.replace(f"-{1:020d}-", f"-{2:020d}-")))
            with self.assertRaisesRegex(ValueError, "names changed"):
                checker._independent(source, copy)
            sorted(copy.glob("*/*.pt"))[0].unlink()
            path.hardlink_to(source / path.relative_to(copy))
            with self.assertRaisesRegex(ValueError, "Shared checkpoint"):
                checker._independent(source, copy)

    def test_collector_keeps_only_the_expected_local_host_and_no_remote_evidence(self):
        hosts = [checker._digest("host-a"), checker._digest("host-b")]
        workers = dict(self.archive["inputs"], hosts=hosts)
        local = self.archive["trials"][0]["shrink"]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            done = root / "shrink/restart"
            done.mkdir(parents=True)
            report = deepcopy(local["report"])
            report["workers"][0]["host_sha256"] = hosts[0]
            records = {done / "workers.json": dict(workers, hosts=hosts[:1]),
                       done / "single/report.json": report, done / "single/command.json": local["command"],
                       done / "completed.json": local["completed"], done / "branch.json": local["branch"]}
            with (patch.object(checker, "_load", side_effect=lambda p: deepcopy(records[p])),
                  patch.object(checker, "_independent"), patch.object(checker, "verify_export"),
                  patch.object(checker, "generations", return_value=local["command"]["after"]),
                  patch.object(checker, "_audit", side_effect=lambda _, step, phase:
                               local["split" if step == 16 else "final"])):
                self.assertEqual(checker._collect_isolated(root, workers), local)
                report["workers"][0]["host_sha256"] = hosts[1]
                with self.assertRaises(ValueError):
                    checker._collect_isolated(root, workers)
                (done / "rechecked.json").touch()
                with self.assertRaisesRegex(ValueError, "Unexpected remote"):
                    checker._collect_isolated(root, workers)
