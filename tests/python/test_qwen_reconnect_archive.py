"""Replay and corrupt published dual SSH loss evidence without workers or torch."""
from copy import deepcopy
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from benchmarks import check_qwen_reconnect as checker
from benchmarks.check_qwen_reconnect import ARCHIVE, _load, verify
from benchmarks.summarize_qwen_trials import TOLERANCE


class ReconnectArchiveTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = _load(ARCHIVE)

    def test_replay(self):
        original = deepcopy(self.archive)
        summary = verify(self.archive, check_sources=True)
        self.assertEqual(self.archive, original)
        rows = summary["trials"]
        self.assertEqual(len(rows), 3)
        self.assertEqual(summary["median"]["reference_s"], median(t["reference_s"] for t in rows))
        for row, trial in zip(rows, self.archive["trials"], strict=True):
            self.assertEqual(row["seed"], trial["seed"])
            self.assertEqual(row["reference_s"], trial["reference"]["completed"]["seconds"])
            for label in ("same", "shrink"):
                timing, branch = row[label], trial[label]
                lost = branch["lost"]
                self.assertEqual(timing["stop_s"], lost["exit_seconds"] - lost["cut"]["seconds"])
                self.assertGreaterEqual(timing["pending_s"], timing["stop_s"])
                self.assertEqual(timing["recheck_s"], branch["rechecked"]["seconds"])
                self.assertEqual(timing["completed_s"], branch["completed"]["seconds"])
                self.assertEqual(summary["median"][label]["completed_s"], median(t[label]["completed_s"] for t in rows))
                quality = timing["quality"]
                self.assertEqual((quality["cursor"], quality["new_steps"], quality["valid_tokens"]), (16, 16, 2978))
                if label == "same":
                    self.assertTrue(quality["adapter_matches_reference"])
                    self.assertEqual((quality["max_step_loss_gap"], quality["validation_gap"]), (0, 0))
        self.assertLessEqual(max(summary["max_step_loss_gap"], summary["max_validation_gap"]), TOLERANCE)

    def test_reloaded_adapters_match_both_devices(self):
        devices = ("cpu", "mps")
        receipts = [_load(ARCHIVE.with_name(f"qwen-reconnect-{device}.json")) for device in devices]
        result = verify(self.archive, reloads=receipts)
        self.assertEqual(set(result["reloads"]), set(devices))
        for device in devices:
            self.assertEqual(result["reloads"][device]["count"], 9)
            self.assertLessEqual(result["reloads"][device]["max_gap"], TOLERANCE)
        with self.assertRaisesRegex(ValueError, "Duplicate reload device"):
            verify(self.archive, reloads=[receipts[0], receipts[0]])

    def test_wrong_reload_study_seed_phase_or_parameters(self):
        receipt = _load(ARCHIVE.with_name("qwen-reconnect-cpu.json"))
        for key, value in [("kind", "qwen-link-reload-v1"), ("device", "cuda"), ("count", 8),
                           ("seed", -1), ("phase", "damaged"), ("adapter_sha256", "0" * 64),
                           ("validation_loss", 9), ("validation_tokens", 374)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                data = deepcopy(receipt)
                target = data if key in data else data["deliveries"][0]
                target[key] = value
                verify(self.archive, reloads=[data])

    def reject_changes(self, edits):
        for path, value in edits:
            with self.subTest(path=path), self.assertRaises(ValueError):
                data = deepcopy(self.archive)
                row = data["trials"][0]
                *parts, key = path.split(".")
                for part in parts:
                    row = row[int(part)] if isinstance(row, list) else row[part]
                row[key] = value
                verify(data)

    def test_no_unverified_takeover(self):
        self.reject_changes([
            ("same.lost.cut.observer_exit", False), ("shrink.lost.cut.committed", 8),
            ("same.lost.cut.master_exit", 255), ("same.lost.exit_codes", [-15, 1]),
            ("shrink.lost.groups_gone", True), ("same.lost.peer_observed", False),
            ("same.lost.report_published", True), ("shrink.lost.adapter_published", True),
            ("shrink.refusal.single", 0), ("same.refusal.pair", 3.0),
            ("same.refusal.missing", 1), ("shrink.refusal.unchanged", False),
            ("same.rechecked.hosts_match", False), ("shrink.rechecked.groups_gone", False),
            ("same.rechecked.inventory_sha256", "a" * 64), ("shrink.completed.automatic", True),
            ("same.completed.phase", "single"), ("shrink.completed.resumed_from_step", 0),
            ("same.command.peer_observed", True), ("shrink.command.export", False),
            ("same.rechecked.local_group", 123), ("shrink.report.workers.0.path", "/local"),
        ])

    def test_no_changed_checkpoint_or_worker(self):
        self.reject_changes([
            ("seed", 0), ("order", []), ("reference.command.before", [1]),
            ("same.lost.after.0.bytes", 1), ("shrink.command.before.1.intact", False),
            ("same.command.after.0.step", 7), ("shrink.command.after.1.bytes", 42),
            ("same.command.after.3.bytes", 57), ("reference.split.content.rng", "a" * 64),
            ("same.final.content.optimizer", "b" * 64), ("shrink.split.content.model", "c" * 64),
            ("same.split.adapter", "d" * 64), ("shrink.final.adapter", "e" * 64),
            ("reference.final.history_sha256", "f" * 64), ("shrink.split.seed", True),
            ("same.report.workers.0.host_sha256", "0" * 64), ("shrink.report.workers.0.cpu_threads", 1),
            ("same.report.adapter_export.sha256", "2" * 64),
        ])

    def test_time_includes_verification_and_shutdown(self):
        self.reject_changes([
            ("reference.command.exit_seconds", 0.01), ("same.lost.detected_seconds", 0.01),
            ("shrink.lost.stop_seconds", 0.01), ("same.lost.confirmed_seconds", 0.01),
            ("same.rechecked.seconds", float("nan")), ("shrink.rechecked.seconds", 1e6),
            ("shrink.command.seconds", True), ("same.completed.seconds", 0.01),
        ])

    def test_wrong_inputs_and_sources(self):
        for name in ("engine", "versions", "files", "sources"):
            data = deepcopy(self.archive)
            if name == "sources":
                data["sources"]["benchmarks/run_qwen_reconnect.py"] = "0" * 64
            else:
                data["inputs"][name] = None
            with self.subTest(name=name), self.assertRaises(ValueError):
                verify(data, check_sources=True)

    def test_collection_checks_and_redacts_real_rank_order(self):
        hosts = [checker._digest("worker-0"), checker._digest("worker-1")]
        workers = dict(self.archive["inputs"], hosts=hosts)
        shrink = self.archive["trials"][0]["shrink"]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            report = deepcopy(shrink["report"])
            report["workers"][0]["host_sha256"] = hosts[0]
            records = {
                root / "fault/workers.json": workers,
                root / "fault/pair/command.json": shrink["lost"],
                root / "refusal.json": shrink["refusal"],
                root / "restart/workers.json": dict(workers, hosts=hosts[:1]),
                root / "restart/single/command.json": shrink["command"],
                root / "restart/single/report.json": report,
                root / "restart/completed.json": shrink["completed"],
                root / "restart/rechecked.json": shrink["rechecked"],
            }
            with (patch.object(checker, "_load", side_effect=lambda path: deepcopy(records[path])),
                  patch.object(checker, "verify_export"),
                  patch.object(checker, "_saved_state", return_value=dict(status="verified")),
                  patch.object(checker, "generations", return_value=shrink["command"]["after"]),
                  patch.object(checker, "_audit", side_effect=lambda _, step, label:
                               shrink["split" if step == 16 else "final"])):
                self.assertEqual(checker._collect_branch(root, "shrink", workers), shrink)
                report["workers"][0]["host_sha256"] = hosts[1]
                with self.assertRaises(ValueError):
                    checker._collect_branch(root, "shrink", workers)
                report["workers"][0]["host_sha256"] = hosts[0]
                (root / "denied-pair").mkdir()
                with self.assertRaises(ValueError):
                    checker._collect_branch(root, "shrink", workers)
