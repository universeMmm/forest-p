"""Synthetic, CPU-only receipt checks for Qwen single-device comparisons."""

from copy import deepcopy
import json
import math
import unittest

from benchmarks.audit_qwen_history import compare_runs
from benchmarks.qwen_cluster import _digest
if __package__:
    from .test_compare_qwen_cluster import _rehash, _report
else:
    from test_compare_qwen_cluster import _rehash, _report


def _launch(device):
    report = _report("single", [device], ["local"], 2.)
    return dict(seed=report["contract"]["seed"], status=0, device="cpu" if device == "cpu" else "accelerator",
                file="run.json", start_s=.5, end_s=3., report=report)


class HistoryComparisonTests(unittest.TestCase):
    def setUp(self):
        self.reference = _launch("mps")
        self.current = _launch("cpu")

    def reject(self, row, message=None):
        for args in ((self.reference, row), (row, self.reference)):
            result = compare_runs(*args)
            self.assertFalse(result["quality_ok"])
            self.assertTrue(result["errors"])
            if message:
                self.assertIn(message, " ".join(result["errors"]))
            self.assertIsNone(result["max_abs_difference"])
            self.assertIsNone(result["validation_loss_difference"])
            json.dumps(result, allow_nan=False)

    def test_same_or_different_devices_and_updated_adapters(self):
        for devices in (("mps", "cpu"), ("cpu", "cuda:0"), ("cuda:2", "cuda:2"), ("cpu", "cpu")):
            with self.subTest(devices=devices):
                reference, current = map(_launch, devices)
                current.update(start_s=5., end_s=12.)
                current["report"]["workers"][0]["adapter_sha256"] = _digest("different final state")
                current["report"]["wall_seconds"] = 6.
                original = deepcopy((reference, current))
                self.assertEqual(compare_runs(reference, current),
                                 dict(quality_ok=True, errors=[], max_abs_difference=0.,
                                      validation_loss_difference=0.))
                self.assertEqual((reference, current), original)

    def test_tolerance_inclusive_and_absolute_differences(self):
        self.reference["report"]["validation_before"] = 0.
        current = self.current["report"]
        current["validation_before"] = .0002
        current["validation_loss"] -= .00011
        current["history"][0]["loss"] += .00015
        _rehash(current)
        result = compare_runs(self.reference, self.current)
        self.assertTrue(result["quality_ok"], result["errors"])
        self.assertEqual(result["max_abs_difference"], .0002)
        self.assertAlmostEqual(result["validation_loss_difference"], .00011)
        self.assertEqual(compare_runs(self.current, self.reference), result)

    def test_excess_loss_keeps_diagnostics_for_before_after_and_trajectory(self):
        for where in ("validation_before", "validation_loss", "trajectory step 2"):
            with self.subTest(where=where):
                row = _launch("cpu")
                report = row["report"]
                if where.startswith("trajectory"):
                    report["history"][1]["loss"] -= .0003
                    _rehash(report)
                else:
                    report[where] += .0003
                result = compare_runs(self.reference, row)
                self.assertFalse(result["quality_ok"])
                self.assertIn(where, " ".join(result["errors"]))
                self.assertAlmostEqual(result["max_abs_difference"], .0003)
                expected = .0003 if where == "validation_loss" else 0.
                self.assertAlmostEqual(result["validation_loss_difference"], expected)

    def test_invalid_process_evidence_or_device_role(self):
        for change in (dict(seed=123), dict(seed=True), dict(status=False), dict(status=1),
                       dict(error="timeout"), dict(errors=["failed"]), dict(start_s=-1.),
                       dict(start_s=True), dict(end_s=math.inf), dict(end_s=math.nan),
                       dict(end_s=.5), dict(end_s=2.), dict(file=""), dict(device="joint"),
                       dict(device="accelerator"), dict(report=None)):
            with self.subTest(change=change):
                self.reject(dict(self.current, **change))
        self.reject(dict(_launch("mps"), device="cpu"), "device mismatch")
        self.reject(dict(self.current, report=_report("local-pair", ["mps", "cpu"], ["local"] * 2, 2.)), "mode")

    def test_contract_fingerprints_seed_and_software_must_match(self):
        changes = {field: _digest("new") for field in ("config_sha256", "train_sha256", "validation_sha256",
                                                       "initial_adapter_sha256", "frozen_sha256")}
        changes.update(seed=123, lr=.0002, max_length=64, transformers="other", peft="other",
                       trainable_parameters=64)
        for field, value in changes.items():
            with self.subTest(field=field):
                row = _launch("cpu")
                row["report"]["contract"][field] = value
                if field == "seed":
                    row["seed"] = value
                if field == "frozen_sha256":
                    row["report"]["workers"][0][field] = value
                self.reject(row, field)

    def test_worker_and_shard_receipts(self):
        changes = dict(host_sha256=_digest("other"), torch="other", cpu_threads=3, microbatch_size=2,
                       device="mps", starts=[0, 1], samples=[2, 1], resumed_from_step=1,
                       node_rank=1, rank=True, trainer_init_seconds=3.,
                       frozen_sha256=_digest("changed"),
                       adapter_sha256=self.current["report"]["contract"]["initial_adapter_sha256"])
        for field, value in changes.items():
            with self.subTest(field=field):
                row = _launch("cpu")
                row["report"]["workers"][0][field] = value
                self.reject(row)

    def test_trajectory_digest_and_each_steps_tokens_even_when_totals_match(self):
        report = self.current["report"]
        first, second = report["history"]
        first["valid_tokens"], second["valid_tokens"] = second["valid_tokens"], first["valid_tokens"]
        self.reject(self.current, "trajectory digest")
        _rehash(report)
        self.reject(self.current, "Step 1 valid_tokens mismatch")
        first["valid_tokens"] = True
        _rehash(report)
        self.reject(self.current, "step valid_tokens")

    def test_malformed_or_inconsistent_reports_are_not_scored(self):
        for row in (None, 1, {}, dict(self.current, report={})):
            self.reject(row)
        changes = dict(training_seconds=2., wall_seconds=0., validation_seconds=math.inf,
                       validation_before=math.nan, validation_loss=True, validation_tokens=4,
                       valid_tokens=1, optimizer_steps=1, workers=[None], contract=None,
                       time_scope="changed", byte_scope="changed", history=[None, None],
                       recovery={}, adapter_export={}, transport="TCPStore", errors=["incomplete"])
        for field, value in changes.items():
            with self.subTest(field=field):
                row = _launch("cpu")
                row["report"][field] = value
                self.reject(row)
