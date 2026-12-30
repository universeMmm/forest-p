"""Exercise the CLI study's assertions with synthetic timings and no training workers."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks import validate_direct_reuse as study
from forest_p import _cpu_load, _device_selection as selection, _selection_history as history

if __package__:
    from .test_selection_load import LOCAL, Scope, report
else:
    from test_selection_load import LOCAL, Scope, report


class DirectReuseValidationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.records = []
        self.clock = 100.
        mock_runtime = SimpleNamespace(get_num_threads=lambda: 4, version=SimpleNamespace(git_version="fake"))
        for guard in (patch.object(selection, "require_torch", return_value=mock_runtime),
                      patch.object(selection, "detect_environment", return_value={}),
                      patch.object(history.time, "time", lambda: self.clock)):
            guard.start()
            self.addCleanup(guard.stop)
        self.key = self.preview()["history_key"]

    def preview(self, *, age=3600., status=None):
        policy = selection.AutoDevices(self.fail, 48, "fake", history_dir=self.root, accelerator_primary=True,
                                       probe_budget_seconds=0., reuse_calibrations=True, max_age_seconds=age,
                                       check_cpu_load=status is not None)
        scope = Scope()
        with patch.object(_cpu_load, "observe", return_value=report(status or "clear")):
            return selection.select(LOCAL, policy, scope, self.fail, lambda keys: self.assertTrue(scope.check(keys)),
                                    (), preview=True)

    def collect(self, joint=False, drift=False):
        trial = dict(seconds=3., candidates=[
            dict(ranks=[0], setup_seconds=.125, step_seconds=[.25] * 4),
            dict(ranks=[0, 1], setup_seconds=.125, step_seconds=[.125 if joint else .5] * 4)])
        ranks = [0, 1] if joint else [0]
        predicted = 6.125 if joint else 12.125
        elapsed = predicted * (2 if drift else 1)
        self.assertTrue(history.record(self.root, self.key, 48, ranks, source="measured", elapsed_seconds=elapsed,
                                       predicted_seconds=predicted, calibration=trial))
        self.records.append(dict(ranks=ranks, predicted_s=predicted, elapsed_s=elapsed, calibration=trial))
        self.clock += 1

    def test_verified_preview_uses_both_records_and_shrinking_ttl_does_not_delete_them(self):
        self.collect(joint=True)
        self.collect(joint=True)
        initial = self.preview()
        self.assertEqual(study._verify_vote(initial, self.records, 48), "accepted")
        self.assertEqual(initial["selected_ranks"], [0, 1])
        expired = self.preview(age=study.TTL)
        study._empty(expired)
        self.assertEqual(expired["history_key"], self.key)
        with self.assertRaises(ValueError):
            study._empty(initial)
        self.assertEqual(self.preview()["estimate"], initial["estimate"])
        initial["estimate"]["candidates"][0]["projected_seconds"] += .25
        with self.assertRaisesRegex(ValueError, "projection"):
            study._verify_vote(initial, self.records, 48)

    def test_conflicting_votes_are_reported_without_claiming_reuse(self):
        self.collect()
        self.collect(joint=True)
        preview = self.preview()
        self.assertEqual(study._verify_vote(preview, self.records, 48), "profile_disagreement")
        preview["source"] = "profiles"
        with self.assertRaises(ValueError):
            study._verify_vote(preview, self.records, 48)

    def test_drift_cannot_be_counted_as_reuse(self):
        self.collect(drift=True)
        self.collect(drift=True)
        preview = self.preview()
        self.assertEqual(study._verify_vote(preview, self.records, 48), "prediction_drift")
        preview["estimate"]["profile_count"] = 2
        with self.assertRaises(ValueError):
            study._verify_vote(preview, self.records, 48)

    def test_synthetic_load_states_never_use_unguarded_history(self):
        self.collect()
        self.collect()
        for state in ("clear", "uncertain", "busy", "unavailable"):
            with self.subTest(state=state):
                preview = self.preview(status=state)
                study._guarded(preview, self.key)
                preview["history_key"] = self.key
                with self.assertRaises(ValueError):
                    study._guarded(preview, self.key)

    def test_cli_sequence_checks_all_four_synthetic_launch_receipts(self):
        # Replace the CLI with a deterministic writer. Exercise the real SQLite
        # records and previews, including the exact order of lifetime changes.
        commands = []

        def invoke(args, cwd):
            commands.append(args)
            self.assertNotIn("--cache-dir", args)
            self.assertEqual(args[args.index("--history-dir") + 1], str(self.root))
            measure = "--calibrate" in args
            vote = {}
            if measure:
                self.collect()
                source = "measured"
            else:
                self.assertIn("--reuse-calibrations", args)
                self.assertEqual(args[args.index("--probe-budget-seconds") + 1], "0")
                ttl = float(args[args.index("--max-age-seconds") + 1]) if "--max-age-seconds" in args else 3600.
                decision = self.preview(age=ttl, status="clear" if "--check-cpu-load" in args else None)
                if "--preview-devices" in args:
                    return json.dumps(decision)
                source = decision["source"]
                vote["profile_reuse"] = decision["plan"]["profile_reuse"]
                self.assertTrue(history.record(self.root, self.key, 48, [0], source=source, elapsed_seconds=12.))
                self.clock += 1
            return json.dumps(dict(selection=source, devices=["mps"], steps=48, validation=1.,
                                   completed_candidates=2 if measure else 0,
                                   history_write=dict(status="recorded", reason="committed", full_calibration=measure),
                                   **vote))

        ticks = iter(range(0, 280, 20))
        with (patch.object(study, "subprocess", SimpleNamespace(check_output=invoke)),
              patch.object(study, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))):
            result = study._exercise(self.root, "mps", 48)
        self.assertEqual(len(commands), 7)
        self.assertTrue(result["direct_reuse_observed"])
        self.assertEqual([r["source"] for r in result["records"]], ["measured", "measured", "profiles", "budget"])
        self.assertNotIn(str(self.root), json.dumps(result, allow_nan=False))

    def test_validation_includes_all_four_jobs(self):
        jobs = [dict(validation=v) for v in (1., 1.0001, 1., 1.)]
        self.assertAlmostEqual(study._quality(jobs), .0001)
        for invalid in (.9998, float("nan")):
            jobs[3]["validation"] = invalid
            with self.assertRaises(ValueError):
                study._quality(jobs)


if __name__ == "__main__":
    unittest.main()
