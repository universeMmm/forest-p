"""Verify the launch study with deterministic profiles and no tensor runtime."""
from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks import validate_explained_selection as study
from forest_p import _device_selection as selection
from forest_p._selection_explanation import completed, explain


class ExplainedSelectionStudyTests(unittest.TestCase):
    def simulate(self, joint, *, accelerator="mps", overwrite=False):
        profiles = [dict(ranks=[0], setup_seconds=.5, step_seconds=[.2, .09, .1, .11]),
                    dict(ranks=[0, 1], setup_seconds=.75, step_seconds=[.1] + [.03 if joint else .3] * 3)]
        steps = 19
        policy = selection.AutoDevices(self.fail, steps, "copy", accelerator_primary=True, explain_selection=True)
        commands = []

        def invoke(args, cwd):
            self.assertEqual(cwd, study.ROOT)
            self.assertNotIn("--history-dir", args)
            self.assertNotIn("--preview-devices", args)
            self.assertIn("--accelerator-primary", args)
            self.assertEqual(args[args.index("--steps") + 1], str(steps))
            self.assertEqual(args[args.index("--timing-window-steps") + 1], "8")
            commands.append(args)
            if "--calibrate" in args:
                source = "measured"
                cache = Path(args[args.index("--cache-dir") + 1])
                self.assertTrue(selection._write(cache / "study.json", profiles))
            else:
                self.assertEqual(args[args.index("--probe-budget-seconds") + 1], "0")
                source = "cache" if "--cache-dir" in args else "budget"
                if source == "cache" and overwrite:
                    Path(args[args.index("--cache-dir") + 1], "rewrite").touch()
            decision = (dict(selected_ranks=[0], candidates=[]) if source == "budget"
                        else selection._score(policy, profiles))
            decision.update(source=source, calibration_seconds=3. if source == "measured" else .02)
            devices = [[accelerator, "cpu"][r] for r in decision["selected_ranks"]]
            windows = []
            for start, end in ((1, 8), (9, 16), (17, 19)):
                n = end + 1 - start
                samples = [7 * n] if len(devices) == 1 else [5 * n, 2 * n]
                windows.append(dict(first_step=start, last_step=end, optimizer_steps=n,
                                    samples_by_rank=samples, training_seconds=.2 * n))
            job = dict(devices=devices, selection=source, steps=steps, loss=.98, validation=1.,
                       completed_candidates=2 if source == "measured" else 0, timing_windows=windows)
            if "--explain-selection" in args:
                detail = explain(policy, decision, [0])
                job["selection_explanation"] = completed(detail, 6., (3.8, steps), steps)
            return json.dumps(job)

        clock = iter(range(0, 80, 10))
        with (TemporaryDirectory() as path, patch.object(study, "subprocess", SimpleNamespace(check_output=invoke)),
              patch.object(study, "time", SimpleNamespace(perf_counter=lambda: next(clock)))):
            result = study._exercise(Path(path), accelerator, steps)
            self.assertNotIn(path, json.dumps(result, allow_nan=False))
        self.assertEqual(len(commands), 4)
        self.assertEqual(result["cache_hits"], 2)
        self.assertTrue(result["passed"])
        return result

    def test_both_winners_allow_slow_real_training_and_partial_last_window(self):
        for joint, device in ((False, "mps"), (True, "cuda:0")):
            with self.subTest(device=device):
                result = self.simulate(joint, accelerator=device)
                first, hit, plain, direct = result["jobs"]
                self.assertEqual(hit["devices"], [device, "cpu"] if joint else [device])
                self.assertEqual(plain["devices"], hit["devices"])
                self.assertNotIn("selection_explanation", plain)
                self.assertGreater(first["selection_explanation"]["error"]["elapsed_seconds"], 0.)
                self.assertEqual(direct["selection_explanation"]["comparison_status"], "no_forecast")
                self.assertEqual(result["validation_difference"], 0.)

    def test_mutated_caches_and_reports_fail(self):
        with self.assertRaisesRegex(ValueError, "rewrote"):
            self.simulate(False, overwrite=True)
        result = self.simulate(True)
        for edit in (
            lambda jobs, raw: raw[0].update(setup_seconds=1.),
            lambda jobs, raw: jobs[1].update(selection="measured"),
            lambda jobs, raw: jobs[1]["timing_windows"][0].update(samples_by_rank=[1, 4]),
            lambda jobs, raw: jobs[0]["timing_windows"][1].update(training_seconds=.2),
            lambda jobs, raw: jobs[1]["selection_explanation"]["error"].update(other_seconds=0.),
            lambda jobs, raw: jobs[0]["selection_explanation"]["actual"].update(elapsed_seconds=8.),
            lambda jobs, raw: jobs[1]["selection_explanation"]["candidates"][0].update(training_seconds=0.),
            lambda jobs, raw: jobs[0]["selection_explanation"]["vs_fallback"].update(after_selection_seconds=0.),
            lambda jobs, raw: jobs[2].update(selection_explanation={}),
            lambda jobs, raw: jobs[2].update(validation=float("nan")),
            lambda jobs, raw: jobs[3].update(validation=.99),
            lambda jobs, raw: jobs[3]["selection_explanation"].update(error={}),
        ):
            with self.subTest(line=edit.__code__.co_firstlineno):
                jobs, raw = deepcopy((result["jobs"], result["profiles"]))
                edit(jobs, raw)
                with self.assertRaises(ValueError):
                    study._verify(jobs, raw, "mps", result["steps"])

    def test_invalid_requests_do_not_train_or_replace_the_output(self):
        with TemporaryDirectory() as directory, patch.object(study, "_exercise") as run:
            output = Path(directory) / "receipt.json"
            for accel, steps in (("cpu", "24"), ("cuda:0", "3"), ("mps", "24")):
                if accel == "mps":
                    output.write_text("existing")
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    study.main(["--output", str(output), "--accelerator", accel, "--steps", steps])
            self.assertEqual(output.read_text(), "existing")
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
