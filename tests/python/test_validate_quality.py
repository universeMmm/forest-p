"""Pure-Python checks of the quality benchmark, including incomplete jobs."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks import validate_quality as quality


SETTINGS = dict(target=1., every=2, limit=5)


def report(losses=(1.0001, .9999), *, batch=64, lengths=(16, 8, 12, 4, 32), seed=51801):
    """A two-step check interval and an off-interval final budget step."""
    curve = [dict(step=i, tokens=sum(lengths[:i]) * batch, loss=loss, cpu_threads=4,
                  seconds=.01, elapsed_seconds=i / 10)
             for i, loss in zip((2, 4, 5), losses)]
    last = curve[-1]
    steps, reached = last["step"], last["loss"] <= SETTINGS["target"]
    goal = dict(max_steps=5, target_loss=1., validate_every=2, reached=reached, trajectory=curve,
                first_hit_step=steps if reached else None, first_hit_tokens=last["tokens"] if reached else None,
                first_hit_seconds=last["elapsed_seconds"] if reached else None,
                training_with_validation_seconds=last["elapsed_seconds"] + .01,
                validation_seconds=sum(row["seconds"] for row in curve))
    return dict(steps=steps, batch=batch, samples=steps * batch, tokens=last["tokens"], devices=["mps"],
                sequence_lengths=list(lengths[:steps]), quality_target=goal, seed=seed, precision="float32",
                optimizer=dict(name="AdamW", lr=.001, fused=False, foreach=False, steps=steps),
                history=[dict(step=i + 1, allocations=[batch], loss=2.) for i in range(steps)],
                fixture_identity=dict(train="rows", valid="held-out", initial_weights="initial"),
                source_sha256=dict(decoder="version"), workload_config=dict(name="tiny", length=128),
                validation=dict(loss=last["loss"], tokens=2048, device="cpu", cpu_threads=4, operators="native"),
                training_seconds=goal["training_with_validation_seconds"] - goal["validation_seconds"])


def compare(left, right):
    curves = [quality.check_trajectory(r, **SETTINGS) for r in (left, right)]
    return quality.compare(left, right, curves)


class ValidationCurveTests(unittest.TestCase):
    def test_different_stopping_steps_compare_only_shared_checks(self):
        early, regular, late = report((1.,)), report(), report((1.0001, 1.00001, .99))
        self.assertAlmostEqual(compare(early, regular), .0001)
        self.assertAlmostEqual(compare(regular, early), .0001)
        self.assertAlmostEqual(compare(regular, late), .00011)
        missed = report((2., 1.3, 1.1))
        self.assertEqual(quality.check_trajectory(missed, **SETTINGS), {2: 2., 4: 1.3, 5: 1.1})

    def test_control_and_candidate_must_use_the_same_inputs_and_optimizer(self):
        # Each trajectory is internally consistent, including the total token count.
        with self.assertRaisesRegex(ValueError, "length schedules"):
            compare(report(), report((1.,), lengths=(8, 16, 12, 4, 32)))
        for key, value in (("lr", .01), ("fused", True), ("name", "Adam")):
            candidate = report()
            candidate["optimizer"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "optimizers"):
                compare(report(), candidate)
        for key, value in (("fixture_identity", dict(train="different")), ("source_sha256", dict(decoder="new")),
                           ("workload_config", dict(name="wide", length=128)), ("precision", "bf16"), ("seed", 301)):
            candidate = report()
            candidate[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(report(), candidate)

    def test_missing_checks_late_stops_and_partial_misses_are_rejected(self):
        missing = report()
        missing["quality_target"]["trajectory"].pop(0)
        for invalid in (missing, report((1., .9)), report((1.2, 1.1))):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                quality.check_trajectory(invalid, **SETTINGS)

    def test_rejects_invalid_numbers_and_inconsistent_cursors(self):
        for path, value in (
            (("optimizer", "steps"), 3), (("tokens",), 5), (("samples",), 1),
            (("quality_target", "max_steps"), 4), (("quality_target", "validate_every"), 1),
            (("quality_target", "target_loss"), .5), (("quality_target", "reached"), False),
            (("quality_target", "first_hit_step"), 2), (("quality_target", "first_hit_tokens"), 0),
            (("quality_target", "first_hit_seconds"), .01), (("validation", "loss"), 0.),
            (("training_seconds",), 0.), (("training_seconds",), float("inf")),
            (("history", 0, "allocations"), [32]),
            (("history", 1, "step"), 1),
            (("quality_target", "trajectory", 0, "tokens"), 1),
            (("quality_target", "trajectory", 0, "loss"), float("nan")),
            (("quality_target", "trajectory", 1, "loss"), float("inf")),
            (("quality_target", "trajectory", 1, "elapsed_seconds"), .2),
            (("quality_target", "trajectory", 0, "seconds"), -1.),
            (("quality_target", "trajectory", 1, "seconds"), .3),
        ):
            invalid = report()
            node = invalid
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            with self.subTest(path=path, value=value), self.assertRaises(ValueError):
                quality.check_trajectory(invalid, **SETTINGS)
        for invalid in (report(batch=0), report(lengths=(0, 8, 12, 4, 32)), report(lengths=(129, 8, 12, 4, 32))):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                quality.check_trajectory(invalid, **SETTINGS)


class QualityScriptTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "new"

    def measure(self, *, wall=4., wrong_cache=False):
        cases = [(501, None), (502, "16,8"), (503, None)]

        def fake_run(command):
            if "--make-fixture" in command:
                self.assertNotIn("--target-loss", command)
                return 10.
            seed = command[command.index("--seed") + 1]
            path = Path(command[command.index("--output") + 1])
            name = path.stem
            self.assertEqual(command[command.index("--fixture") + 1], self.folder / str(seed) / "input.pt")
            self.assertEqual(command[command.index("--steps") + 1], SETTINGS["limit"])
            self.assertEqual(command[command.index("--target-loss") + 1], SETTINGS["target"])
            self.assertEqual(command[command.index("--validate-every") + 1], SETTINGS["every"])
            self.assertEqual("--length-cycle" in command, seed == 502)
            self.assertEqual("--calibrate" in command, name == "calibrate")
            self.assertEqual("--native-operators" in command, name == "torch")
            if name in ("calibrate", "cached"):
                self.assertEqual(command[command.index("--selection-cache") + 1], path.parent / "cache")
            adaptive = name in ("auto", "calibrate", "cached")
            if name == "cpu" or (seed == 502 and name == "auto") or (seed == 503 and not adaptive):
                losses = (1.0001, 1.00001, 1.00001)
            elif name == "joint":
                losses = (1.05, .9999)
            elif name == "auto":
                losses = (1.,)
            else:
                losses = (1.0001, .9999)
            lengths = (16, 8, 16, 8, 16) if seed == 502 else (128,) * 5
            row = report(losses, seed=seed, lengths=lengths)
            if adaptive:
                source = {"auto": "budget", "calibrate": "measured", "cached": "cache"}[name]
                row["device_selection"] = dict(source="measured" if wrong_cache else source)
            path.write_text(json.dumps(row))
            return dict(single=wall, torch=6., cpu=.9, joint=1., auto=3., calibrate=5., cached=4.)[name]

        with (patch.object(quality, "CASES", cases), patch.object(quality, "run", side_effect=fake_run),
              redirect_stdout(StringIO())):
            return quality.measure(self.folder, "mps", **SETTINGS)

    def test_only_eligible_fixed_runs_can_be_baselines_and_missing_pairs_remain_visible(self):
        summary = self.measure()
        self.assertEqual(summary, json.loads((self.folder / "summary.json").read_bytes()))
        first, second, third = summary["cases"]
        self.assertFalse(first["runs"]["cpu"]["eligible"])  # Fast but did not reach the target.
        self.assertFalse(first["runs"]["joint"]["eligible"])  # Different loss at the first check.
        self.assertEqual(first["fastest_fixed"], "single")
        self.assertEqual(first["relative_gap"]["auto"], -.25)
        self.assertEqual(first["relative_gap"]["calibrate"], .25)
        self.assertEqual(first["relative_gap"]["cached"], 0.)
        self.assertIsNone(second["relative_gap"]["auto"])
        self.assertIsNone(third["fastest_fixed"])
        self.assertTrue(all(x is None for x in third["relative_gap"].values()))
        self.assertEqual(summary["comparison"]["auto"], dict(eligible_pairs=1, total=3, median=-.25, worst=-.25))
        self.assertEqual(summary["comparison"]["cached"]["eligible_pairs"], 2)

    def test_refuses_fake_cache_hit_and_invalid_wall_times(self):
        for opts in (dict(wrong_cache=True), dict(wall=0.), dict(wall=-1.), dict(wall=float("inf"))):
            self.folder = self.folder.with_name(self.folder.name + "x")
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                self.measure(**opts)

    def test_cli_refuses_invalid_budgets_before_launching_jobs(self):
        base = [quality.__file__, "--output", str(self.folder), "--accelerator", "mps"]
        for flag, value in (("--target-loss", "nan"), ("--target-loss", "-1"), ("--steps", "0"),
                            ("--validate-every", "0")):
            with (self.subTest(flag=flag, value=value), redirect_stderr(StringIO()),
                  patch.object(sys, "argv", [*base, flag, value]), patch.object(sys, "path", list(sys.path)),
                  patch("benchmarks.compare_device_selection.run") as runner):
                with self.assertRaises(SystemExit):
                    runpy.run_path(quality.__file__, run_name="__main__")
                runner.assert_not_called()
