"""Check early routing and offline helpers without reaching a remote host."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from examples import fleet_request as fleet


class FleetRequestTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.args = SimpleNamespace(count=1, steps=12, history=Path(tmp.name), conservative=False,
                                    peers={}, env="lab", mode="auto", plan_only=True)

    def submit(self, *, preview=False, mode="auto"):
        self.args.mode, self.args.plan_only = mode, preview
        return fleet.request(self.args, 40)

    @staticmethod
    def work(args, mode, seeds, steps, cache):
        return {"jobs": [dict(seed=s, samples=[7 * steps], validation=.2,
                              quality={"quality_ok": True}) for s in seeds]}

    def test_cold_preview_does_not_run_or_create_history(self):
        with patch.dict(fleet.runner, submit=None):
            row = self.submit(preview=True)
        self.assertEqual((row["reason"], row["chosen"]), ("no_eligible_history", "m5cpu"))
        self.assertEqual(list(self.args.history.iterdir()), [])

    def test_absent_manual_helper_never_runs(self):
        self.args.peers = {2: (["ssh", "-S", str(self.args.history / "missing")], "lab")}
        with patch.object(fleet.subprocess, "run", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "no active SSH"):
                self.submit(mode="linux")
            self.assertIn("linux", self.submit(preview=True)["unavailable"])
        with self.assertRaisesRegex(ValueError, "three jobs"):
            self.submit(mode="parallel")

    def test_history_scope_and_unavailable_helper(self):
        self.args.peers = {2: "remote"}
        with patch.object(fleet, "connected", return_value=True), patch.dict(fleet.runner, submit=self.work):
            self.assertEqual(self.submit(mode="linux")["recorded"], "recorded")
            self.assertEqual(self.submit()["chosen"], "linux")
            self.args.steps = 13
            self.assertEqual(self.submit(preview=True)["prices_s"], {})
            self.args.steps = 12
            self.args.count = 3
            self.assertEqual(self.submit(preview=True)["prices_s"], {})
            self.args.count = 1
        with patch.object(fleet, "connected", return_value=False):
            self.assertEqual(self.submit(preview=True)["chosen"], "m5cpu")

    def test_failure_does_not_submit_a_second_time(self):
        calls = []
        def broken(args, mode, *rest):
            calls.append(mode)
            raise RuntimeError("bad worker")

        with patch.dict(fleet.runner, submit=broken):
            with self.assertRaisesRegex(RuntimeError, "Training failed"):
                self.submit()
        self.assertEqual(calls, ["m5cpu"])

    def test_gain_at_the_threshold_is_not_sufficient(self):
        cost = dict(status="measured", selected_forecast=dict(high_seconds=9.5),
                    baseline_forecast=dict(low_seconds=10.))
        plan = dict(selected="joint", min_gain=.05, plans={"single": {"makespan_seconds": 10.}},
                    history={"payback": cost})
        self.assertTrue(fleet.prefer_single(plan))
        cost["selected_forecast"]["high_seconds"] = 9.49
        self.assertFalse(fleet.prefer_single(plan))
        cost["status"] = "limited"
        self.assertTrue(fleet.prefer_single(plan))
        plan["plans"]["single"] = None
        self.assertFalse(fleet.prefer_single(plan))
