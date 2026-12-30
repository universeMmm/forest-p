"""The declared fallback is allowed only before the first task starts."""
from unittest import TestCase
from unittest.mock import Mock

from benchmarks.run_qwen_scheduling import specification, submit


class SchedulingDispatchTests(TestCase):
    def setUp(self):
        self.settings = dict(accelerator="mps", model_sha256="a"*64)
        self.spec = specification(self.settings)
        self.row = dict(kind="auto", launched=False, limit=1, fallback=None)
        self.store = Mock()
        self.single, self.shared = Mock(), Mock()
        self.store.plan.return_value = {"selected": "series"}

    def run_schedule(self):
        return submit(self.store, self.row, self.settings, self.single, self.shared,
                      iter([1., 1.25]).__next__)

    def test_predeclared_series_without_estimate(self):
        self.store.plan.return_value = {"selected": None}
        self.assertIs(self.run_schedule(), self.store.run_series.return_value)
        self.store.run_series.assert_called_once_with(self.spec, self.shared)
        self.assertEqual(self.store.plan.call_args.kwargs["max_concurrent"], 1)
        self.assertEqual(self.row["fallback"], "no_estimate")
        self.store.execute.assert_not_called()

    def test_profile_change_before_dispatch(self):
        self.store.execute.side_effect = ValueError("CPU load changed to busy. Plan again.")
        self.run_schedule()
        self.store.run_series.assert_called_once_with(self.spec, self.shared)
        self.assertEqual(self.row["rejected_s"], .25)

    def test_no_replay_after_dispatch_or_unrelated_error(self):
        for launched, message in [(True, "CPU load changed to busy. Plan again."), (False, "worker failed")]:
            self.row["launched"] = launched
            self.store.execute.side_effect = ValueError(message)
            with self.assertRaises(ValueError):
                self.run_schedule()
            self.store.run_series.assert_not_called()

    def test_failed_execution_is_not_a_request_for_replacement(self):
        self.store.execute.return_value = {"quality_ok": False}
        self.assertFalse(self.run_schedule()["quality_ok"])
        self.store.execute.assert_called_once_with(self.store.plan.return_value, self.single, open_series=self.shared)
        self.store.run_series.assert_not_called()
        self.store.run.assert_not_called()

    def test_fixed_runs_do_not_read_a_plan(self):
        for kind in ("collect_fresh", "collect_cpu", "collect_parallel", "series"):
            self.row.update(kind=kind)
            self.run_schedule()
        self.store.plan.assert_not_called()
        self.store.run_series.assert_called_once()
        self.assertEqual(self.store.run.call_count, 3)
