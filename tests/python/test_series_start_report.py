"""Check cold-start accounting offline with synthetic prices and worker results."""
import unittest

from benchmarks.compare_series_start import _check_result, _expected, _stable


CONFIG = dict(steps=3, batch_size=3, lengths=[4, 9], microbatch_size=2)
ORDER = ("cpu", "mps")


def _row(device="cpu"):
    actual = dict(steps=3, training_seconds=.125, elapsed_seconds=.25)
    selection = dict(source="manual", selected_ranks=[ORDER[::-1].index(device)],
                     roster=[dict(device="mps"), dict(device="cpu")], cache_written=False,
                     plan=dict(completed_candidates=0), candidates=[], calibration_seconds=.03125,
                     explanation=dict(actual=actual, execution=dict(mode="inline")))
    metrics = dict(quality_ok=True, validation=.7, losses=[.9, .8, .7], normalization="tokens",
                   steps=3, optimizer_steps=3, allocations=[[3], [3], [3]], token_counts=[9, 21, 7],
                   max_scheduler_difference=None, max_state_difference=0., max_optimizer_difference=0.,
                   validation_difference=1.e-7, max_loss_difference=2.e-4)
    return dict(quality_ok=True, seed=19, devices=[device], resumed_from_step=0, steps=3,
                optimizer_steps=3, valid_tokens=37, metrics=metrics, selection=selection,
                run_seconds=.375, check_seconds=.0625)


class SeriesStartReportTests(unittest.TestCase):
    def test_stability_includes_boundary_and_discards_only_the_unstable_prefix(self):
        self.assertEqual(_stable([]), [])
        for edge in (85., 115.):
            self.assertEqual(_stable([100., edge]), [100., edge])
        self.assertEqual(_stable([100., 100., 115.01, 116.]), [115.01, 116.])
        self.assertEqual(_stable([100., 100., 84.99]), [84.99])
        # 117 fits the last sample's interval but not the running median's.
        self.assertEqual(_stable([100., 100., 114., 117.]), [117.])
        self.assertEqual(_stable([100., 101., 102., 103., 104., 105.]), [101., 102., 103., 104., 105.])

    def test_first_measurement_and_ties_respect_declared_order(self):
        for devices in (ORDER, ORDER[::-1]):
            first = devices[0]
            self.assertEqual(_expected(devices, dict(cpu=[], mps=[]), 1),
                             ("first", first, None, "declaration_order"))
            self.assertEqual(_expected(devices, dict(cpu=[7.], mps=[7.]), 2),
                             ("confirm", first, None, "pending_measurement"))
            self.assertEqual(_expected(devices, dict(cpu=[7., 7.], mps=[6.75, 7.25]), 4),
                             ("execute", first, first, "qualified_plan"))

    def test_unmeasured_alternative_needs_room_for_confirmation_and_reuse(self):
        for devices in (ORDER, ORDER[::-1]):
            first, other = devices
            prices = {first: [6.], other: []}
            self.assertEqual(_expected(devices, prices, 3), ("compare", other, None, "unmeasured_alternative"))
            for remaining in (2, 1):
                self.assertEqual(_expected(devices, prices, remaining),
                                 ("confirm", first, None, "pending_measurement"))
        # A time jump revokes the previously qualified price.
        self.assertEqual(_expected(ORDER, dict(cpu=[5., 5., 8.], mps=[7.]), 3),
                         ("confirm", "mps", None, "pending_measurement"))

    def test_confirmation_must_strictly_clear_margin_before_the_last_batch(self):
        execute = ("execute", "cpu", "cpu", "qualified_plan")
        # 95 * 1.15 == 115 * .95, so an equal or near-equal bound cannot switch.
        for seconds in (95., 95. - 1.e-12, 96.):
            self.assertEqual(_expected(ORDER, dict(cpu=[115., 115.], mps=[seconds]), 2), execute)
        prices = dict(cpu=[115., 115.], mps=[94.])
        self.assertEqual(_expected(ORDER, prices, 2), ("confirm", "mps", "cpu", "gain_margin"))
        self.assertEqual(_expected(ORDER, prices, 1), execute)

    def test_device_seed_and_step_identity(self):
        for device in ORDER:
            _check_result(_row(device), 19, device, CONFIG)
        for change in (dict(seed=20), dict(devices=["mps"]), dict(steps=4), dict(optimizer_steps=2),
                       dict(quality_ok=False), dict(resumed_from_step=1), dict(valid_tokens=38)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                _check_result(_row() | change, 19, "cpu", CONFIG)

    def test_same_token_total_does_not_hide_bad_step_or_failed_reference(self):
        for change in (dict(token_counts=[10, 20, 7]), dict(allocations=[[3], [2], [3]]),
                       dict(normalization="samples"), dict(quality_ok=False), dict(losses=[.9, .8, float("nan")]),
                       dict(validation=float("inf")), dict(max_loss_difference=.000201),
                       dict(max_optimizer_difference=.003), dict(max_state_difference=-1.)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                row = _row()
                row["metrics"].update(change)
                _check_result(row, 19, "cpu", CONFIG)

    def test_no_hidden_probes_or_wrong_rank(self):
        for change in (dict(selected_ranks=[0]), dict(source="budget"), dict(cache_written=True),
                       dict(plan={"completed_candidates": 1}), dict(candidates=["cpu"])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                row = _row()
                row["selection"].update(change)
                _check_result(row, 19, "cpu", CONFIG)

    def test_nested_timing_must_include_reference_and_selection(self):
        for value in (0., -.1, float("nan"), .2):
            with self.subTest(check=value), self.assertRaises(ValueError):
                _check_result(_row() | dict(check_seconds=value), 19, "cpu", CONFIG)
        with self.assertRaises(ValueError):
            _check_result(_row() | dict(run_seconds=.25), 19, "cpu", CONFIG)
        with self.assertRaises(ValueError):
            row = _row()
            row["selection"]["explanation"]["actual"]["training_seconds"] = .25
            _check_result(row, 19, "cpu", CONFIG)
