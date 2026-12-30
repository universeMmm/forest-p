"""Controlled CPU counters and clock. No native probes or real waits."""

from collections import namedtuple
import json
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from forest_p import _cpu_load as load


Mac = namedtuple("Mac", "user nice system idle")
Linux = namedtuple("Linux", "user nice system idle iowait irq softirq steal guest guest_nice")
Windows = namedtuple("Windows", "user system idle interrupt dpc")


def snapshots(*increments):
    return [[type(row)(*(v * i for v in row)) for row in increments] for i in range(4)]


def windows(*fractions):
    rows = [[Mac(100., 0., 0., 300.)]]
    for fraction in fractions:
        prior = rows[-1][0]
        rows.append([Mac(prior.user + .04 * fraction, 0., 0., prior.idle + .04 * (1 - fraction))])
    return rows


class CpuLoadTests(unittest.TestCase):
    def sample(self, rows, *, interval=.04):
        now = 0.

        def advance(_):
            nonlocal now
            now += interval

        counter = Mock(side_effect=rows)
        dependency = SimpleNamespace(cpu_times=counter)
        with patch.dict("sys.modules", {"psutil": dependency}), \
                patch.object(load, "perf_counter", lambda: now), \
                patch.object(load, "sleep", side_effect=advance) as sleep:
            report = load.observe()
        self.assertTrue(load.validate(report), report)
        self.assertNotIn("private", json.dumps(report, allow_nan=False))
        if report["status"] != "unavailable":
            self.assertEqual(counter.call_args_list, [call(percpu=True)] * 4)
            self.assertEqual(sleep.call_args_list, [call(.04)] * 3)
            self.assertAlmostEqual(report["seconds"], .12)
        return report

    def test_lazy_optional_dependencies(self):
        original_import = __import__
        requests = []

        def track(name, *args, **kwargs):
            if name.split(".")[0] in ("psutil", "torch"):
                requests.append(name)
                raise ImportError(name)
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", track):
            runpy.run_path(load.__file__)
        self.assertFalse(requests)
        with patch.dict("sys.modules", {"psutil": None}), patch.object(load, "sleep") as sleep:
            report = load.observe()
        self.assertEqual(report["status"], "unavailable")
        self.assertTrue(load.validate(report))
        sleep.assert_not_called()

    def test_median_boundaries_and_mixed_extremes(self):
        for expected, fractions in [
            ("clear", [0., .35, .45]), ("busy", [1., .55, .46]), ("uncertain", [.38, .46, .54]),
            ("uncertain", [.35, .55, .55]), ("uncertain", [.1, .2, .8])
        ]:
            with self.subTest(fractions=fractions):
                report = self.sample(windows(*fractions))
                self.assertEqual(report["status"], expected)
                self.assertEqual(report["logical_cpus"], 1)
                self.assertEqual(report["busy_fractions"], fractions)

    def test_weight_by_cpu_time_instead_of_averaging_per_core_percentages(self):
        rows = snapshots(Mac(.01, .01, .01, 0.), Mac(0., 0., 0., .05))
        report = self.sample(rows)
        self.assertEqual(report["logical_cpus"], 2)
        self.assertEqual(report["busy_fractions"], [.375] * 3)

    def test_linux_guest_and_iowait_windows_interrupt_and_dpc(self):
        linux = Linux(.004, .004, .003, .016, .008, .002, .002, .001, .002, .002)
        self.assertEqual(self.sample(snapshots(linux))["busy_fractions"], [.4] * 3)
        windows_cpu = Windows(.01, .01, .02, .005, .004)
        self.assertEqual(self.sample(snapshots(windows_cpu))["busy_fractions"], [.5] * 3)

    def test_invalid_or_stalled_core_invalidates_all_windows(self):
        valid = windows(.2, .2, .2)
        cpu = valid[2][0]
        for bad in ([], [cpu, cpu], valid[1], [cpu._replace(user=99.)], [cpu._replace(system=-1.)],
                    [cpu._replace(nice=True)], [cpu._replace(idle=float("nan"))],
                    [cpu._replace(idle=float("inf"))], [Windows(100.1, 0., 300.1, 0., 0.)],
                    OSError("private diagnostic"), RuntimeError("private diagnostic")):
            with self.subTest(bad=bad):
                report = self.sample([valid[0], valid[1], bad, valid[3]])
                self.assertEqual(report, dict(status="unavailable", logical_cpus=0,
                                              busy_fractions=[], seconds=.08))
        stalled = snapshots(Mac(.04, 0., 0., 0.), Mac(0., 0., 0., 0.))
        self.assertEqual(self.sample(stalled)["status"], "unavailable")

    def test_short_coverage_or_nonmonotonic_clock_is_unavailable(self):
        self.assertEqual(self.sample(snapshots(Mac(.001, 0., 0., 0.)))["status"], "unavailable")
        for interval in (.005, 0., -.01, float("inf"), float("nan")):
            with self.subTest(interval=interval):
                self.assertEqual(self.sample(windows(.1, .1, .1), interval=interval)["status"], "unavailable")

    def test_clock_failure_and_reversal_during_setup_are_nonfatal(self):
        denied = OSError("private diagnostic")
        for times in ([denied], [1., 1., denied, denied], [1., .99, 1.01], [1., float("inf"), 1.01]):
            dependency = SimpleNamespace(cpu_times=Mock(side_effect=windows(.1, .1, .1)))
            with self.subTest(times=times), patch.dict("sys.modules", {"psutil": dependency}), \
                    patch.object(load, "perf_counter", side_effect=times), patch.object(load, "sleep"):
                report = load.observe()
                self.assertEqual(report["status"], "unavailable")
                self.assertTrue(load.validate(report))

    def test_validation_requires_exact_field_types_ranges_and_derived_status(self):
        valid = dict(status="clear", logical_cpus=8, seconds=.12, busy_fractions=[.1, .2, .3])
        self.assertTrue(load.validate(json.loads(json.dumps(valid))))
        for invalid in (None, [], {}, dict(valid, extra=True), dict(valid, status="busy"),
                        dict(valid, status="unknown"), dict(valid, busy_fractions=[.1, .1, .6])):
            self.assertFalse(load.validate(invalid))
        for field, values in {
            "logical_cpus": (True, 0, -1, 1., 2**40),
            "seconds": (True, 1, -.01, .001, float("nan"), float("inf")),
            "busy_fractions": ((), (.1, .2, .3), [.1], [.1] * 4, [.1, .1, 0], [False, .1, .1],
                               [.1, .1, -.01], [.1, .1, 1.01], [.1, .1, float("nan")], [.1, .1, float("inf")])
        }.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    self.assertFalse(load.validate(dict(valid, **{field: value})))
        absent = dict(status="unavailable", logical_cpus=0, seconds=0., busy_fractions=[])
        self.assertTrue(load.validate(absent))
        self.assertFalse(load.validate(dict(absent, logical_cpus=1)))
        self.assertFalse(load.validate(dict(absent, busy_fractions=[.1])))
