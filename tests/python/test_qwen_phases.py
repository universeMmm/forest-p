"""Offline Qwen launch accounting. No imports from the training stack."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from benchmarks import qwen_cluster
from benchmarks.compare_qwen_cluster import compare
from benchmarks.qwen_phases import phase_seconds, record_phases

if __package__:
    from .test_compare_qwen_cluster import _report
else:
    from test_compare_qwen_cluster import _report


class QwenPhasesTests(unittest.TestCase):
    def setUp(self):
        self.report = _report("single", ["cpu"], ["a"], 8.)
        self.report.update(validation_before_seconds=.25, validation_seconds=.5)
        record_phases(self.report, 100., 100.25, 102.25, 105.25)

    def test_validation_is_counted_once_and_outside_covers_both_ends(self):
        result = phase_seconds(self.report, 9.)
        self.assertEqual(result, dict(script_setup=.25, startup=2., loading=2.75,
                                     training=1., validation=.75, finalization=1.5, outside=.75))
        self.assertEqual(sum(result.values()), 9.)
        self.assertNotIn("outside", self.report["phase_seconds"])
        record_phases(self.report, None, 100.25, 102.25, 105.25)
        self.assertEqual(phase_seconds(self.report, 8.)["script_setup"], 0.)

    def test_published_cli_report_has_durations_only(self):
        def launch(worker, *, args, **options):
            _, stage = args
            row = dict(self.report, _phase_marks=[102.25, 105.25])
            del row["phase_seconds"], row["wall_seconds"]
            stage.write_text(json.dumps(row), encoding="utf-8")

        clock = Mock()
        clock.perf_counter.side_effect = [100.25, 108.25]
        modules = {"torch": Mock(), "forest_p.cluster": Mock(launch=launch)}
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, modules), \
                patch.object(qwen_cluster, "_SCRIPT_START", 100.), patch.object(qwen_cluster, "time", clock), \
                patch.dict("os.environ"):
            target = Path(tmp) / "output.json"
            args = qwen_cluster.parse_args(["--model-dir", tmp, "--output", str(target)])
            self.assertEqual(qwen_cluster.run(args), self.report)
            self.assertEqual(json.loads(target.read_bytes()), self.report)

    def test_existing_comparison_mixes_legacy_and_new_reports(self):
        a = _report("single", ["mps"], ["a"], 5.)
        pair = _report("local-pair", ["mps", "cpu"], ["a", "a"], 4.)
        old = deepcopy(self.report)
        del old["phase_seconds"]
        self.assertEqual(compare(a, old, pair), compare(a, self.report, pair))
        with self.assertRaises(ValueError):
            phase_seconds(old, 9.)

    def test_invalid_parent_intervals_and_phases(self):
        for elapsed in (8.24, -1, None, True, float("nan"), float("inf")):
            with self.subTest(elapsed=elapsed), self.assertRaises(ValueError):
                phase_seconds(self.report, elapsed)
        for updates in (dict(loading=0), dict(training=True), dict(script_setup=-.1),
                        dict(validation=float("inf")), dict(startup=float("nan")),
                        dict(finalization=1.6), dict(outside=.75),
                        dict(training=1.25, validation=.5), dict(validation=.5, loading=3.)):
            row = deepcopy(self.report)
            row["phase_seconds"].update(updates)
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                phase_seconds(row, 9.)

    def test_exclude_nonfresh_launches_and_inconsistent_report_totals(self):
        for change in (dict(recovery={}), dict(adapter_export={}), dict(contract=dict(mode="local-pair")),
                       dict(training_seconds=.9), dict(validation_before_seconds=True),
                       dict(validation_seconds=.7), dict(wall_seconds=8.1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                phase_seconds(dict(self.report, **change), 9.)
