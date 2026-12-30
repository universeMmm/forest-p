"""Falsification cases for the offline CPU load recheck experiment."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

from benchmarks import probe_cpu_recheck as probe
from benchmarks.summarize_qwen_trials import _load
from forest_p import _cpu_load


def reading(*fractions, cpus=10):
    status = _cpu_load._status(fractions) if fractions else "unavailable"
    return dict(status=status, busy_fractions=list(fractions), logical_cpus=cpus if fractions else 0,
                seconds=.12 if fractions else .0)


class RecheckRuleTests(unittest.TestCase):
    def test_four_consistent_windows_and_no_opposite_evidence(self):
        # Exhaust both inclusive boundaries and the undecided interval.
        triples = [reading(*values) for values in product((.35, .45, .55), repeat=3)]
        for first, second in product(triples, repeat=2):
            state, attempted = probe._decision(first, second, .13, strict=True)
            if first["status"] != "uncertain":
                self.assertEqual((state, attempted), (first["status"], False))
                continue
            merged = first["busy_fractions"] + second["busy_fractions"]
            expected = ("clear" if merged.count(.35) >= 4 and .55 not in merged else
                        "busy" if merged.count(.55) >= 4 and .35 not in merged else "uncertain")
            self.assertEqual(state, expected)
            self.assertEqual(attempted, first["busy_fractions"].count(.45) == 2)

    def test_elapsed_deadline_and_loss_of_cpu_observations(self):
        side = reading(.3, .4, .5)
        clear = reading(.3, .2, .1)
        self.assertEqual(probe._decision(side, clear, probe.BUDGET, strict=True), ("clear", True))
        for sample, elapsed in [(clear, probe.BUDGET + 1.e-8), (reading(), .13),
                                (reading(.1, .1, .1, cpus=8), .13)]:
            self.assertEqual(probe._decision(side, sample, elapsed, strict=True), ("uncertain", True))
        self.assertEqual(probe._decision(reading(), clear, .14, strict=True), ("unavailable", False))

    def test_replacement_can_hide_an_actual_transition(self):
        mixed, clear = reading(.2, .6, .1), reading(.2, .2, .2)
        self.assertEqual(probe._decision(mixed, clear, .12, strict=False), ("clear", True))
        self.assertEqual(probe._decision(mixed, clear, .12, strict=True), ("uncertain", False))

    def test_future_sample_only_scores_and_overruns_are_charged(self):
        first = dict(load=reading(.4, .45, .55), wall_s=.13)
        second = dict(load=reading(.6, .6, .6), wall_s=.14)
        clear = dict(load=reading(.1, .1, .1), wall_s=.13)
        late = dict(second, wall_s=.27)
        result = probe._score([(first, second, clear), (first, second, first),
                               (first, second, second), (first, late, second)], strict=True)
        self.assertEqual(result["attempts"], 4)
        self.assertAlmostEqual(result.pop("extra_seconds"), .69)
        self.assertEqual(result, dict(attempts=4, over_budget=1, max_seconds=.27,
                                     abstained=1, same=1, opposite=1, unresolved=1))


class ProbeReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = _load(Path(probe.__file__).with_name("cpu-recheck-m5.json"))

    def test_report_does_not_sample_or_run_background_work(self):
        with patch.object(_cpu_load, "observe", side_effect=AssertionError), \
                patch.object(probe, "cpu_competition", side_effect=AssertionError):
            out = probe.replay(self.archive)
        self.assertEqual(out["all"]["trials"], 72)
        for group in ("fixed", "changing"):
            row = out[group]
            self.assertEqual(row["trials"], 36)
            self.assertEqual(row["latest"]["attempts"], row["initial"].get("uncertain", 0))
            self.assertLessEqual(row["guarded"]["attempts"], row["latest"]["attempts"])
            for rule in ("latest", "guarded"):
                counts = row[rule]
                self.assertEqual(counts["attempts"], sum(counts[k] for k in
                                 ("same", "opposite", "unresolved", "abstained")))

    def test_incomplete_trials_pressure_gaps_and_misreported_clocks(self):
        for edit in (lambda d: d["records"].pop(),
                     lambda d: d.update(total_s=.1),
                     lambda d: d["records"][1][0]["end"].update(expired=True),
                     lambda d: d["records"][0][0].update(workers=True),
                     lambda d: d["records"][0][0]["samples"][1].update(wall_s=.001),
                     lambda d: d["records"][0][0]["samples"][2]["load"].update(status="invalid")):
            raw = deepcopy(self.archive)
            edit(raw)
            with self.assertRaises(ValueError):
                probe.replay(raw)

    def test_previous_qwen_archive_is_only_screened_at_plan_and_before_dispatch(self):
        raw = _load(Path(probe.__file__).with_name("qwen-scheduling-m5.json"))
        result = probe.audit_schedule(raw)
        self.assertEqual(result["samples"], 48)
        self.assertEqual(len(result["opposite_endpoints"]), 6)
        self.assertEqual(result["possible_rechecks"], {"20-fresh/before": "busy", "21-auto/plan": "clear",
                                                       "21-auto/before": "busy"})
