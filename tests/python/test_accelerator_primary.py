"""Restrict automatic selection without making an unconditional speed claim."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from forest_p import _device_selection as policy
from forest_p.cluster import AutoDevices, ClusterMembership, ClusterRank

if __package__:
    from .test_selection_load import LOCAL, REMOTE, Scope
else:
    from test_selection_load import LOCAL, REMOTE, Scope


class AcceleratorPrimaryTests(unittest.TestCase):
    def setUp(self):
        self.base = AutoDevices(lambda: None, 768, "same-job", repeats=15, accelerator_primary=True)

    def test_contract_preserves_defaults_and_does_not_override_manual_requests(self):
        self.assertNotIn("accelerator_primary", replace(self.base, accelerator_primary=False).contract())
        self.assertIs(self.base.contract()["accelerator_primary"], True)
        for values in (dict(accelerator_primary=1), dict(accelerator_primary="yes"), dict(fixed_devices=("cpu",)),
                       dict(fixed_ranks=(0,))):
            with self.subTest(values=values), self.assertRaises(ValueError):
                replace(self.base, **values)

    def test_primary_can_keep_remote_cpu_without_moving_the_data(self):
        self.assertEqual(policy._shortlist(LOCAL, self.base), ([(0,), (0, 1)], (0,), 1))
        groups, fallback, n = policy._shortlist(REMOTE, replace(self.base, root_node=1))
        self.assertEqual(fallback, (2,))
        self.assertIn((2, 1), groups)
        self.assertTrue(all(g[0] == 2 for g in groups))
        self.assertEqual(n, 1)
        groups, _, n = policy._shortlist(REMOTE, replace(self.base, max_candidates=2))
        self.assertEqual(groups, [(0,), (2,)])
        self.assertEqual(n + 2, len(policy._candidates(REMOTE, None)))
        counts = [policy._probe_plan(self.base, n) for n in (2, 3)]
        self.assertEqual([r["probe_steps"] for r in counts], [32, 48])
        self.assertEqual([r["skip_reason"] for r in counts], [None, "insufficient_amortization"])

    def test_no_eligible_device_fails_before_launch(self):
        pool = ClusterMembership(2, 0, (ClusterRank(0, 0, 0, "A", "cpu"), ClusterRank(1, 0, 1, "B", "cuda:0")))
        with self.assertRaisesRegex(ValueError, "eligible accelerator"):
            policy._shortlist(pool, replace(self.base, root_node=0))
        self.assertEqual(policy._shortlist(pool, self.base)[0], [(1,), (1, 0)])
        one = ClusterMembership(1, 0, (ClusterRank(0, 0, 0, "A", "cuda:0"),))
        result = policy.select(one, self.base, None, None, None, ()).selection
        self.assertEqual((result["selected_ranks"], result["source"]), ([0], "only_device"))
        self.assertEqual(result["plan"]["skip_reason"], "only_eligible_group")
        self.assertEqual(result["plan"]["probe_steps"], 0)

    def test_candidate_order_cache_isolation_and_zero_budget(self):
        fake = SimpleNamespace(get_num_threads=lambda: 4, version=SimpleNamespace(git_version="v"))
        with TemporaryDirectory() as temporary, patch.object(policy, "require_torch", return_value=fake), \
                patch.object(policy, "detect_environment", return_value={}), \
                patch("forest_p._experiment_context.context_key", return_value="same"):
            def run(p):
                scope, visited = Scope(), []

                def probe(candidate, phase):
                    group = candidate.selection["selected_ranks"]
                    visited.append(group)
                    for i in range(len(group)):
                        scope.set(f"{phase}/workers/elapsed/{i}", json.dumps([.05] * 16))
                r = policy.select(LOCAL, p, scope, probe, lambda ks: self.assertTrue(scope.check(ks)), ())
                return r.selection, visited

            job = replace(self.base, cache_dir=Path(temporary))
            initial, groups = run(job)
            self.assertEqual(groups, [[0], [0, 1]])
            self.assertEqual(initial["plan"]["pruned_candidates"], 1)
            self.assertTrue(initial["plan"]["accelerator_primary"])
            for primary, source in ((False, "budget"), (True, "cache")):
                decision, groups = run(replace(job, accelerator_primary=primary, probe_budget_seconds=0.))
                self.assertEqual((decision["source"], groups), (source, []))
                self.assertEqual(decision["selected_ranks"], [0])

