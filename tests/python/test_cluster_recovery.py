"""Exercise three-host recovery evidence without launching workers."""
from copy import deepcopy
import json
import unittest

from benchmarks import check_cluster_recovery as review


class RecoveryArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(review.DEFAULT.read_bytes())

    def test_archive(self):
        result = review.verify(self.data)
        self.assertEqual(result["phases"], 6 * len(self.data["runs"]))
        self.assertEqual(set(result["max_errors"]), set(review.ERRORS))

    def test_multiple_runs_and_roundoff(self):
        run = self.data["runs"][0]
        other = deepcopy(run)
        other["phases"][4]["workers"][0]["validation"] += 1e-8
        data = dict(schema=1, runs=[run, other])
        self.assertEqual(review.verify(data)["runs"], 2)
        other["phases"][0]["workers"][2]["torch"] = "changed"
        other["phases"][2]["workers"][2]["torch"] = "changed"
        with self.assertRaises(ValueError):
            review.verify(data)

    def test_structure_and_snapshot_lineage(self):
        for data in (None, {}, dict(schema=True, runs=self.data["runs"]), dict(schema=1, runs=[])):
            with self.assertRaises(ValueError):
                review.verify(data)
        for mutate in (
            lambda p: p.reverse(),
            lambda p: p.pop(),
            lambda p: p[0]["workers"].pop(),
            lambda p: p[1]["snapshots"].update({"4": "f"*64}),
            lambda p: p[2]["snapshots"].update({"2": "a"*64}),
            lambda p: p[3]["snapshots"].clear(),
            lambda p: p[4]["snapshots"].update({"4": "X"*64}),
            lambda p: p[5]["snapshots"].update({"4": "b"*64}),
            lambda p: p[5].update(wall_s=float("inf")),
        ):
            data = deepcopy(self.data)
            mutate(data["runs"][0]["phases"])
            with self.assertRaises(ValueError):
                review.verify(data)

    def test_worker_evidence(self):
        for phase, rank, path, value in (
            ("reference", 0, ("indices", 0, 1), True),
            ("reference", 2, ("device",), "mps"),
            ("reference", 1, ("digest",), "0"*64),
            ("reference", 0, ("check", "max_optimizer_difference"), -1),
            ("fault", 0, ("failed_node",), 1),
            ("fault", 2, ("before_step",), 2),
            ("fault", 2, ("indices", 2), [4, 5, 6]),
            ("same", 1, ("indices", 0), [3, 4]),
            ("same", 2, ("indices", 2), [4, 6, 5]),
            ("same", 1, ("package",), "other"),
            ("same", 2, ("python",), "other"),
            ("strict", 0, ("rejected",), False),
            ("strict", 1, ("indices", 2), [4]),
            ("shrink", 0, ("allocations", 1), [3, 2, 2]),
            ("shrink", 1, ("samples",), [7, 7]),
            ("shrink", 1, ("retired",), []),
            ("shrink", 0, ("check", "quality_ok"), False),
            ("shrink", 0, ("check", "max_state_difference"), 1.0),
            ("shrink", 0, ("validation",), 1.0),
            ("repeat", 0, ("updates",), 6),
            ("repeat", 1, ("cursor",), 2),
            ("repeat", 0, ("losses", 1), float("nan")),
            ("repeat", 1, ("indices", 3), [3, 4, 5, 6]),
        ):
            with self.subTest(phase=phase, rank=rank, path=path):
                data = deepcopy(self.data)
                phases = data["runs"][0]["phases"]
                target = phases[review.PHASES.index(phase)]["workers"][rank]
                for part in path[:-1]:
                    target = target[part]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    review.verify(data)

    def test_changed_weights_even_when_all_workers_agree(self):
        for name in ("same", "repeat"):
            data = deepcopy(self.data)
            phase = data["runs"][0]["phases"][review.PHASES.index(name)]
            for worker in phase["workers"]:
                worker["digest"] = "f"*64
            with self.assertRaises(ValueError):
                review.verify(data)
