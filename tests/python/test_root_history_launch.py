"""Two logical hosts share a real FileStore; only transfer prices and prior times are synthetic."""
from importlib.util import find_spec
import json
import unittest

from benchmarks._test_support import setUpModule, torch
from forest_p import _selection_history as history

if __package__:
    from . import test_auto_devices_launch as launches
else:
    import test_auto_devices_launch as launches


@unittest.skipUnless(torch is not None and torch.distributed.is_available() and find_spec("sqlite3"),
                     "requires torch.distributed Store and SQLite")
class RootTransferLaunchTests(unittest.TestCase):
    def test_lower_total_price_wins_across_two_logical_cpu_hosts(self):
        harness = launches.AutoDevicesLaunchTests()
        harness.setUp()
        self.addCleanup(harness.doCleanups)
        (harness.folder / "no-probes").touch()
        results = []
        for fee, expected in ((8., 0), (1., 1)):
            def run(prefix, directory):
                tasks = harness.run_hosts(prefix, steps=1, probe_budget_seconds=0., explain_selection=True,
                                          history_dir=directory, root_costs_seconds=(0., fee))
                owner, peer = [task.result() for task in tasks]
                a, b = owner.selection, peer.selection
                self.assertEqual(a["selected_ranks"], b["selected_ranks"])
                self.assertEqual(a["source"], b["source"])
                self.assertEqual(a["history_write"]["status"], "recorded")
                self.assertEqual(a["explanation"]["actual"]["steps"], 1)
                return a

            # Let the real launchers compute the environment and workload key.
            control = run(f"cold-{expected}", harness.folder / f"scratch-{expected}")
            self.assertEqual((control["source"], control["selected_ranks"]), ("budget", [0]))
            directory = harness.folder / f"history-{expected}"
            for rank, seconds in enumerate((14., 10.)):
                for _ in range(3):
                    self.assertTrue(history.record(directory, control["history_key"], 1, (rank,),
                                                   source="manual", elapsed_seconds=seconds))
            priced = run(f"priced-{expected}", directory)
            self.assertEqual(priced["history_key"], control["history_key"])
            self.assertEqual((priced["source"], priced["selected_ranks"]), ("history", [expected]))
            detail = priced["explanation"]
            self.assertEqual([e["projected_seconds"] for e in detail["candidates"]], [14., 10. + fee])
            self.assertAlmostEqual(detail["error"]["elapsed_seconds"],
                                   detail["actual"]["elapsed_seconds"] - (14., 10.)[expected])
            results.extend([0, expected])

        receipts = [json.loads(p.read_text()) for p in harness.folder.glob("entry-*.json")]
        self.assertEqual(sorted(p["node"] for p in receipts), sorted(results))
        for row in receipts:
            self.assertEqual((row["world"], row["rank"], row["allocations"], row["weight"]), (1, 0, [4], .5))
        self.assertFalse(list(harness.folder.glob("probe-*.json")))


if __name__ == "__main__":
    unittest.main()
