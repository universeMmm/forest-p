"""Tamper and replay checks for the public dev51 two-Mac queue receipts."""
from copy import deepcopy
from importlib.util import find_spec
import unittest

from benchmarks import check_qwen_mac_queue as archive


@unittest.skipUnless(find_spec("sqlite3"), "SQLite unavailable")
class MacQwenArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.public = archive._load(archive.DEFAULT)

    def setUp(self):
        self.data = deepcopy(self.public)
        self.trials = self.data["trials"]
        self.auto = self.trials[2]["requests"][0]
        self.first, self.second = self.auto["execution"]["tasks"]

    def reject(self, message):
        with self.assertRaisesRegex(ValueError, message):
            archive.verify(self.data)

    def test_complete_archive_and_split_only_replay(self):
        result = archive.verify(self.data)
        self.assertEqual(result["requests"], 28)
        held = result["rounds"][2:]
        self.assertEqual(len(held), 4)
        self.assertEqual([r["chosen"] for r in held], ["split"] * 4)
        for row in held:
            self.assertGreater(row["overlap"]["auto"], 0)
            self.assertEqual(row["best"], "split")
        self.assertEqual([s["chosen"] for s in result["split_only"]["replay"]], ["local", "split"])
        self.assertEqual(result["split_only"]["missing_helper"], "local")
        self.assertGreater(result["prior_cost_seconds"], result["split_only"]["cost_seconds"])
        self.assertEqual(result["absence"]["chosen"], "local")
        self.assertEqual(result["absence"]["first_seed"], 95305)

    def test_absence_probe_cannot_claim_the_helper_was_present(self):
        self.data["absence"]["peer"] = True
        self.reject("helper")

    def test_absence_probe_is_not_a_holdout_sample(self):
        full = archive.verify(self.data)
        self.data["absence"] = None
        without = archive.verify(self.data)
        self.assertIsNone(without.pop("absence"))
        full.pop("absence")
        self.assertEqual(full, without)

    def test_explicit_source_check(self):
        self.data["inputs"]["files"]["benchmarks/qwen_cluster.py"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Source files"):
            archive.verify(self.data, check_sources=True)

    def test_reordered_or_removed_control(self):
        self.trials[1]["requests"].reverse()
        self.reject("Wrong seed")
        self.trials[1]["requests"].reverse()
        self.trials[3]["requests"].pop()
        self.reject("zip")

    def test_host_reassigned(self):
        self.second["attempts"][0]["result"]["report"]["workers"][0]["host_sha256"] = archive.HOSTS[0]
        self.reject("assigned host")

    def test_failed_or_retried_jobs_do_not_count(self):
        self.first["retries"] = 1
        self.reject("retried")
        self.first["retries"] = 0
        self.auto["execution"]["history"]["outcomes"][0]["accepted"] = False
        self.reject("rejected")

    def test_serial_receipts_cannot_be_claimed_as_parallel(self):
        shift = self.first["end_seconds"]
        for row in [self.second, self.second["attempts"][0]]:
            row["start_seconds"] += shift
            row["end_seconds"] += shift
        self.second["attempts"][0]["elapsed_seconds"] = self.second["end_seconds"] - self.second["start_seconds"]
        self.auto["seconds"] += shift
        self.auto["execution"]["makespan_seconds"] += shift
        self.reject("overlap")

    def test_outer_duration_includes_worker_and_history(self):
        self.auto["seconds"] = self.auto["execution"]["makespan_seconds"] / 2
        self.reject("Execution mismatch")

    def test_changed_priors_require_new_forecast(self):
        split = self.trials[0]["requests"][-1]
        split["seconds"] += 1
        split["execution"]["makespan_seconds"] += 1
        self.reject("forecast")

    def test_cannot_change_observation_count_or_reuse_holdout_data(self):
        self.auto["plan"]["observations"][0]["samples"] += 1
        self.reject("forecast")

    def test_wrong_quality_aggregate_or_seed(self):
        original = deepcopy(self.trials[0]["quality"])
        self.trials[0]["quality"]["95301"]["trajectory"] += .01
        self.reject("quality differences")
        self.trials[0]["quality"] = original
        self.second["attempts"][0]["result"]["seed"] -= 1
        self.reject("Misrouted")

    def test_weights_and_preflight_are_bound_to_this_job(self):
        self.data["preflight"]["contract"]["batch_size"] *= 2
        self.reject("Preflight used")
        self.data["preflight"]["weights"]["sha256"] = "0" * 64
        self.reject("Invalid preflight")


if __name__ == "__main__":
    unittest.main()
