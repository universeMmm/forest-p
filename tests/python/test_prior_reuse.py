"""Keep the dev32 supplementary runs separate from the current release's measurements."""
from copy import deepcopy
from math import fsum
from pathlib import Path
import unittest

from benchmarks import check_prior_reuse as check


class MatchedPriorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = check._load(Path(check.__file__).with_name("prior-reuse-m5.json"))

    def test_actual_votes_and_charges(self):
        out = check.replay(self.raw)
        self.assertEqual(out["trainer_version"], "0.5.0.dev32")
        self.assertEqual((out["training_runs"], out["reused"]), (4, 2))
        self.assertEqual((out["observed_profile_count"], out["actual_vote_count"]), (0, 2))
        self.assertEqual([c["seed"] for c in out["comparisons"]], [55411, 55412])
        charges = []
        for raw, pair in zip(self.raw["comparisons"], out["comparisons"], strict=True):
            joint = raw["runs"]["profiles"]
            zero = raw["runs"]["zero"]
            self.assertEqual(joint["devices"], ["mps", "cpu"])
            self.assertEqual(zero["devices"], ["mps"])
            self.assertAlmostEqual(pair["saving_s"], zero["wall_s"] - joint["wall_s"])
            self.assertLessEqual(pair["validation_difference"], .0002)
            charges.append(joint["preview"]["wall_s"])
        self.assertAlmostEqual(out["with_previews_saving_s"], out["saving_s"] - fsum(charges))

    def test_do_not_rewrite_the_original_environment_or_old_preview(self):
        for change in (
            lambda data: data.update(trainer_version="0.5.0.dev33"),
            lambda data: data.update(history_sha256="0" * 64),
            lambda data: data.update(trainer_sha256="0" * 64),
            lambda data: data.update(archive_sha256="0" * 64),
            lambda data: data["comparisons"][0]["runs"]["profiles"]["preview"]["report"]["estimate"].update(profile_count=2),
            lambda data: data["comparisons"][0]["runs"]["profiles"]["decision"].update(selected_ranks=[0]),
            lambda data: data["comparisons"][0]["runs"]["zero"].update(loss=1.),
            lambda data: data["comparisons"][1].update(steps=512),
            lambda data: data["comparisons"][0].update(saving_s=0.),
            lambda data: data.update(with_previews_saving_s=data["saving_s"]),
        ):
            raw = deepcopy(self.raw)
            change(raw)
            with self.subTest(line=change.__code__.co_firstlineno), self.assertRaises(ValueError):
                check.replay(raw)


if __name__ == "__main__":
    unittest.main()
