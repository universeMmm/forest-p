"""Offline checks of exported adapter and reload bindings, without model packages."""
from copy import deepcopy
import unittest

from benchmarks import reload_qwen_link as audit


class LinkReloadTests(unittest.TestCase):
    def setUp(self):
        base = audit._RECIPE["frozen_sha256"]
        self.reports, entries = {}, []
        for seed in (41, 42):
            jobs = dict(repeat={})
            for phase, cursor in zip(audit.PHASES, (0, 16, 16, 8), strict=True):
                param = audit._digest([seed, phase, "parameter"])
                hashes = dict(sha256=audit._digest([seed, phase, "file"]), config_sha256="c" * 64)
                jobs[phase] = dict(contract=dict(audit._RECIPE, seed=seed),
                                   recovery=dict(resumed_from_step=cursor), optimizer_steps=32,
                                   validation_tokens=375, validation_loss=4.,
                                   adapter_export=dict(**hashes, tensor_count=96, parameter_count=540672),
                                   workers=[dict(adapter_sha256=param, frozen_sha256=base)])
                entries.append(dict(**hashes, seed=seed, phase=phase, adapter_sha256=param,
                                    validation_tokens=375, validation_loss=4., reported_loss=4., gap=0.))
            self.reports[seed] = jobs
        self.summary = dict(kind="qwen-link-reload-v1", count=8, max_gap=0., device="mps", tolerance=.0002,
                            frozen_sha256=base, versions=audit.VERSIONS.copy(), deliveries=entries)
        self.first = entries[0]

    def check(self):
        return audit.verify_reloads(self.summary, self.reports)

    def test_all_phases_and_seeds(self):
        self.summary["deliveries"].reverse()
        self.assertEqual(self.check(), self.summary)

    def test_repeat_cannot_replace_damaged(self):
        self.summary["deliveries"][-1]["phase"] = "repeat"
        with self.assertRaisesRegex(ValueError, "seed and phase"):
            self.check()

    def test_missing_or_repeated_adapter(self):
        self.summary["deliveries"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.check()
        self.summary["deliveries"].append(deepcopy(self.first))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.check()

    def test_state_binding(self):
        for key in ("sha256", "config_sha256", "adapter_sha256"):
            original = self.first[key]
            self.first[key] = "b" * 64
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "adapter differs"):
                self.check()
            self.first[key] = original

    def test_frozen_fingerprint(self):
        self.summary["frozen_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "frozen base"):
            self.check()

    def test_worker_mismatch(self):
        self.reports[42]["same"]["workers"][0]["frozen_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "Workers"):
            self.check()

    def test_wrong_resume_boundary(self):
        self.reports[41]["damaged"]["recovery"]["resumed_from_step"] = 16
        with self.assertRaisesRegex(ValueError, "endpoint"):
            self.check()

    def test_reload_tolerance_and_maximum(self):
        self.summary["device"] = "cpu"
        self.first["validation_loss"] += .0001
        gap = self.first["validation_loss"] - 4.
        self.first["gap"] = gap
        with self.assertRaisesRegex(ValueError, "maximum"):
            self.check()
        self.summary["max_gap"] = gap
        self.assertEqual(self.check()["max_gap"], gap)
        self.first["validation_loss"] += .0002
        self.first["gap"] = self.summary["max_gap"] = self.first["validation_loss"] - 4.
        with self.assertRaisesRegex(ValueError, "validation"):
            self.check()

    def test_changed_token_count(self):
        self.first["validation_tokens"] -= 1
        with self.assertRaisesRegex(ValueError, "validation"):
            self.check()


if __name__ == "__main__":
    unittest.main()
