"""Offline checks for installed Transformers starters. No model download."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks import validate_hf_templates as study


class TemplateReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path(study.__file__).parent
        cls.data = {name: json.loads((folder / f"hf-templates-{name}-dev54.json").read_bytes())
                    for name in ("cpu", "mps")}

    def mutate(self, *path, new):
        data = deepcopy(self.data["cpu"])
        row = data["trials"][0]
        for key in path[:-1]:
            row = row[key]
        row[path[-1]] = new
        data.pop("sha256")
        data["sha256"] = study._digest(data)
        with self.subTest(path=path), self.assertRaises(ValueError):
            study.verify(data)

    def test_full_set_one_wheel(self):
        self.assertEqual(len({row["wheel_sha256"] for row in self.data.values()}), 1)
        for device, data in self.data.items():
            summary = study.verify(data)
            self.assertEqual(summary["device"], device)
            self.assertEqual(summary["models"], list(study.MODELS))
            self.assertLessEqual(summary["max_restart_gap"], 1e-6)
            self.assertLessEqual(summary["max_reference_gap"], .0002)
        with TemporaryDirectory() as tmp:
            fake = Path(tmp, "wrong.whl")
            fake.touch()
            with self.assertRaisesRegex(ValueError, "Different wheel"):
                study.verify(data, fake)

    def test_correctly_hashed_partial_or_failed_results(self):
        self.mutate("recipe_sha256", new="a" * 64)
        self.mutate("seconds", "preview", new=0.)
        self.mutate("stages", "prefix", "tokens", new=13)
        self.mutate("stages", "resume", "cursor", new=0)
        self.mutate("stages", "resume", "check", "max_optimizer_difference", new=.1)
        self.mutate("stages", "full", "check", "quality_ok", new=1)
        self.mutate("stages", "full", "export", "format", new="peft_qv")
        self.mutate("reload", "fingerprints", "rng", 0, new="f" * 64)
        self.mutate("reload", "differences", "optimizer", new=.0001)
        self.mutate("reload", "validation", 1, new=123.)
        self.mutate("remaining", "counts", new=[0, 0, 2])
        self.mutate("reload", "same_counts", new=False)
