"""Check the missing boundary scenarios with no devices, storage or training."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.check_installation import _offline_package
from benchmarks.replay_batch_boundaries import _PACKAGE, _eligible, main, replay
from benchmarks.summarize_qwen_trials import _load


class BatchBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _load(Path(__file__).resolve().parents[2] / "benchmarks/qwen-queue-m5.json")

    def test_verified_archive_totals_keep_single_and_concurrent_batches_intact(self):
        original = deepcopy(self.data)
        with _offline_package(_PACKAGE), patch("forest_p._cpu_load.observe", side_effect=AssertionError), \
                patch("forest_p._experiment_store.recent", side_effect=AssertionError), \
                patch("subprocess.run", side_effect=AssertionError):
            result = replay(self.data)
        self.assertEqual(self.data, original)
        self.assertEqual(result["combined"], dict(batches=22, recorded=7, minimum=5, maximum=14))
        for name, expected, unchanged in (("queue", (9, 3, 3, 6), 3), ("controls", (13, 4, 2, 8), 2)):
            group = result[name]
            self.assertEqual(tuple(group[k] for k in ("batches", "recorded", "minimum", "maximum")), expected)
            self.assertEqual(group["unchanged"], dict(single=1, parallel=2, recorded=unchanged))
        self.assertEqual([r["label"] for r in result["queue"]["serial"]], ["00-primary", "08-auto", "13-auto"])
        self.assertEqual(len(result["controls"]["serial"]), 5)

    def test_fresh_import_skips_device_detection_even_with_an_installed_runtime(self):
        class NoProbes:
            def find_spec(self, fullname, path=None, target=None):
                if fullname in ("torch", "psutil"):
                    raise AssertionError(fullname)

        with patch.dict(sys.modules), patch.object(sys, "meta_path", [NoProbes(), *sys.meta_path]), \
                patch("subprocess.run", side_effect=AssertionError):
            for name in list(sys.modules):
                # Reload the planner and the factories that cache its RunEstimate type together.
                if name in ("forest_p", "benchmarks") or name.startswith(("forest_p.", "benchmarks.")):
                    del sys.modules[name]
            replay(self.data)
            self.assertNotIn("forest_p", sys.modules)

    def test_shared_boundary_can_save_at_most_one_when_endpoints_differ(self):
        first, uncertain, _ = replay(self.data)["queue"]["serial"]
        self.assertEqual(first["eligible_seeds_by_middle"],
                         dict(clear=[52701], busy=[52702], uncertain=[], unavailable=[]))
        self.assertEqual(uncertain["eligible_seeds_by_middle"],
                         dict(clear=[52709], busy=[], uncertain=[], unavailable=[]))
        for status in ("uncertain", "unavailable"):
            self.assertFalse(any(_eligible([1, 2], status, status).values()))

    def test_matching_endpoints_can_conceal_a_load_change(self):
        result = replay(self.data)
        self.assertEqual(result["same_endpoints_at_risk"], ["10-control"])
        risk, = [r for r in result["controls"]["serial"] if r["recorded"]]
        self.assertEqual((risk["recorded"], risk["minimum"], risk["maximum"]), (2, 0, 2))
        self.assertEqual(risk["eligible_seeds_by_middle"],
                         dict(clear=[52708, 52709], busy=[], uncertain=[], unavailable=[]))
        self.assertEqual(_eligible([1, 2], "busy", "busy"), dict(clear=[], busy=[1, 2], uncertain=[], unavailable=[]))

    def test_invalid_archive_fails_before_hypothetical_analysis(self):
        for key in ("quality", "directory", "batches"):
            data = deepcopy(self.data)
            if key == "quality":
                data["quality"] = {}
            elif key == "directory":
                data["records"][1]["directory"] = "history"
            else:
                data["records"][0]["execution"]["history"]["batches"] = 2
            with self.subTest(key=key), patch("benchmarks.replay_batch_boundaries._eligible",
                                               side_effect=AssertionError), self.assertRaises(ValueError):
                replay(data)

    def test_cli_emits_strict_json_and_rejects_malformed_input(self):
        with redirect_stdout(StringIO()) as out:
            main([])
        self.assertEqual(json.loads(out.getvalue())["combined"]["recorded"], 7)
        with TemporaryDirectory() as folder:
            source = Path(folder) / "input.json"
            for raw in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":1e999}'):
                source.write_text(raw, encoding="utf-8")
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                    main(["--input", str(source)])
                self.assertNotEqual(error.exception.code, 0)
