"""The text recipe binds the exact data and checks an independent full-batch loop."""
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

from benchmarks._test_support import setUpModule, torch


@unittest.skipIf(torch is None, "requires torch")
class TextRecipeTests(unittest.TestCase):
    def test_interleaved_utf8_and_line_endings(self):
        from examples.byte_lm import Lines
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "lines")
            path.write_bytes(b"ab\r\n \n\xe6\x9e\x97")
            rows = Lines(path)
            self.assertEqual(rows.lengths, (4, 5))
            self.assertEqual(rows[1]["input_ids"], [1, 233, 161, 154, 2])
            self.assertEqual(rows[0]["input_ids"], [1, 100, 101, 2])
            path.write_bytes(b"ac\r\n \n\xe6\x9e\x97")
            self.assertNotEqual(Lines(path).sha256, rows.sha256)
            with self.assertRaisesRegex(ValueError, "changed"):
                rows[0]
            for raw in (b"\n", b"\xff\n", b"x" * 255):
                path.write_bytes(raw)
                with self.subTest(data=raw[:3]), self.assertRaises(ValueError):
                    Lines(path)

    @unittest.skipUnless(find_spec("transformers"), "requires Transformers")
    def test_short_text_with_a_partial_batch(self):
        from examples.byte_lm import make_job, workload_revision, compare
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "lines")
            path.write_text("ab\n林\ncc\nd\n", encoding="utf-8")
            with patch.dict(os.environ, FOREST_P_TEXT_TRAIN=str(path), FOREST_P_TEXT_VALID=str(path)):
                job = make_job()
                first = workload_revision(job)
                result = job.run(device="cpu")
                self.assertEqual(result.report["valid_tokens"], 12)
                self.assertTrue(compare(result, job)["quality_ok"])
                path.write_text("ba\n林\ncc\nd\n", encoding="utf-8")
                self.assertNotEqual(workload_revision(make_job()), first)
