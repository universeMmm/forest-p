"""Checks for text-derived variable-length training and complete held-out batches."""

from dataclasses import replace
import unittest

from benchmarks._test_support import setUpModule, torch

if torch is not None:
    from benchmarks._variable_corpus import VariableCorpus, _speech_spans
    from benchmarks.tiny_decoder import Corpus, TINY


class VariableCorpusTests(unittest.TestCase):
    @staticmethod
    def text():
        return "\n\n".join(f"Speaker {index}:\n" + chr(65 + index % 26) * (1 + index % 39)
                           for index in range(191))

    def test_spans_do_not_cross_speech_or_split_and_chunk_tails_overlap_one_character(self):
        text = "ABCDEF\n\nCROSSING\n\nHIJKL"
        cut = text.index("SS")
        self.assertEqual(list(_speech_spans(text, 3, 0, cut)), [(0, 3), (3, 2)])
        start = text.index("HIJKL") - cut
        self.assertEqual(list(_speech_spans(text, 3, cut, len(text))), [(start, 3), (start + 3, 1)])

    def test_pairs_reproduce_the_consumed_tensors_and_only_score_unpadded_characters(self):
        config = replace(TINY, batch=4, length=32)
        make = lambda seed: VariableCorpus(self.text(), steps=27, seed=seed, config=config)
        a, b = make(114), make(114)
        self.assertEqual(a.manifest, b.manifest)
        self.assertNotEqual(a.manifest["batches_sha256"], make(115).manifest["batches_sha256"])
        generator = torch.Generator()
        count = 0
        for row in a.manifest["steps"]:
            x, y = a.batch(generator, "cpu")
            bx, by = b.batch(generator, "cpu")
            self.assertTrue(torch.equal(x, bx) and torch.equal(y, by))
            self.assertEqual(x.shape, (config.batch, row["sequence_length"]))
            for j, n in enumerate(row["lengths"]):
                self.assertTrue(torch.equal(x[j, 1:n], y[j, :n - 1]))
                self.assertTrue((y[j, n:] == -100).all())
                self.assertTrue((x[j, n:] == 0).all())
            self.assertEqual(row["valid_tokens"], int((y != -100).sum()))
            count += row["valid_tokens"]
        self.assertEqual(count, a.manifest["valid_tokens"])
        self.assertGreater(a.manifest["padding_tokens"], 0)
        self.assertEqual(a.audit_consumed(), b.audit_consumed())
        with self.assertRaisesRegex(RuntimeError, "exhausted"):
            a.batch(generator, "cpu")
        by[0, 0] = -100
        with self.assertRaisesRegex(RuntimeError, "differs"):
            b.audit_consumed()

    def test_validation_covers_each_within_speech_target_and_keeps_final_short_batches(self):
        text = self.text()
        config = replace(TINY, batch=8, length=32)
        c = VariableCorpus(text, steps=3, seed=42, config=config)
        base = Corpus(text, config)
        self.assertTrue(torch.equal(c.valid, base.valid))
        self.assertEqual(c.alphabet, base.alphabet)
        ids = {ch: i for i, ch in enumerate(c.alphabet)}
        expected = []
        offset = 0
        for speech in text.split("\n\n"):
            if offset >= len(c.train):
                expected.extend((ids[x], ids[y]) for x, y in zip(speech, speech[1:]))
            offset += len(speech) + 2
        actual = []
        sizes = []
        for x, y in c.validation_batches("cpu"):
            sizes.append(x.shape[0])
            mask = y != -100
            actual.extend(zip(x[mask].tolist(), y[mask].tolist()))
        self.assertCountEqual(actual, expected)
        self.assertEqual(c.validation_valid_tokens, len(expected))
        self.assertTrue(any(n < config.batch for n in sizes))
        with self.assertRaisesRegex(RuntimeError, "did not consume"):
            c.audit_consumed()
