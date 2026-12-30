"""Check cyclic causal inputs, per-token weighting and an independent CPU replay."""
from dataclasses import replace
import pickle
import unittest
from unittest.mock import patch

from benchmarks._test_support import torch
from examples import variable_decoder as decoder


class TokenCountTests(unittest.TestCase):
    def test_counts_track_global_rows_even_after_a_cycle_wraps(self):
        counts = decoder.token_counts(steps=7, lengths=(8, 16, 12), batch_size=5)
        self.assertEqual(counts, [30, 65, 40, 22, 64, 46, 28])
        self.assertEqual(decoder.token_counts(steps=2, lengths=[2, 256], batch_size=1), [2, 255])

    def test_invalid_workload(self):
        for changes in (dict(lengths=[]), dict(lengths=[1]), dict(lengths=[257]),
                        dict(lengths=[8, 4.]), dict(steps=0), dict(batch_size=True)):
            args = dict(steps=3, lengths=(8,), batch_size=5) | changes
            for make in (decoder.make_job, decoder.token_counts):
                with self.subTest(changes=changes, function=make.__name__), self.assertRaises(ValueError):
                    make(**args)


@unittest.skipUnless(torch is not None, "requires PyTorch")
class VariableDecoderTests(unittest.TestCase):
    def test_pickled_job_replays_the_same_shifted_targets_in_uneven_shards(self):
        lengths = [2, 9, 256]
        job = decoder.make_job(steps=5, lengths=lengths, batch_size=5)
        counts = decoder.token_counts(steps=5, lengths=lengths, batch_size=5)
        lengths.clear()
        restored = pickle.loads(pickle.dumps(job))
        self.assertEqual(job.microbatch_size, 3)
        self.assertFalse(job.dynamic)
        self.assertIsNone(job.checkpoints)
        for step, width in enumerate((2, 9, 256, 2, 9)):
            inputs, targets, count = job.batch(step, 0, 5, "cpu")
            self.assertEqual(tuple(inputs.shape), (5, width))
            keep = targets.ne(-100)
            self.assertTrue(torch.equal(keep, inputs.ne(0)))
            self.assertTrue(torch.equal(inputs[:, 1:][keep[:, 1:]], targets[:, :-1][keep[:, 1:]]))
            self.assertEqual(int(keep.sum()), counts[step])
            self.assertEqual(count, counts[step])
            left = restored.batch(step, 0, 3, "cpu")
            right = restored.batch(step, 3, 5, "cpu")
            self.assertEqual(left[2] + right[2], count)
            for i, whole in enumerate((inputs, targets)):
                self.assertTrue(torch.equal(torch.cat((left[i], right[i])), whole))

    def test_future_tokens_cannot_change_prefix_logits(self):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.default_generator.manual_seed(498)
            model = decoder.build_model().eval()
            self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))
            self.assertEqual(len(model.blocks), 2)
            ids = torch.ones((2, 256), dtype=torch.long)
            ids[1, 12:] = 2
            logits = model(ids)
            torch.testing.assert_close(logits[0, :12], logits[1, :12])
            self.assertFalse(torch.equal(logits[0, 12:], logits[1, 12:]))

    @unittest.skipUnless(torch is not None and torch.distributed.is_available(), "requires FileStore")
    def test_inline_cpu_tail_and_momentum_match_independent_full_batches(self):
        options = dict(steps=4, lengths=(8, 16, 12), batch_size=5)
        job = replace(decoder.make_job(**options), seed=791)
        state = torch.get_rng_state()
        with patch("forest_p._cluster_membership.discover_local_devices", return_value=("cpu",)), \
                torch.inference_mode():
            result = job.local("decoder-test", device="cpu").run()
            checked = decoder.compare(result, job)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(checked["quality_ok"])
        self.assertEqual(checked["optimizer_steps"], job.steps)
        self.assertEqual(checked["normalization"], "tokens")
        self.assertEqual(result.report["devices"], ["cpu"])
        self.assertEqual(result.optimizer.param_groups[0]["momentum"], .9)
        counts = decoder.token_counts(**options)
        self.assertEqual([r["valid_tokens"] for r in result.report["history"]], counts)
        self.assertEqual(result.report["valid_tokens"], sum(counts))
        # A matching grand total cannot hide wrongly reported per-step denominators.
        result.report["history"][0]["valid_tokens"] += 1
        result.report["history"][1]["valid_tokens"] -= 1
        with self.assertRaisesRegex(ValueError, "valid_tokens"):
            decoder.compare(result, job)
