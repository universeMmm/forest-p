"""Run both integration checks using offline CPU inputs."""
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
import math
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch


class ComparisonExampleTests(unittest.TestCase):
    def run_example(self, kind):
        from examples import compare_training as example

        output = StringIO()
        with patch.object(example, "check_training", wraps=example.check_training) as check, redirect_stdout(output):
            example.main(["--model", kind])
        check.assert_called_once()
        actual, = check.call_args.args
        expected = check.call_args.kwargs
        self.assertIsNot(expected["reference_model"], actual.model)
        self.assertIsNot(expected["reference_optimizer"], actual.optimizer)
        self.assertIsInstance(actual.optimizer, torch.optim.SGD)
        self.assertGreater(actual.optimizer.param_groups[0]["momentum"], 0)
        self.assertTrue(actual.optimizer.state)
        self.assertEqual(len(expected["losses"]), 2)
        self.assertEqual(actual.report["devices"], ["cpu"])

        row = json.loads(output.getvalue())
        self.assertEqual(row["model"], kind)
        self.assertTrue(row["quality_ok"])
        self.assertEqual((row["steps"], row["optimizer_steps"], row["microbatch_size"]), (2, 2, 2))
        for field in ("max_loss_difference", "validation_difference", "max_state_difference",
                      "max_optimizer_difference"):
            self.assertTrue(math.isfinite(row[field]), field)
        return row, expected

    def test_transformer_uses_sample_means_without_hf_weights(self):
        row, expected = self.run_example("transformer")
        self.assertEqual((row["batch_size"], row["normalization"]), (7, "samples"))
        self.assertNotIn("valid_tokens", expected)
        self.assertNotIn("valid_targets_by_step", row)

    @unittest.skipUnless(find_spec("transformers"), "requires forest-p[hf]")
    def test_bert_computes_ignored_label_counts_from_full_batches(self):
        from examples import compare_training as example

        with patch.object(example, "classification_loss", wraps=example.classification_loss) as loss:
            row, expected = self.run_example("bert")
        self.assertEqual((row["batch_size"], row["normalization"]), (5, "tokens"))
        self.assertEqual(expected["valid_tokens"], [5, 4])
        self.assertEqual(row["valid_targets_by_step"], [5, 4])
        # Only the split job calls the adapter. The full-batch reference
        # obtains its loss directly from the Hugging Face model.
        self.assertEqual([len(c.args[1]["labels"]) for c in loss.call_args_list], [2, 2, 1] * 2)
