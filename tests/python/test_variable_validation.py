from contextlib import nullcontext
from math import log1p, exp
from types import SimpleNamespace
import unittest

from benchmarks._test_support import setUpModule, torch


class VariableValidationTests(unittest.TestCase):
    def test_weights_each_real_target_once_across_unequal_batches(self):
        from benchmarks._variable_validation import heldout_speech_loss

        # The model predicts class 0 with probability sigmoid(2) at every position.
        def forward(inputs):
            logits = torch.zeros((*inputs.shape, 2))
            logits[..., 0] = 2
            return logits

        session = SimpleNamespace(model=torch.nn.Identity(), forward=forward,
                                  device=torch.device("cpu"), autocast=nullcontext)
        targets = [torch.tensor([[0, 0, 0]]), torch.tensor([[1, -100]])]
        corpus = SimpleNamespace(validation_valid_tokens=4, validation_batches=lambda device: (
            (torch.zeros_like(y), y) for y in targets))
        self.assertAlmostEqual(heldout_speech_loss(session, corpus),
                               log1p(exp(-2)) + 2 / 4, places=6)
