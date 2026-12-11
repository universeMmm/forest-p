"""Check the residual carried between decoder blocks and the final normalization."""

import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch


@unittest.skipUnless(torch is not None and torch.backends.mps.is_available(), "requires MPS")
class DecoderNormLayoutTests(unittest.TestCase):
    def test_weight_compatibility_outputs_and_all_gradients(self):
        from benchmarks import tiny_decoder

        torch.manual_seed(547)
        tokens = torch.randint(0, 65, (16, 16), device="mps")
        reference = tiny_decoder.TinyDecoder(65, enabled=False).to("mps")
        target = reference(tokens)
        dy = torch.randn_like(target)
        target.backward(dy)
        for layout in ("standalone", "chain", "combined"):
            with self.subTest(layout=layout):
                model = tiny_decoder.TinyDecoder(65, enabled=True, norm_layout=layout).to("mps")
                model.load_state_dict(reference.state_dict(), strict=True)
                with patch.object(tiny_decoder, "residual_rms_norm", wraps=tiny_decoder.residual_rms_norm) as residual:
                    result = model(tokens)
                layers = len(model.blocks)
                self.assertEqual(residual.call_count, layers if layout == "standalone" else 2 * layers)
                torch.testing.assert_close(result, target, atol=2e-5, rtol=4e-5)
                result.backward(dy)
                for (name, p), (expected_name, q) in zip(model.named_parameters(), reference.named_parameters()):
                    self.assertEqual(name, expected_name)
                    self.assertIsNotNone(p.grad, name)
                    torch.testing.assert_close(p.grad, q.grad, atol=1e-4, rtol=3e-4, msg=name)
                for block in model.blocks:
                    block.enabled = False
                with torch.no_grad():
                    torch.testing.assert_close(model(tokens), reference(tokens), atol=0, rtol=0)
