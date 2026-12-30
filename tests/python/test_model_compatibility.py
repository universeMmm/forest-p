"""Static model diagnostics and the raw HybridTrainer payload convention."""

import json
import unittest

from benchmarks._test_support import setUpModule, torch
from forest_p.diagnostics import model_compatibility


class ModelCompatibilityTests(unittest.TestCase):
    def test_inventory_does_not_execute_or_count_same_module_twice(self):
        from forest_p.nn import GELUMLP, ResidualRMSNorm, TokenEmbedding

        class Model(torch.nn.Module):
            def forward(self, x):
                raise AssertionError("diagnostics must never execute the model")

        model = Model()
        model.norm = ResidualRMSNorm(3, enabled=False)
        model.tokens = TokenEmbedding(5, 3)
        model.alias = model.tokens
        model.ffn = GELUMLP.from_layers(torch.nn.Linear(3, 12), torch.nn.GELU(), torch.nn.Linear(12, 3))
        model.norm.eval()
        hooks = []
        model.register_forward_pre_hook(lambda *_: hooks.append("forward"))
        report = model_compatibility(model)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual(report["scope"], "static")
        self.assertIn("Functional calls", report["execution"])
        modules = report["modules"]
        self.assertEqual(modules["forest_p"], {"ResidualRMSNorm": 1, "TokenEmbedding": 1, "GELUMLP": 1})
        self.assertEqual(modules["pytorch"], {"Linear": 2, "GELU": 1})
        self.assertEqual(sum(modules["custom"].values()), 1)
        self.assertIn("disabled", modules["limitations"]["norm"])
        self.assertIn("MPS", modules["limitations"]["tokens"])
        self.assertEqual(hooks, [])
        self.assertFalse(model.norm.training)
        self.assertTrue(model.tokens.training)

    def test_tied_frozen_and_mixed_dtype_payloads_include_nonpersistent_buffers(self):
        model = torch.nn.Module()
        model.tokens = torch.nn.Embedding(5, 3, dtype=torch.float16)
        model.output = torch.nn.Linear(3, 5, bias=False)
        model.output.weight = model.tokens.weight
        model.base = torch.nn.Parameter(torch.ones(4, 3), requires_grad=False)
        model.register_buffer("offset", torch.ones(2, dtype=torch.int64), persistent=False)
        report = model_compatibility(model)
        self.assertEqual(report["parameters"], dict(
            total=27, trainable=15, frozen=12, by_dtype={"torch.float16": 15, "torch.float32": 12},
            shared=[["tokens.weight", "output.weight"]]))
        hybrid = report["hybrid"]
        self.assertEqual(hybrid["errors"], [])
        self.assertEqual(hybrid["gradient_upload_bytes"], 4 * 15)
        self.assertEqual(hybrid["state_download_bytes"], 2 * 15 + 4 * 12 + 8 * 2)
        self.assertIn("Frozen", " ".join(hybrid["warnings"]))

    def test_hybrid_constraints_and_conditional_warnings(self):
        model = torch.nn.Sequential(torch.nn.Embedding(5, 2, sparse=True), torch.nn.BatchNorm1d(2))
        model.register_buffer("sparse_state", torch.ones(2).to_sparse())
        model.complex_weight = torch.nn.Parameter(torch.ones(1, dtype=torch.complex64))
        hybrid = model_compatibility(model)["hybrid"]
        self.assertIn("sparse_state", " ".join(hybrid["errors"]))
        self.assertIn("complex_weight", " ".join(hybrid["errors"]))
        self.assertIn("sparse gradients", " ".join(hybrid["warnings"]))
        self.assertIn("BatchNorm", " ".join(hybrid["warnings"]))
        self.assertIsNone(hybrid["state_download_bytes"])
        model = torch.nn.Linear(1, 3, device="meta").requires_grad_(False)
        errors = " ".join(model_compatibility(model)["hybrid"]["errors"])
        self.assertIn("trainable", errors)
        self.assertIn("device", errors)

    def test_lazy_model_keeps_unknown_sizes_and_remains_uninitialized(self):
        model = torch.nn.LazyLinear(3)
        report = model_compatibility(model)
        self.assertIsNone(report["parameters"]["total"])
        self.assertIsNone(report["hybrid"]["gradient_upload_bytes"])
        self.assertIn("lazy", " ".join(report["hybrid"]["errors"]))
        self.assertTrue(model.has_uninitialized_params())
        with self.assertRaises(TypeError):
            model_compatibility(None)
