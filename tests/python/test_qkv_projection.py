"""Native fallbacks and the eligible M5 QKV projection."""

import unittest
from unittest.mock import patch

import forest_p
from benchmarks._test_support import setUpModule, torch

if torch is not None:
    from torch.nn import functional as F


class ProjectionTests(unittest.TestCase):
    def test_native_passthrough_transforms_and_module_hooks(self):
        from benchmarks.tiny_decoder import DecoderBlock

        block = DecoderBlock(True)
        lookup = dict(block.named_parameters())
        self.assertIn("qkv.weight", lookup)
        self.assertIsInstance(block.qkv, torch.nn.Linear)
        seen = []
        x = torch.randn(2, 3, 256, requires_grad=True)
        w = block.qkv.weight
        handle = block.qkv.register_forward_hook(lambda _module, args, out: seen.append((args[0], out)))
        y = block.qkv(x)
        handle.remove()
        self.assertEqual(len(seen), 1)
        self.assertIs(seen[0][0], x)
        self.assertIs(seen[0][1], y)
        self.assertTrue(torch.equal(y, F.linear(x, w)))
        self.assertTrue(torch.equal(torch.func.vmap(forest_p.qkv_projection, in_dims=(0, None))(x, w),
                                    torch.func.vmap(F.linear, in_dims=(0, None))(x, w)))
        self.assertTrue(torch.equal(forest_p.qkv_projection(x, w, enabled=False), y))
        for a, b in zip(torch.autograd.grad(forest_p.qkv_projection(x, w).sum(), (x, w)),
                        torch.autograd.grad(y.sum(), (x, w)), strict=True):
            self.assertTrue(torch.equal(a, b))

    @unittest.skipUnless(torch is not None and torch.backends.mps.is_available(), "requires MPS")
    def test_missing_device_name_preserves_native_output_and_gradients(self):
        from forest_p import _mps_qkv

        x = torch.randn(16, 128, 256, device="mps", requires_grad=True)
        w = torch.randn(768, 256, device="mps", requires_grad=True)
        expected = F.linear(x, w)
        _mps_qkv._kernel.cache_clear()
        try:
            with patch.object(torch.backends.mps, "get_name", create=True, side_effect=AttributeError):
                self.assertIsNone(_mps_qkv._kernel())
                actual = forest_p.qkv_projection(x, w)
        finally:
            _mps_qkv._kernel.cache_clear()
        self.assertIs(type(actual.grad_fn), type(expected.grad_fn))
        self.assertTrue(torch.equal(actual, expected))
        dy = torch.randn_like(actual)
        torch.testing.assert_close(torch.autograd.grad(actual, (x, w), dy),
                                   torch.autograd.grad(expected, (x, w), dy))

    @unittest.skipUnless(torch is not None and torch.backends.mps.is_available(), "requires MPS")
    def test_eligible_forward_and_unsupported_mps_runtime_contexts(self):
        from forest_p import _mps_qkv

        if not hasattr(torch.backends.mps, "get_name") or not hasattr(torch.mps, "compile_shader"):
            self.skipTest("requires torch MPS device naming and shader compilation")
        if torch.backends.mps.get_name() != "Apple M5":
            self.skipTest("requires Apple M5")
        x = torch.randn(16, 128, 256, device="mps", requires_grad=True)
        w = torch.randn(768, 256, device="mps", requires_grad=True)
        project = forest_p.qkv_projection
        expected = F.linear(x, w)
        with patch.object(_mps_qkv, "_kernel", return_value=None) as missing:
            y = project(x, w)
            missing.assert_called_once()
            self.assertIs(type(y.grad_fn), type(expected.grad_fn))
            self.assertTrue(torch.equal(y, expected))
        with patch.object(torch.mps, "compile_shader", side_effect=RuntimeError("symbol unavailable")) as compile:
            _mps_qkv._kernel.cache_clear()
            try:
                self.assertTrue(torch.equal(project(x, w), expected))
                self.assertTrue(torch.equal(project(x, w), expected))
                compile.assert_called_once()
            finally:
                _mps_qkv._kernel.cache_clear()
        with patch.object(_mps_qkv, "_kernel", side_effect=AssertionError("native path expected")):
            self.assertTrue(torch.equal(project(x[:, :112], w), F.linear(x[:, :112], w)))
            self.assertTrue(torch.equal(project(x, w.detach()), expected))
            self.assertTrue(torch.equal(project(x, w, enabled=False), expected))
            with torch.no_grad():
                self.assertTrue(torch.equal(project(x, w), expected))
            with torch.autocast("mps", torch.float16):
                actual = project(x, w)
                self.assertTrue(torch.equal(actual, F.linear(x, w)))
                self.assertEqual(actual.dtype, torch.float16)
            compiled = torch.compile(project, backend="eager", fullgraph=True)
            self.assertTrue(torch.equal(compiled(x, w), expected))
            with torch.autograd.forward_ad.dual_level():
                dual = torch.autograd.forward_ad.make_dual(x, torch.ones_like(x))
                try:
                    b = torch.autograd.forward_ad.unpack_dual(F.linear(dual, w))
                except NotImplementedError as native_error:
                    with self.assertRaises(NotImplementedError) as candidate_error:
                        project(dual, w)
                    self.assertEqual(str(candidate_error.exception), str(native_error))
                else:
                    a = torch.autograd.forward_ad.unpack_dual(project(dual, w))
                    self.assertTrue(torch.equal(a.primal, b.primal) and torch.equal(a.tangent, b.tangent))
            self.assertTrue(torch.equal(torch.func.grad(lambda z: project(z, w).sum())(x),
                                        torch.func.grad(lambda z: F.linear(z, w).sum())(x)))

        y = project(x, w)
        self.assertTrue(torch.equal(y, expected))
        self.assertIn("_ProjectionBackward", type(y.grad_fn).__name__)
        dy = torch.randn_like(y)
        torch.testing.assert_close(torch.autograd.grad(y, (x, w), dy, retain_graph=True),
                                   torch.autograd.grad(expected, (x, w), dy, retain_graph=True),
                                   rtol=1e-3, atol=.001)
        d_grad = torch.randn(16, 768, 128, device="mps").transpose(1, 2)
        a = torch.autograd.grad(y, (x, w), d_grad, create_graph=True)
        b = torch.autograd.grad(expected, (x, w), d_grad, create_graph=True)
        torch.testing.assert_close(a, b, rtol=1e-3, atol=.001)
        torch.testing.assert_close(torch.autograd.grad(a[0].sum(), w),
                                   torch.autograd.grad(b[0].sum(), w), rtol=1e-3, atol=.001)

    @unittest.skipUnless(torch is not None and torch.backends.mps.is_available(), "requires MPS")
    def test_eligible_projection_supports_batched_reverse_mode(self):
        from forest_p import _mps_qkv

        if _mps_qkv._kernel() is None:
            self.skipTest("requires Apple M5 QKV projection kernel")
        x = torch.randn(16, 128, 256, device="mps", requires_grad=True)
        w = torch.randn(768, 256, device="mps", requires_grad=True)
        out = forest_p.qkv_projection(x, w)
        self.assertIn("_ProjectionBackward", type(out.grad_fn).__name__)
        cotangents = torch.randn(2, *out.shape, device="mps")

        actual = torch.autograd.grad(out, (x, w), cotangents, is_grads_batched=True)
        expected = torch.autograd.grad(F.linear(x, w), (x, w), cotangents, is_grads_batched=True)
        torch.testing.assert_close(actual, expected)

    @unittest.skipUnless(torch is not None and torch.backends.mps.is_available(), "requires MPS")
    def test_eligible_projection_handles_repacked_saved_tensors(self):
        from forest_p import _mps_qkv

        if _mps_qkv._kernel() is None:
            self.skipTest("requires Apple M5 QKV projection kernel")
        x = torch.randn(16, 128, 256, device="mps", requires_grad=True)
        w = torch.randn(768, 256, device="mps", requires_grad=True)
        native = F.linear(x, w)
        upstream = torch.randn_like(native)
        expected = torch.autograd.grad(native, (x, w), upstream)

        def pack_strided(tensor):
            return tensor.detach().transpose(-1, -2).contiguous()

        def pack_shifted(tensor):
            return F.pad(tensor.detach().flatten(), (1, 0)), tensor.shape

        cases = (("stride", pack_strided, lambda packed: packed.transpose(-1, -2)),
                 ("offset", pack_shifted, lambda packed: packed[0][1:].view(packed[1])))
        for layout, pack, unpack in cases:
            with self.subTest(layout=layout):
                with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
                    output = forest_p.qkv_projection(x, w)
                self.assertIn("_ProjectionBackward", type(output.grad_fn).__name__)
                actual = torch.autograd.grad(output, (x, w), upstream)
                torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
