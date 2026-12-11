import unittest
from unittest.mock import patch

import forest_p
from benchmarks._test_support import setUpModule, torch

if torch is not None:
    from torch.nn import functional as F


def reference(x, w, eps=1e-5):
    return F.rms_norm(x, (x.shape[-1],), w, eps)


class PlainRmsNormTests(unittest.TestCase):
    def test_fullgraph_defers_only_the_intermediate_alignment_check(self):
        from torch._subclasses.fake_tensor import FakeTensorMode
        from forest_p import _mps_plain_norm as impl

        def classify(x, w):
            intermediate = x.sin()[1:].view(16, 16, 256)
            return intermediate.unsqueeze(0) if impl.supports(intermediate, w, 1e-5) else intermediate

        with FakeTensorMode(), patch.object(impl, "_available", lambda: True):
            x = torch.empty(16 * 16 * 256 + 1, device="mps")
            w = torch.empty(257, device="mps")[1:]
            self.assertEqual(classify(x, w).ndim, 3)
            compiled = torch.compile(classify, backend="eager", fullgraph=True)
            self.assertEqual(compiled(x, w).ndim, 4)
            self.assertEqual(compiled(x, w[:128]).ndim, 3)

    def test_unaligned_runtime_forward_uses_native_and_saves_row_statistics(self):
        from forest_p import _mps_plain_norm as impl

        for x_offset, w_offset in ((1, 0), (0, 1), (3, 2)):
            x = torch.randn(16 * 16 * 256 + x_offset)[x_offset:].view(16, 16, 256)
            w = torch.randn(256 + w_offset)[w_offset:]
            with patch.object(impl, "supports", return_value=True), \
                 patch.object(impl, "_kernel", side_effect=AssertionError("unaligned Metal load")):
                y, inv = impl._forward(x, w, 1e-5)
            torch.testing.assert_close(y, reference(x, w))
            torch.testing.assert_close(inv, torch.rsqrt(x.square().mean(-1) + 1e-5).flatten())

    def test_native_dtype_shape_and_gradients(self):
        x = torch.randn(2, 3, 11, dtype=torch.float64, requires_grad=True)
        w = torch.randn(11, dtype=torch.float64, requires_grad=True)
        g = torch.randn_like(x)
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                out = forest_p.rms_norm(x, w, enabled=enabled)
                native = reference(x, w)
                torch.testing.assert_close(out, native)
                actual = torch.autograd.grad(out, (x, w), g)
                expected = torch.autograd.grad(native, (x, w), g)
                torch.testing.assert_close(actual, expected)
        with self.assertRaises(RuntimeError):
            forest_p.rms_norm(x, w[:-1])


@unittest.skipUnless(torch is not None and torch.backends.mps.is_available(), "requires Apple GPU")
class PlainMpsTests(unittest.TestCase):
    def setUp(self):
        from forest_p import _mps_plain_norm
        if not _mps_plain_norm._available():
            self.skipTest("requires M5 RMSNorm")
        self.impl = _mps_plain_norm

    def test_compiled_forward_backward_and_alignment(self):
        from forest_p import _torch_ops

        rng = torch.Generator().manual_seed(1718)
        f = torch.compile(forest_p.rms_norm, fullgraph=True)
        for offset in (0, 1, 4):
            xhost = torch.randn(16 * 32 * 256 + offset, generator=rng)
            whost = torch.randn(256 + offset, generator=rng)
            x = xhost.to("mps")[offset:].reshape(16, 32, 256).requires_grad_()
            w = whost.to("mps")[offset:].requires_grad_()
            dy = torch.randn(16, 256, 32, generator=rng).transpose(1, 2)
            self.assertEqual(self.impl.supports(x, w, 1e-5), offset % 4 == 0)
            with patch.object(_torch_ops, "_route", wraps=_torch_ops._route) as route:
                forest_p.rms_norm(x, w)
                self.assertEqual(route.called, offset % 4 == 0)
            host = tuple(a.detach().cpu().double().requires_grad_() for a in (x, w))
            expected = reference(*host)
            actual = f(x, w)
            torch.testing.assert_close(actual.cpu(), expected.float(), rtol=1e-5, atol=2e-6)
            for a, b in zip(torch.autograd.grad(actual, (x, w), dy.to("mps")),
                            torch.autograd.grad(expected, host, dy.double())):
                torch.testing.assert_close(a.cpu(), b.float(), rtol=6e-5, atol=3e-5)

    def test_fullgraph_model_activation_and_sliced_parameter(self):
        def model(x, w):
            return forest_p.rms_norm(x.sin(), w)

        compiled = torch.compile(model, fullgraph=True)
        x = torch.randn(16, 16, 256, device="mps", requires_grad=True)
        for offset in (0, 1):
            w = torch.randn(256 + offset, device="mps")[offset:].requires_grad_()
            expected = reference(x.sin(), w)
            actual = compiled(x, w)
            dy = torch.randn_like(actual)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
            for a, b in zip(torch.autograd.grad(actual, (x, w), dy), torch.autograd.grad(expected, (x, w), dy)):
                torch.testing.assert_close(a, b, rtol=6e-5, atol=3e-5)

    def test_native_paths_and_unavailable_shader(self):
        from forest_p import _torch_ops

        x = torch.randn(16, 16, 256, device="mps", requires_grad=True)
        w = torch.randn(256, device="mps", requires_grad=True)
        with patch.object(_torch_ops, "_route", side_effect=AssertionError("unexpected eligible route")):
            for a, b, enabled in ((x, w, False), (x.detach(), w, True), (x, w.detach(), True),
                                  (x[:, :2], w, True), (x[..., :128], w[:128], True),
                                  (x, F.pad(w.detach(), (1, 0))[1:].requires_grad_(), True)):
                torch.testing.assert_close(forest_p.rms_norm(a, b, enabled=enabled), reference(a, b))
            for eps in (0., 1e-43):
                torch.testing.assert_close(forest_p.rms_norm(x, w, eps), reference(x, w, eps))
            with torch.no_grad():
                torch.testing.assert_close(forest_p.rms_norm(x, w), reference(x, w))
            with torch.autocast("mps", dtype=torch.bfloat16):
                torch.testing.assert_close(forest_p.rms_norm(x, w), reference(x, w))
            with patch.object(self.impl, "_kernel", return_value=None):
                torch.testing.assert_close(forest_p.rms_norm(x, w), reference(x, w))

    def test_negative_views_and_second_derivatives(self):
        g = torch.Generator().manual_seed(279)
        x, w = torch.randn(16, 16, 256, generator=g), torch.randn(256, generator=g)
        dy = torch.randn(x.shape, generator=g)
        vx, vw = torch.randn(x.shape, generator=g), torch.randn(w.shape, generator=g)
        def derivatives(leaves, wanted, directions, fn, negative):
            a, b = (v.requires_grad_() for v in leaves)
            if negative:
                a, b = torch._neg_view(a), torch._neg_view(b)
            y = fn(a, b)
            d1 = torch.autograd.grad(y, (a, b), torch._neg_view(wanted), create_graph=True)
            d2 = torch.autograd.grad(d1, (a, b), directions)
            return y, *d1, *d2
        for offset in (0, 1):
            # Exercise the dispatcher's fallback directly, as in a compiled graph.
            leaves = [F.pad(v.to("mps").flatten(), (offset, 0))[offset:].view(v.shape) for v in (x, w)]
            fn = forest_p.rms_norm if not offset else lambda a, b: torch.ops.forest_p.mps_rms_norm(a, b, 1e-5)[0]
            dev = derivatives(leaves, dy.to("mps"), (vx.to("mps"), vw.to("mps")), fn, not offset)
            host = derivatives((x.double(), w.double()), dy.double(), (vx.double(), vw.double()), reference, not offset)
            for actual, expected in zip(dev, host):
                torch.testing.assert_close(actual.detach().cpu(), expected.detach().float(), rtol=6e-5, atol=4e-5)

    def test_saved_tensor_hooks_restore_equivalent_views(self):
        x = torch.randn(16, 16, 256, device="mps", requires_grad=True)
        w = torch.randn(256, device="mps", requires_grad=True)
        dy = torch.randn_like(x)
        expected = torch.autograd.grad(reference(x, w), (x, w), dy)

        def pack_strided(tensor):
            return torch.stack((tensor.detach(), torch.zeros_like(tensor)), dim=-1)

        def pack_shifted(tensor):
            return F.pad(tensor.detach().flatten(), (1, 0)), tensor.shape

        cases = (("stride", pack_strided, lambda packed: packed[..., 0]),
                 ("offset", pack_shifted, lambda packed: packed[0][1:].view(packed[1])),
                 ("negative", lambda tensor: -tensor.detach(), torch._neg_view))
        with patch("forest_p._torch_ops._route", return_value=True):
            for layout, pack, unpack in cases:
                with self.subTest(layout=layout):
                    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
                        result = forest_p.rms_norm(x, w)
                    self.assertIn("mps_rms_norm", type(result.grad_fn).__name__)
                    actual = torch.autograd.grad(result, (x, w), dy)
                    torch.testing.assert_close(actual, expected, rtol=6e-5, atol=3e-5)

    def test_zero_and_nonfinite_rows_match_native(self):
        x = torch.randn(16, 16, 256, device="mps")
        x[0, 0] = 0
        x[0, 1, 0] = float("inf")
        x[0, 2, 1] = float("nan")
        x[0, 3] = 1e-30
        x.requires_grad_()
        w = torch.ones(256, device="mps", requires_grad=True)
        dy = torch.ones_like(x)
        for eps in (0., 1e-5):
            target = reference(x, w, eps)
            got = forest_p.rms_norm(x, w, eps)
            torch.testing.assert_close(got, target, equal_nan=True)
            target_grad = torch.autograd.grad(target, (x, w), dy)
            actual_grad = torch.autograd.grad(got, (x, w), dy)
            for a, b in zip(actual_grad, target_grad):
                torch.testing.assert_close(a, b, rtol=5e-5, atol=3e-5, equal_nan=True)
