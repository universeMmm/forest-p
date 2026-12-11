import unittest

import forest_p
from benchmarks._test_support import setUpModule, torch

if torch is not None:
    from torch.nn import functional as F


def reference(x):
    q, k, v = x.permute(2, 0, 3, 1, 4).unbind(0)
    length, dim = q.size(-2), q.size(-1)
    mask = torch.ones(length, length, device=x.device, dtype=torch.bool).tril()
    p = ((q @ k.transpose(-1, -2)) * (dim ** -0.5)).masked_fill(~mask, -float("inf")).softmax(-1)
    return (p @ v).transpose(1, 2)


class PackedAttentionTests(unittest.TestCase):
    def test_cpu_fallback_and_shape(self):
        torch.manual_seed(18)
        x = torch.randn(2, 13, 3, 2, 8, dtype=torch.float64, requires_grad=True)
        dy = torch.randn(2, 13, 2, 8, dtype=x.dtype)
        expected = reference(x)
        expected_grad, = torch.autograd.grad(expected, x, dy)
        for enabled in (True, False):
            out = forest_p.packed_causal_attention(x, enabled=enabled)
            torch.testing.assert_close(out, expected)
            torch.testing.assert_close(torch.autograd.grad(out, x, dy)[0], expected_grad)
        with self.assertRaises(ValueError):
            forest_p.packed_causal_attention(x[:, :, :2])


@unittest.skipUnless(torch is not None and torch.backends.mps.is_available(), "requires MPS")
class MpsPackedAttentionTests(unittest.TestCase):
    def test_saved_tensor_hooks_restore_strided_attention_operands(self):
        from unittest.mock import patch

        from forest_p import _mps_attention, _mps_attention_d16

        def pack(tensor):
            return torch.stack((tensor.detach(), torch.zeros_like(tensor)), dim=-1)

        def unpack(tensor):
            restored = tensor[..., 0]
            self.assertFalse(restored.is_contiguous())
            return restored

        for shape, implementation, suffix in (
            ((16, 16, 3, 4, 64), _mps_attention, ""),
            ((4, 512, 3, 8, 64), _mps_attention, "_s512"),
            ((1, 32, 3, 4, 16), _mps_attention_d16, "_d16"),
        ):
            with self.subTest(shape=shape):
                packed = torch.randn(shape, device="mps", requires_grad=True)
                if not implementation.supports(packed) or (
                    suffix == "_s512" and not _mps_attention.s512_training(packed)
                ):
                    self.skipTest(f"requires M5 packed attention{suffix}")
                dout = torch.randn_like(packed[:, :, 0])
                with patch("forest_p._torch_ops._route", return_value=True):
                    expected = forest_p.packed_causal_attention(packed)
                    expected_grad, = torch.autograd.grad(expected, packed, dout)
                    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
                        actual = forest_p.packed_causal_attention(packed)
                        self.assertIn(f"mps_packed_causal_attention{suffix}_default", type(actual.grad_fn).__name__)
                        actual_grad, = torch.autograd.grad(actual, packed, dout)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)

    def test_jvp_respects_native_attention_admission(self):
        from forest_p import _mps_attention, _mps_attention_d16

        for shape, implementation in (((1, 32, 3, 4, 16), _mps_attention_d16),
                                      ((16, 16, 3, 4, 64), _mps_attention)):
            with self.subTest(shape=shape):
                inputs = torch.randn(shape, device="mps")
                tangent = torch.randn_like(inputs)
                if not implementation.supports(inputs):
                    self.skipTest("requires Apple M5 packed attention")

                def differentiate(enabled):
                    return torch.func.jvp(lambda x: forest_p.packed_causal_attention(x, enabled=enabled),
                                          (inputs,), (tangent,))

                try:
                    want = differentiate(False)
                except NotImplementedError as native_error:
                    with self.assertRaises(NotImplementedError) as error:
                        differentiate(True)
                    self.assertEqual(str(error.exception), str(native_error))
                else:
                    self.assertGreater(want[1].abs().sum().item(), 0.)
                    torch.testing.assert_close(differentiate(True), want)

    def test_d16_public_forward_backward_and_compile(self):
        from forest_p import _mps_attention_d16

        torch.manual_seed(318)
        torch.compiler.reset()
        self.addCleanup(torch.compiler.reset)
        compiled = torch.compile(forest_p.packed_causal_attention, fullgraph=True)
        for sequence in (32, 48, 64):
            with self.subTest(sequence=sequence):
                if not _mps_attention_d16._available(sequence):
                    self.skipTest(f"requires M5 FP32 D16 attention kernels for sequence {sequence}")
                for batch in (1, 7, 16, 17, 32):
                    with self.subTest(batch=batch):
                        self._check_d16_attention(batch, sequence, compiled if batch in (7, 32) else None)

    def _check_d16_attention(self, batch, sequence, compiled):
        cpu_input = torch.randn(batch, sequence, 3, 4, 16, dtype=torch.float32)
        packed = F.pad(cpu_input.flatten(), (1, 0)).to("mps")[1:].view(cpu_input.shape).requires_grad_()
        cpu_grad = torch.randn(batch, 4, sequence, 16).transpose(1, 2)
        dout = cpu_grad.to("mps")
        double = cpu_input.double().requires_grad_()
        expected = reference(double)
        dx, = torch.autograd.grad(expected, double, cpu_grad.double())
        out = forest_p.packed_causal_attention(packed)
        self.assertIn("mps_packed_causal_attention_d16", type(out.grad_fn).__name__)
        self.assertTrue(out.is_contiguous())
        torch.testing.assert_close(out.cpu(), expected.float(), atol=3e-5, rtol=5e-5)
        got_dx, = torch.autograd.grad(out, packed, dout)
        torch.testing.assert_close(got_dx.cpu(), dx.float(), atol=3e-5, rtol=5e-5)
        if compiled is not None:
            compiled_out = compiled(packed)
            compiled_dx, = torch.autograd.grad(compiled_out, packed, dout)
            torch.testing.assert_close(compiled_out, out)
            torch.testing.assert_close(compiled_dx, got_dx)

    def test_d16_kernel_cache_isolates_lengths(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from forest_p import _mps_attention_d16 as impl
        from forest_p._mps_attention_d16_shader import SOURCE

        kernel = SimpleNamespace(thread_execution_width=32, max_threads_per_threadgroup=128)
        library32 = SimpleNamespace(short_scores=kernel, product=kernel)
        library48 = SimpleNamespace(short_scores=kernel, product=kernel)
        impl.get_kernels.cache_clear()
        self.addCleanup(impl.get_kernels.cache_clear)
        with (patch.object(torch.backends.mps, "get_name", return_value="Apple M5", create=True),
              patch.object(torch.mps, "compile_shader", create=True,
                           side_effect=[library48, library32, RuntimeError("unavailable")]) as compile_shader):
            self.assertIsNone(impl.get_kernels(96))
            self.assertEqual(impl.get_kernels.cache_info().currsize, 0)
            self.assertIs(impl.get_kernels(), library48)
            self.assertIs(impl.get_kernels(48), library48)
            self.assertIs(impl.get_kernels(32), library32)
            self.assertIsNone(impl.get_kernels(64))
            self.assertIsNone(impl.get_kernels(64))
            self.assertIs(impl.get_kernels(32), library32)
            self.assertEqual([call.args[0] for call in compile_shader.call_args_list], [
                SOURCE,
                SOURCE.replace("    kSequence = 48,", "    kSequence = 32,", 1),
                SOURCE.replace("    kSequence = 48,", "    kSequence = 64,", 1),
            ])

    def test_d16_fallback_and_shape_gate(self):
        from unittest.mock import patch
        from forest_p import _mps_attention_d16 as impl

        packed = torch.randn(7, 48, 3, 4, 16, device="mps", requires_grad=True)
        dout = torch.randn_like(packed[:, :, 0])
        expected = forest_p.packed_causal_attention(packed, enabled=False)
        with patch.object(impl, "get_kernels", return_value=None):
            self.assertFalse(impl.supports(packed))
            out = forest_p.packed_causal_attention(packed)
            torch.testing.assert_close(out, expected)
            torch.testing.assert_close(torch.autograd.grad(out, packed, dout)[0],
                                       torch.autograd.grad(expected, packed, dout)[0])

        with patch.object(impl, "_available", side_effect=AssertionError("unexpected D16 shader probe")):
            self.assertFalse(impl.supports(packed[:, :16].contiguous()))
            self.assertFalse(impl.supports(packed[..., :15].contiguous()))
            self.assertFalse(impl.supports(packed.transpose(1, 3).contiguous().transpose(1, 3)))
            self.assertFalse(impl.supports(torch.empty(33, 48, 3, 4, 16, device="mps")))
            self.assertFalse(impl.supports(torch.empty(7, 32, 3, 8, 16, device="mps")))
            with torch.autocast("mps", dtype=torch.bfloat16):
                torch.testing.assert_close(forest_p.packed_causal_attention(packed),
                                           forest_p.packed_causal_attention(packed, enabled=False))

    def test_noncontiguous_and_autocast_use_native(self):
        x = torch.randn(1, 512, 3, 8, 64, device="mps", requires_grad=True)
        for layout in (x, x.transpose(1, 3)):
            with torch.autocast("mps", dtype=torch.bfloat16):
                ref = forest_p.packed_causal_attention(layout, enabled=False)
                got = forest_p.packed_causal_attention(layout)
            torch.testing.assert_close(got, ref)
        with self.subTest(layout="strided"):
            strided = x.detach().transpose(1, 4).contiguous().transpose(1, 4)
            self.assertFalse(strided.is_contiguous())
            torch.testing.assert_close(forest_p.packed_causal_attention(strided),
                                       forest_p.packed_causal_attention(strided, enabled=False))

    def test_large_finite_qk_scale_before_dot(self):
        from forest_p import _mps_attention

        # An unscaled FP32 dot of these two vectors overflows. The attention
        # score is finite, and equal scores give a uniform causal distribution.
        for shape in ((1, 512, 3, 8, 64), (16, 128, 3, 4, 64), (16, 48, 3, 4, 64)):
            with self.subTest(shape=shape):
                packed = torch.zeros(shape, device="mps")
                packed[:, :, :2] = 3e18
                packed[:, 0, 2] = 1
                packed[:, 1, 2] = -1
                if not _mps_attention.supports(packed):
                    self.skipTest("requires M5 FP32 attention kernels")
                x = packed.requires_grad_()
                y = forest_p.packed_causal_attention(x)
                expected = torch.zeros_like(y)
                expected[:, 0] = 1
                torch.testing.assert_close(y, expected, rtol=1e-5, atol=1e-6)
                dy = torch.zeros_like(y)
                dy[:, 1] = 1
                dx, = torch.autograd.grad(y, x, dy)
                expected_dx = torch.zeros_like(x)
                expected_dx[:, :2, 2] = 0.5
                expected_dx[:, 0, 1] = 1.2e19
                expected_dx[:, 1, 1] = -1.2e19
                torch.testing.assert_close(dx, expected_dx, rtol=2e-5, atol=1e-5)

    def test_negative_infinite_score_rows_match_native(self):
        from unittest.mock import patch

        from forest_p import _mps_attention, _mps_attention_d16

        for shape, implementation, suffix in (
            ((16, 16, 3, 4, 64), _mps_attention, ""),
            ((1, 512, 3, 8, 64), _mps_attention, ""),
            ((4, 512, 3, 8, 64), _mps_attention, "_s512"),
            ((1, 32, 3, 4, 16), _mps_attention_d16, "_d16"),
        ):
            with self.subTest(shape=shape):
                packed = torch.ones(shape, device="mps")
                if not implementation.supports(packed) or (
                    suffix == "_s512" and not _mps_attention._s512_available()
                ):
                    self.skipTest(f"requires M5 packed attention{suffix}")
                # Finite input elements produce negative-infinite logits. Only the
                # first query lacks a finite score once the zero key becomes visible.
                packed[:, :, 0] = 1e20
                packed[:, :, 1] = -1e20
                packed[:, 1, 1] = 0.
                packed.requires_grad_()
                with patch("forest_p._torch_ops._route", return_value=True):
                    expected = forest_p.packed_causal_attention(packed, enabled=False)
                    actual = forest_p.packed_causal_attention(packed)
                self.assertIn(f"mps_packed_causal_attention{suffix}_default", type(actual.grad_fn).__name__)
                expected_gradient, = torch.autograd.grad(expected, packed, torch.ones_like(expected))
                actual_gradient, = torch.autograd.grad(actual, packed, torch.ones_like(actual))
                self.assertEqual(expected[0, 0, 0, 0].item(), 0.)
                self.assertEqual(expected[0, 1, 0, 0].item(), 1.)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)

    def test_large_finite_backward_centers_in_score_scale(self):
        from forest_p import _mps_attention as impl

        magnitude, query = 2.8e38, 15
        for shape in ((1, 512, 3, 8, 64), (4, 512, 3, 8, 64), (16, 16, 3, 4, 64), (16, 128, 3, 4, 64)):
            with self.subTest(shape=shape):
                packed = torch.zeros(shape, device="mps", dtype=torch.float32)
                if not impl.supports(packed):
                    self.skipTest("requires M5 FP32 packed attention")
                if shape == (4, 512, 3, 8, 64) and not impl._s512_available():
                    self.skipTest("requires the S512 training kernel")
                if shape[1] < 512 and impl._short_kernel(shape[1]) is None:
                    self.skipTest("requires the short attention kernel")

                packed[:, :, 1, :, 0] = -1
                packed[:, 0, 1, :, 0] = 1
                packed[:, :, 2, :, 0] = -magnitude
                packed[:, 0, 2, :, 0] = magnitude
                packed.requires_grad_()
                output = forest_p.packed_causal_attention(packed)
                self.assertIn("mps_packed_causal_attention", type(output.grad_fn).__name__)
                upstream = torch.zeros_like(output)
                upstream[:, query, :, 0] = 1
                actual, = torch.autograd.grad(output, packed, upstream)

                # All causal probabilities are uniform because Q is zero.
                # In FP64, the softmax derivative for the first key is
                # 2 * magnitude * query / (query+1)^2. Its dot with K is twice as large.
                expected = torch.zeros_like(packed)
                expected[:, query, 0, :, 0] = 4 * magnitude * query / ((query + 1) ** 2 * 8)
                expected[:, :query + 1, 2, :, 0] = 1 / (query + 1)
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-5)

    def test_large_finite_backward_applies_scale_before_dot(self):
        from unittest.mock import patch

        from forest_p import _mps_attention, _mps_attention_d16

        magnitude, query = 2.8e38, 15
        for shape, implementation, suffix in (
            ((16, 16, 3, 4, 64), _mps_attention, ""),
            ((1, 512, 3, 8, 64), _mps_attention, ""),
            ((4, 512, 3, 8, 64), _mps_attention, "_s512"),
            ((1, 32, 3, 4, 16), _mps_attention_d16, "_d16"),
        ):
            with self.subTest(shape=shape):
                packed = torch.zeros(shape, device="mps")
                if not implementation.supports(packed) or (
                    suffix == "_s512" and not _mps_attention._s512_available()
                ):
                    self.skipTest(f"requires M5 packed attention{suffix}")
                packed[:, :, 1, :, 0] = -1
                packed[:, 0, 1, :, 0] = 1
                packed[:, :, 2, :, :2] = -magnitude
                packed[:, 0, 2, :, :2] = magnitude
                packed.requires_grad_()
                with patch("forest_p._torch_ops._route", return_value=True):
                    output = forest_p.packed_causal_attention(packed)
                self.assertIn(f"mps_packed_causal_attention{suffix}_default", type(output.grad_fn).__name__)
                upstream = torch.zeros_like(output)
                upstream[:, query, :, :2] = 1
                actual, = torch.autograd.grad(output, packed, upstream)

                # The unscaled dO @ V^T sums two FP32 values of magnitude 2.8e38.
                # Uniform causal probabilities make the scaled result finite.
                expected = torch.zeros_like(packed)
                expected[:, query, 0, :, 0] = 8 * magnitude * query / ((query + 1) ** 2 * shape[-1] ** 0.5)
                expected[:, :query + 1, 2, :, :2] = 1 / (query + 1)
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-5)

    def test_short_kernel_falls_back_to_generic_attention(self):
        from unittest.mock import patch
        from forest_p import _mps_attention as impl

        x = torch.randn(16, 128, 3, 4, 64, device="mps")
        if not impl.supports(x) or impl.get_short_kernel() is None:
            self.skipTest("requires M5 short attention kernel")
        dy = torch.randn_like(x[:, :, 0])
        y, p = impl._forward(x)
        dx = impl._backward_kernel(dy, x, p)
        with patch.object(impl, "get_short_kernel", return_value=None):
            generic, gp = impl._forward(x)
            gdx = impl._backward_kernel(dy, x, gp)
        for value, expected in zip((y, p, dx), (generic, gp, gdx)):
            torch.testing.assert_close(value, expected, rtol=5e-5, atol=3e-5)

    def test_variable_lengths_fall_back_when_the_shader_is_unavailable(self):
        from unittest.mock import patch
        from forest_p import _mps_attention as impl

        x = torch.randn(16, 48, 3, 4, 64, device="mps", requires_grad=True)
        dy = torch.randn_like(x[:, :, 0])
        with patch.object(impl, "get_variable_kernels", return_value=None):
            self.assertFalse(impl.supports(x))
            actual = forest_p.packed_causal_attention(x)
            native = forest_p.packed_causal_attention(x, enabled=False)
            torch.testing.assert_close(actual, native)
            torch.testing.assert_close(torch.autograd.grad(actual, x, dy)[0],
                                       torch.autograd.grad(native, x, dy)[0])
        # A rejected shape should not trigger first-use Metal compilation.
        with patch.object(impl, "_available", side_effect=AssertionError("unexpected Metal probe")):
            for length in (1, 15, 17, 127, 129):
                self.assertFalse(impl.supports(torch.empty(16, length, 3, 4, 64, device="mps")))

    def test_second_derivative_matches_native(self):
        from forest_p import _mps_attention

        torch.manual_seed(926)
        x = torch.randn(1, 512, 3, 8, 64, device="mps", requires_grad=True)
        if not _mps_attention.supports(x):
            self.skipTest("requires M5 FP32 attention kernels")
        grad = torch.randn_like(x[:, :, 0])
        direction = torch.randn_like(x)

        def hessian_vector(enabled):
            out = forest_p.packed_causal_attention(x, enabled=enabled)
            dx, = torch.autograd.grad(out, x, grad, create_graph=True)
            return torch.autograd.grad(dx, x, direction)[0]

        torch.testing.assert_close(hessian_vector(True), hessian_vector(False), rtol=2e-5, atol=2e-5)

    def test_compiled_causal_forward_backward(self):
        from forest_p import _mps_attention

        if not _mps_attention._available():
            self.skipTest("requires M5 FP32 attention kernels")
        for batch, length, heads in ((1, 512, 8), (16, 128, 4), (16, 16, 4), (16, 48, 4), (16, 112, 4)):
            with self.subTest(batch=batch, length=length, heads=heads):
                self._check_compiled_attention(batch, length, heads)

    def _check_compiled_attention(self, batch, length, heads):
        from forest_p import _mps_attention

        torch.manual_seed(126)
        host = torch.randn(batch, length, 3, heads, 64, dtype=torch.float64).float()
        packed = F.pad(host.flatten(), (1, 0)).to("mps")[1:].view(host.shape).requires_grad_()
        self.assertTrue(_mps_attention.supports(packed))
        if length == 128:
            self.assertFalse(_mps_attention.supports(packed[:-1]))
        dy = torch.randn(batch, heads, length, 64).transpose(1, 2)
        double = host.double().requires_grad_()
        ref = reference(double)
        dx, = torch.autograd.grad(ref, double, dy.double())
        compiled = torch.compile(forest_p.packed_causal_attention, fullgraph=True)
        out = compiled(packed)
        got_dx, = torch.autograd.grad(out, packed, dy.to("mps"))
        torch.testing.assert_close(out.cpu(), ref.float(), atol=3e-5, rtol=5e-5)
        torch.testing.assert_close(got_dx.cpu(), dx.float(), atol=3e-5, rtol=5e-5)
        # The upper triangle of the saved probability matrix is masked, including
        # entire tiles that were skipped by the matrix multiplication.
        with torch.no_grad():
            out, prob = torch.ops.forest_p.mps_packed_causal_attention.default(packed)
            self.assertTrue(torch.equal(prob.triu(1), torch.zeros_like(prob)))
            torch.testing.assert_close(prob.sum(-1), torch.ones_like(prob[..., 0]), atol=3e-6, rtol=0)
            changed = packed.detach().clone()
            cutoff = length // 2
            changed[:, cutoff:] += 3.0
            torch.testing.assert_close(forest_p.packed_causal_attention(changed)[:, :cutoff], out[:, :cutoff],
                                       rtol=0, atol=0)
