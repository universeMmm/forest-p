import math
import os
import unittest
from unittest.mock import patch

import forest_p
from benchmarks._test_support import setUpModule, torch

if torch is not None:
    from torch.nn import functional as F


def native_mlp(x, up, down):
    return F.linear(F.gelu(F.linear(x, up), approximate="none"), down)


def inputs(shape, hidden, seed=57):
    gen = torch.Generator().manual_seed(seed)
    width = shape[-1]
    return (
        torch.randn(shape, generator=gen),
        torch.randn(hidden, width, generator=gen) / math.sqrt(width),
        torch.randn(width, hidden, generator=gen) / math.sqrt(hidden),
    )


def forward_backward(fn, values, upstream, trainable=(True, True, True)):
    leaves = [v.detach().requires_grad_(on) for v, on in zip(values, trainable)]
    result = fn(*leaves)
    grads = torch.autograd.grad(result, [t for t in leaves if t.requires_grad], upstream)
    return (result.detach(), *grads)


class GeluMlpTests(unittest.TestCase):
    def test_unavailable_joint_gradient_shader_uses_original_tiles(self):
        from forest_p import _mps_mlp_shader as shader

        original = object()
        with patch.object(shader, "get_kernels", side_effect=(None, original)):
            library, tiling = shader.kernels_for.__wrapped__(256, True)
        self.assertIs(library, original)
        self.assertIs(tiling, shader.TILING[256])

    def test_cpu_fallback_with_both_settings(self):
        values = [t.double() for t in inputs((2, 5, 11), 17)]
        upstream = values[0]
        expected = forward_backward(native_mlp, values, upstream)
        for enabled in (True, False):
            actual = forward_backward(lambda *v: forest_p.gelu_mlp(*v, enabled=enabled), values, upstream)
            for result, reference in zip(actual, expected):
                torch.testing.assert_close(result, reference)


@unittest.skipUnless(torch is not None and torch.backends.mps.is_available(), "requires Apple GPU")
class AppleGeluMlpTests(unittest.TestCase):
    def compare_double_reference(self, fn, host, device, trainable=(True, True, True)):
        # Independent output gradients exercise both matrix gradient orientations.
        generator = torch.Generator().manual_seed(939)
        rows = math.prod(host[0].shape[:-1])
        dy = torch.randn(host[0].transpose(-1, -2).shape, generator=generator) / math.sqrt(rows)
        dy = dy.transpose(-1, -2)
        expected = forward_backward(native_mlp, [v.double() for v in host], dy.double(), trainable)
        actual = forward_backward(fn, device, dy.to("mps"), trainable)
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result.cpu(), reference.float(), rtol=3e-4, atol=2e-5)

    def test_eager_and_fullgraph_decoder_shapes(self):
        compiled = torch.compile(forest_p.gelu_mlp, fullgraph=True)
        for shape, fn in (((128, 256), forest_p.gelu_mlp), ((16, 128, 256), compiled),
                          ((192, 512), forest_p.gelu_mlp), ((4, 512, 512), compiled)):
            with self.subTest(shape=shape):
                host = inputs(shape, 4 * shape[-1])
                device = [v.to("mps") for v in host]
                if (os.environ.get("FOREST_P_REQUIRE_MPS") == "1" and
                        getattr(torch.backends.mps, "get_name", lambda: "")() == "Apple M5"):
                    from forest_p._mps_mlp import supports

                    self.assertTrue(supports(*device))
                self.compare_double_reference(fn, host, device)

    def test_medium_partial_tile_uses_native(self):
        from forest_p._mps_mlp import supports

        host = inputs((160, 512), 2048)
        device = [v.to("mps") for v in host]
        self.assertFalse(supports(*device))
        self.compare_double_reference(forest_p.gelu_mlp, host, device)

    def test_tiny_decoder_full_and_partial_gradient_grids(self):
        from forest_p import _mps_mlp
        from forest_p._mps_mlp_shader import TINY_TILING, kernels_for

        if (os.environ.get("FOREST_P_REQUIRE_MPS") == "1" and
                getattr(torch.backends.mps, "get_name", lambda: "")() == "Apple M5"):
            self.assertIs(kernels_for(256, True)[1], TINY_TILING)
        for length in (48, 50, 128):
            host = inputs((16, length, 256), 1024)
            device = [v.to("mps") for v in host]
            supported = _mps_mlp.supports(*device)
            for trainable in ((True, True, True), (True, False, True), (False, True, False)):
                with self.subTest(length=length, trainable=trainable):
                    with patch.object(_mps_mlp, "kernels_for", wraps=kernels_for) as grids:
                        self.compare_double_reference(forest_p.gelu_mlp, host, device, trainable)
                    if supported:
                        expected = length == 128 or (length == 48 and all(trainable))
                        self.assertEqual(grids.call_args.args, (256, expected))
                    elif grids.called:
                        # Older torch can probe the forward grid but cannot
                        # launch a Metal backward when no library is available.
                        grids.assert_called_once_with(256, length == 128)

    def test_frozen_inputs_and_weights(self):
        host = inputs((128, 256), 1024)
        device = [v.to("mps") for v in host]
        for trainable in ((False, True, True), (True, False, True),
                          (True, True, False), (False, False, True)):
            with self.subTest(trainable=trainable):
                self.compare_double_reference(forest_p.gelu_mlp, host, device, trainable)

    def compare_connected_input_derivatives(self, shape, operator):
        from forest_p._mps_mlp import supports

        device = tuple(v.to("mps") for v in inputs(shape, 4 * shape[-1], seed=327))
        if not supports(*device):
            self.skipTest("requires the Metal GELU MLP shaders")
        rng = torch.Generator(device="cpu").manual_seed(89)
        dy = torch.randn(device[0].shape, generator=rng, device="cpu").to("mps") / 32

        def derivatives(fn):
            leaves = tuple(t.detach().requires_grad_() for t in device)
            base, up, down = leaves
            result = fn(base + up[0], up, down)
            first = torch.autograd.grad(result, leaves, dy, create_graph=True)
            second = torch.autograd.grad(sum(gradient.sum() for gradient in first), leaves)
            return result, first, second

        with patch("forest_p._torch_ops._route", return_value=True):
            result, first, second = derivatives(forest_p.gelu_mlp)
        self.assertIn(operator, type(result.grad_fn).__name__)
        _, native_first, native_second = derivatives(native_mlp)
        torch.testing.assert_close(first, native_first, rtol=0, atol=0)
        torch.testing.assert_close(second, native_second, rtol=3e-5, atol=2e-6)

    def test_create_graph_preserves_connected_input_derivatives(self):
        self.compare_connected_input_derivatives((128, 256), "mps_gelu_mlp")

    def test_eligible_gelu_mlp_supports_batched_reverse_mode(self):
        from forest_p._mps_mlp import supports

        device = tuple(v.to("mps") for v in inputs((2, 64, 256), 1024))
        if not supports(*device):
            self.skipTest("requires the Metal GELU MLP shaders")
        generator = torch.Generator().manual_seed(419)
        cotangents = torch.randn((2, *device[0].shape), generator=generator).to("mps") / 32
        for trainable in ((True, True, True), (True, False, True), (False, True, False)):
            with self.subTest(trainable=trainable):
                leaves = tuple(v.detach().requires_grad_(flag) for v, flag in zip(device, trainable))
                active = [v for v in leaves if v.requires_grad]
                with patch("forest_p._torch_ops._route", return_value=True):
                    result = forest_p.gelu_mlp(*leaves)
                self.assertIn("mps_gelu_mlp", type(result.grad_fn).__name__)
                actual = torch.autograd.grad(result, active, cotangents, is_grads_batched=True)
                expected = torch.autograd.grad(native_mlp(*leaves), active, cotangents, is_grads_batched=True)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_scaled_half_create_graph_preserves_connected_input_derivatives(self):
        from forest_p import _mps_mlp_scaled_half, _torch_ops

        if not _mps_mlp_scaled_half.available():
            self.skipTest("requires the experimental FP16 FFN shaders")
        with patch.object(_torch_ops, "_mps_mlp_scaled_half", _mps_mlp_scaled_half):
            self.compare_connected_input_derivatives(_mps_mlp_scaled_half.SHAPE, "forest_ffn_half")

    def compare_saved_tensor_layouts(self, shape, operator):
        from forest_p._mps_mlp import supports

        device = tuple(v.to("mps") for v in inputs(shape, 4 * shape[-1]))
        if not supports(*device):
            self.skipTest("requires the Metal GELU MLP shaders")
        rng = torch.Generator().manual_seed(90)
        dy = torch.randn(shape, generator=rng).to("mps") / 32

        def fused(*values):
            result = forest_p.gelu_mlp(*values)
            self.assertIn(operator, type(result.grad_fn).__name__)
            return result

        def pack_strided(tensor):
            return torch.stack((tensor.detach(), torch.zeros_like(tensor)), dim=-1)

        def pack_shifted(tensor):
            return F.pad(tensor.detach().flatten(), (1, 0)), tensor.shape

        layouts = (("stride", pack_strided, lambda packed: packed[..., 0]),
                   ("offset", pack_shifted, lambda packed: packed[0][1:].view(packed[1])),
                   ("negative", lambda tensor: -tensor.detach(), torch._neg_view))
        with patch("forest_p._torch_ops._route", return_value=True):
            expected = forward_backward(fused, device, dy)
            for layout, pack, unpack in layouts:
                with self.subTest(layout=layout):
                    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
                        actual = forward_backward(fused, device, dy)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_saved_tensor_hooks_restore_equivalent_views(self):
        self.compare_saved_tensor_layouts((128, 256), "mps_gelu_mlp")

    def test_scaled_half_saved_tensor_hooks_restore_equivalent_views(self):
        from forest_p import _mps_mlp_scaled_half, _torch_ops

        if not _mps_mlp_scaled_half.available():
            self.skipTest("requires the experimental FP16 FFN shaders")
        with patch.object(_torch_ops, "_mps_mlp_scaled_half", _mps_mlp_scaled_half):
            self.compare_saved_tensor_layouts(_mps_mlp_scaled_half.SHAPE, "forest_ffn_half")

    def test_views_and_irregular_rows(self):
        for layout, rows in (("strided", 128), ("offset", 128), ("contiguous", 129)):
            with self.subTest(layout=layout):
                host = inputs((rows, 256), 1024)
                if layout == "strided":
                    device = [v.T.contiguous().to("mps").T for v in host]
                    self.assertTrue(all(not t.is_contiguous() for t in device))
                elif layout == "offset":
                    device = [F.pad(v.flatten(), (1, 0)).to("mps")[1:].view(v.shape) for v in host]
                    self.assertTrue(all(t.is_contiguous() and t.storage_offset() == 1 for t in device))
                else:
                    device = [v.to("mps") for v in host]
                self.compare_double_reference(forest_p.gelu_mlp, host, device)

    def test_autocast_preserves_native_precision(self):
        device = [v.to("mps") for v in inputs((128, 256), 1024)]
        dy = device[0].to(torch.bfloat16)

        def autocast_forward(fn, *values):
            with torch.autocast("mps", dtype=torch.bfloat16):
                return fn(*values)

        actual = forward_backward(lambda *v: autocast_forward(forest_p.gelu_mlp, *v), device, dy)
        expected = forward_backward(lambda *v: autocast_forward(native_mlp, *v), device, dy)
        self.assertEqual(actual[0].dtype, torch.bfloat16)
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference)
