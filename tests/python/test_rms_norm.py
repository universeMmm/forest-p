"""Run from a wheel installation with unittest discover -s tests/python."""

import os
import unittest
from unittest.mock import patch

import forest_p
from benchmarks._test_support import setUpModule, torch

if torch is not None:
    import torch.nn.functional as F


EPS = 1e-6
BACKEND = forest_p.backend_info()
CUDA_READY = BACKEND["device_supported"]
if os.environ.get("FOREST_P_REQUIRE_CUDA") == "1" and not CUDA_READY:
    raise RuntimeError(f"CUDA wheel and NVIDIA GPU required: {BACKEND}")


def native(x, residual, weight):
    summed = x + residual
    norm = F.rms_norm(summed, (summed.shape[-1],), weight, EPS)
    return norm.to(summed.dtype), summed


def leaves(tensors):
    return tuple(t.detach().clone().requires_grad_(True) for t in tensors)


class NativePathTests(unittest.TestCase):
    def test_backend_diagnostics(self):
        self.assertEqual(BACKEND["torch_version"], str(torch.__version__))
        self.assertEqual(BACKEND["cuda_available"], torch.cuda.is_available())
        if not CUDA_READY:
            self.assertTrue(BACKEND["reason"])

    def test_fallback_and_disabled_gradients(self):
        gen = torch.Generator().manual_seed(17)
        x = torch.randn(4, 7, generator=gen, dtype=torch.float64).T
        inputs = (x, torch.randn_like(x), torch.randn(4, generator=gen, dtype=x.dtype))
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                actual_inputs, expected_inputs = leaves(inputs), leaves(inputs)
                actual = forest_p.residual_rms_norm(*actual_inputs, eps=EPS, enabled=enabled)
                expected = native(*expected_inputs)
                upstream = tuple(torch.randn(t.shape, generator=gen, dtype=t.dtype) for t in expected)
                actual_grad = torch.autograd.grad(actual, actual_inputs, upstream)
                expected_grad = torch.autograd.grad(expected, expected_inputs, upstream)
                for a, b in zip((*actual, *actual_grad), (*expected, *expected_grad)):
                    torch.testing.assert_close(a, b)

    def test_fallback_preserves_activation_dtype(self):
        x = torch.linspace(-2, 2, 16).reshape(2, 8).to(torch.bfloat16)
        weight = torch.linspace(0.5, 1.5, 8)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            result = forest_p.residual_rms_norm(x, x, weight, eps=EPS)
            reference = native(x, x, weight)
        for actual, expected in zip(result, reference):
            self.assertEqual(actual.dtype, torch.bfloat16)
            torch.testing.assert_close(actual, expected)

    def test_fallback_compiles_as_full_graph(self):
        def loss(x, residual, weight):
            norm, skip = forest_p.residual_rms_norm(x, residual, weight, eps=EPS)
            return norm.square().mean() + skip.mean()

        inputs = leaves((torch.ones(3, 8), torch.zeros(3, 8), torch.ones(8)))
        compiled = torch.compile(loss, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(*inputs), loss(*inputs))
        for got, want in zip(torch.autograd.grad(compiled(*inputs), inputs),
                             torch.autograd.grad(loss(*inputs), inputs)):
            torch.testing.assert_close(got, want)


@unittest.skipUnless(torch is not None and torch.backends.mps.is_available(), "requires MPS")
class MpsAutogradTests(unittest.TestCase):
    def setUp(self):
        from forest_p import _mps

        self.supported_pairs = _mps._supported_pairs()
        if (torch.float32, torch.float32) not in self.supported_pairs:
            self.skipTest("requires fused Metal residual RMSNorm")
        torch.manual_seed(845)

    def test_shader_syntax_failure_preserves_available_dtype_paths(self):
        from forest_p import _mps

        self.addCleanup(_mps._availability.cache_clear)
        self.addCleanup(_mps._library.cache_clear)
        compiler = torch.mps.compile_shader
        x = torch.ones(3, 37, device="mps", dtype=torch.float32, requires_grad=True)
        weight = torch.ones(37, device=x.device, dtype=x.dtype)
        native_result = forest_p.residual_rms_norm(x, x, weight, enabled=False)

        for fp32_available in (True, False):
            with self.subTest(fp32_available=fp32_available):
                _mps._availability.cache_clear()
                _mps._library.cache_clear()

                def compile_supported(source):
                    if fp32_available and "using activation_t = float;" in source:
                        return compiler(source)
                    raise SyntaxError("Metal compiler rejected the dtype")

                with patch.object(torch.mps, "compile_shader", side_effect=compile_supported):
                    info = forest_p.backend_info("mps")
                    self.assertTrue(info["available"])
                    self.assertEqual(info["device_supported"], fp32_available)
                    self.assertEqual(info["dtypes"], ["float32"] if fp32_available else [])
                    self.assertEqual(info["reason"], None if fp32_available else "Metal compiler rejected the dtype")
                    result = forest_p.residual_rms_norm(x, x, weight)
                    self.assertEqual("mps_residual_rms_norm" in type(result[0].grad_fn).__name__, fp32_available)
                    torch.testing.assert_close(result, native_result)

    def test_public_default_epsilon_uses_native_forward_and_backward(self):
        compiled = torch.compile(forest_p.residual_rms_norm, backend="eager", fullgraph=True)
        for dtype, weight_dtype in self.supported_pairs:
            with self.subTest(dtype=dtype, weight_dtype=weight_dtype):
                args = (torch.zeros((3, 19), device="mps", dtype=dtype),
                        torch.zeros((3, 19), device="mps", dtype=dtype),
                        torch.ones(19, device="mps", dtype=weight_dtype))

                def run(op, enabled):
                    inputs = leaves(args)
                    outputs = op(*inputs, eps=None, enabled=enabled)
                    result = outputs[0].sum() + outputs[1].sum()
                    return outputs, torch.autograd.grad(result, inputs)

                expected = run(forest_p.residual_rms_norm, False)
                torch.testing.assert_close(run(forest_p.residual_rms_norm, True), expected,
                                           rtol=0, atol=0)
                torch.testing.assert_close(run(compiled, True), expected, rtol=0, atol=0)

    def test_tiny_epsilon_preserves_native_mps_gradients(self):
        from forest_p import _mps_plain_norm

        torch.compiler.reset()
        self.addCleanup(torch.compiler.reset)
        x = torch.full((16, 16, 256), 1e-20, device="mps", requires_grad=True)
        residual = torch.zeros_like(x, requires_grad=True)
        weight = torch.ones(256, device="mps", requires_grad=True)
        cases = [(forest_p.residual_rms_norm, (x, residual, weight))]
        if _mps_plain_norm._available():
            cases.append((forest_p.rms_norm, (x, weight)))

        for op, inputs in cases:
            compiled = torch.compile(op, backend="eager", fullgraph=True)
            for eps in (0., 1e-44, 1e-29, float("inf"), -float("inf"), float("nan")):
                with self.subTest(operator=op.__name__, eps=eps):
                    def run(fn, enabled):
                        outputs = fn(*inputs, eps=eps, enabled=enabled)
                        if isinstance(outputs, torch.Tensor):
                            outputs = (outputs,)
                        upstream = tuple(torch.ones_like(output) for output in outputs)
                        return outputs, torch.autograd.grad(outputs, inputs, upstream)

                    with patch("forest_p._torch_ops._route", return_value=True):
                        expected = run(op, False)
                        torch.testing.assert_close(run(op, True), expected, rtol=0, atol=0, equal_nan=True)
                        torch.testing.assert_close(run(compiled, True), expected, rtol=0, atol=0, equal_nan=True)

    def test_fused_outputs_have_differentiable_vjp(self):
        for dtype, weight_dtype in self.supported_pairs:
            with self.subTest(dtype=dtype, weight_dtype=weight_dtype):
                values = (torch.randn(5, 37, device="mps", dtype=dtype),
                          torch.randn(5, 37, device="mps", dtype=dtype),
                          torch.randn(37, device="mps", dtype=weight_dtype))
                first = tuple(torch.randn_like(values[0]) for _ in range(2))
                second = tuple(torch.randn_like(t) for t in values)

                def derivatives(enabled):
                    inputs = leaves(values)
                    outputs = forest_p.residual_rms_norm(*inputs, eps=EPS, enabled=enabled)
                    if enabled:
                        self.assertIn("mps_residual_rms_norm", type(outputs[0].grad_fn).__name__)
                    vjp = torch.autograd.grad(outputs, inputs, first, create_graph=True)
                    hvp = torch.autograd.grad(vjp, inputs, second)
                    return vjp, hvp

                got, want = derivatives(True), derivatives(False)
                tolerances = dict(atol=5e-5, rtol=1e-4) if dtype == torch.float32 else dict(atol=.12, rtol=.05)
                torch.testing.assert_close(got, want, **tolerances)
                self.assertGreater(sum(gradient.abs().sum().item() for gradient in got[1]), 0.)

    def test_fused_backward_accepts_strided_saved_tensor_views(self):
        def pack(tensor):
            return torch.stack((tensor.detach(), torch.zeros_like(tensor)), dim=-1)

        def unpack(packed):
            restored = packed[..., 0]
            self.assertFalse(restored.is_contiguous())
            return restored

        cases = [((5, 37), dtype, weight_dtype) for dtype, weight_dtype in self.supported_pairs]
        cases.append(((128, 256), torch.float32, torch.float32))
        for shape, dtype, weight_dtype in cases:
            with self.subTest(shape=shape, dtype=dtype, weight_dtype=weight_dtype):
                values = (torch.randn(shape, device="mps", dtype=dtype),
                          torch.randn(shape, device="mps", dtype=dtype),
                          torch.randn(shape[-1], device="mps", dtype=weight_dtype))
                inputs = leaves(values)
                upstream = tuple(torch.randn_like(values[0]) for _ in range(2))
                with patch("forest_p._torch_ops._route", return_value=True):
                    expected = torch.autograd.grad(forest_p.residual_rms_norm(*inputs), inputs, upstream)
                    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
                        outputs = forest_p.residual_rms_norm(*inputs)
                    self.assertIn("mps_residual_rms_norm", type(outputs[0].grad_fn).__name__)
                    actual = torch.autograd.grad(outputs, inputs, upstream)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_bf16_vjp_rounds_before_adding_residual_cotangent(self):
        if (torch.bfloat16, torch.float32) not in self.supported_pairs:
            self.skipTest("requires BF16 activations and FP32 weights in Metal residual RMSNorm")
        base = torch.zeros(3, 37, device="mps", dtype=torch.bfloat16)
        weight = torch.linspace(.07, .21, 37, device="mps", dtype=torch.float32)
        dy = torch.ones_like(base)
        values = (base, base, weight)
        reference = leaves(values)
        norm, _ = forest_p.residual_rms_norm(*reference, eps=1.0, enabled=False)
        dskip = -torch.autograd.grad(norm, reference[0], dy)[0]

        for create_graph in (False, True):
            with self.subTest(create_graph=create_graph):
                inputs = leaves(values)
                outputs = forest_p.residual_rms_norm(*inputs, eps=1.0)
                self.assertIn("mps_residual_rms_norm", type(outputs[0].grad_fn).__name__)
                dx, dr, _ = torch.autograd.grad(outputs, inputs, (dy, dskip), create_graph=create_graph)
                torch.testing.assert_close((dx, dr), (base, base), rtol=0, atol=0)
                if create_graph:
                    derivative, = torch.autograd.grad(dx.sum(), inputs[-1])
                    torch.testing.assert_close(derivative, torch.full_like(weight, base.size(0)), rtol=0, atol=0)

    def test_forward_ad_and_functional_grad_use_native(self):
        x = torch.randn(4, 64, device="mps", requires_grad=True)
        residual = torch.randn_like(x)
        weight = torch.randn(64, device="mps")
        tangent = torch.randn_like(x)

        def norm(value, *, enabled):
            return forest_p.residual_rms_norm(value, residual, weight, eps=EPS, enabled=enabled)[0]

        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(x, tangent)
            want = torch.autograd.forward_ad.unpack_dual(norm(dual, enabled=False))
            got = torch.autograd.forward_ad.unpack_dual(norm(dual, enabled=True))
            self.assertGreater(want.tangent.abs().sum().item(), 0.)
            torch.testing.assert_close(got, want)

        want = torch.func.grad(lambda value: norm(value, enabled=False).sum())(x)
        got = torch.func.grad(lambda value: norm(value, enabled=True).sum())(x)
        torch.testing.assert_close(got, want)


@unittest.skipUnless(CUDA_READY, "requires the CUDA wheel and a visible NVIDIA GPU")
class CudaPathTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)

    def test_registration(self):
        args = (*leaves((torch.randn(3, 7, device="cuda"), torch.randn(3, 7, device="cuda"),
                         torch.randn(7, device="cuda"))), EPS)
        torch.library.opcheck(torch.ops.forest_p.residual_rms_norm.default, args)
        _, summed, inv = torch.ops.forest_p.residual_rms_norm(*args)
        bwd = (torch.randn_like(summed), None, summed.detach(), args[2].detach(), inv.detach())
        torch.library.opcheck(torch.ops.forest_p.residual_rms_norm_backward.default, bwd)

    def test_two_outputs_and_gradients(self):
        dtypes = [torch.float32]
        if torch.cuda.is_bf16_supported():
            dtypes.append(torch.bfloat16)
        for dtype in dtypes:
            for weight_dtype in dict.fromkeys((torch.float32, dtype)):
                for selected in ((0,), (1,), (0, 1)):
                    with self.subTest(dtype=dtype, weight=weight_dtype, selected=selected):
                        self.compare_outputs(dtype, weight_dtype, selected)

    def test_multiple_columns_per_thread_and_cross_block_weight_reduction(self):
        self.compare_outputs(torch.float32, torch.float32, (0, 1), rows=513, width=1023)

    def compare_outputs(self, dtype, weight_dtype, selected, rows=5, width=37):
        # An odd width exercises the last partial warp. The upstream grads are strided.
        x, r = (torch.randn(rows, width, device="cuda", dtype=dtype) for _ in range(2))
        weight = torch.randn(width, device="cuda", dtype=weight_dtype)
        inputs = leaves((x, r, weight))
        norm, summed = forest_p.residual_rms_norm(*inputs, eps=EPS)
        ref_inputs = leaves((x, r, weight))
        ref_sum = ref_inputs[0] + ref_inputs[1]
        fp64_sum = ref_sum.double()
        ref_norm = (fp64_sum * torch.rsqrt(fp64_sum.square().mean(-1, keepdim=True) + EPS)
                    * ref_inputs[2].double()).to(dtype)
        got, ref = (norm, summed), (ref_norm, ref_sum)
        upstream = tuple(torch.randn(width, rows, device="cuda", dtype=dtype).T for _ in selected)
        actual_grads = torch.autograd.grad(tuple(got[i] for i in selected), inputs, upstream,
                                           allow_unused=True, materialize_grads=True)
        ref_grads = torch.autograd.grad(tuple(ref[i] for i in selected), ref_inputs, upstream,
                                        allow_unused=True, materialize_grads=True)
        atol, rtol = (0.04, 0.025) if dtype == torch.bfloat16 else (5e-6, 2e-5)
        for actual, expected in zip((*got, *actual_grads), (*ref, *ref_grads)):
            # The FP32 weight gradient sums rows in a different order from the FP64 reference.
            tolerance = max(atol, 2e-5) if actual.shape == weight.shape and rows > 512 else atol
            torch.testing.assert_close(actual, expected, atol=tolerance, rtol=rtol)

    def test_non_default_stream_and_compiled_optimizer_update(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            x = torch.randn(2, 3, 256, device="cuda")
            r = torch.randn_like(x)
            initial = torch.randn(256, device="cuda")

            def run(enabled):
                weight = torch.nn.Parameter(initial.clone())
                opt = torch.optim.AdamW([weight], lr=0.001)

                def loss():
                    y, s = forest_p.residual_rms_norm(x, r, weight, eps=EPS, enabled=enabled)
                    return (y.sin() * s).mean()

                compiled_loss = torch.compile(loss, fullgraph=True)
                for _ in range(3):
                    opt.zero_grad(set_to_none=True)
                    compiled_loss().backward()
                    opt.step()
                return weight.detach().clone()

            reference, result = run(False), run(True)
        stream.synchronize()
        torch.testing.assert_close(result, reference, rtol=2e-5, atol=5e-6)

    def test_unused_norm_does_not_update_weight(self):
        x, r, weight = leaves((torch.ones(2, 8, device="cuda"), torch.ones(2, 8, device="cuda"),
                               torch.ones(8, device="cuda")))
        original = weight.detach().clone()
        opt = torch.optim.AdamW([weight], lr=0.1, weight_decay=0.1)
        _, skip = forest_p.residual_rms_norm(x, r, weight, eps=EPS)
        skip.sum().backward()
        self.assertIsNone(weight.grad)
        opt.step()
        torch.testing.assert_close(weight, original)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                         "requires BF16 on CUDA")
    def test_small_model_bf16_training_matches_native(self):
        from benchmarks.tiny_decoder import TinyDecoder

        baseline, fused = (TinyDecoder(65, enabled=flag, activation_dtype=torch.bfloat16).cuda()
                           for flag in (False, True))
        fused.load_state_dict(baseline.state_dict())
        models = (baseline, fused)
        optimizers = [torch.optim.AdamW(m.parameters(), lr=3e-4, fused=True) for m in models]
        initial = torch.nn.utils.parameters_to_vector(baseline.parameters()).detach()

        def relative_error(actual, reference):
            return ((actual - reference).norm() / reference.norm().clamp_min(1e-9)).item()

        for _ in range(3):
            tokens = torch.randint(65, (2, 33), device="cuda")
            losses, grads = [], []
            for model, optimizer in zip(models, optimizers):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(tokens[:, :-1])
                    loss = F.cross_entropy(logits.flatten(0, 1).float(), tokens[:, 1:].reshape(-1))
                loss.backward()
                grads.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
                optimizer.step()
                losses.append(loss.detach())
            torch.testing.assert_close(losses[1], losses[0], atol=0.02, rtol=0.0)
            self.assertLess(relative_error(grads[1], grads[0]), 0.05)
        updates = [torch.nn.utils.parameters_to_vector(m.parameters()).detach() - initial for m in models]
        self.assertLess(relative_error(updates[1], updates[0]), 0.18)

    def test_unsupported_layout_or_width_uses_native(self):
        for x in (torch.randn(2, 1025, device="cuda"), torch.randn(8, 3, device="cuda").T):
            w = torch.randn(x.shape[-1], device="cuda")
            for actual, expected in zip(forest_p.residual_rms_norm(x, x, w, eps=EPS),
                                        native(x, x, w)):
                torch.testing.assert_close(actual, expected)
