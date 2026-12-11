import os
import subprocess
import sys
import unittest

import forest_p
from benchmarks._test_support import setUpModule, torch

if torch is not None:
    from forest_p.nn import ResidualRMSNorm


MPS = forest_p.backend_info("mps")
if os.environ.get("FOREST_P_REQUIRE_MPS") == "1" and not MPS["device_supported"]:
    raise RuntimeError(f"Apple GPU and Metal shaders required: {MPS}")


class PlatformTests(unittest.TestCase):
    def test_cold_operator_access_inside_full_graph(self):
        # A parent test may already have initialized the adapter and its operator registrations.
        program = """
import sys
import forest_p
assert 'torch' in sys.modules
import torch
assert isinstance(forest_p.device, torch.device)
assert str(forest_p.device) == forest_p.environment['pytorch']['selected_device']
@torch.compile(backend='eager', fullgraph=True)
def compute(x):
    norm, residual = forest_p.residual_rms_norm(x, x, x)
    return norm.sum() + residual.sum()
x = torch.ones(8, requires_grad=True)
compute(x).backward()
assert x.grad is not None and x.grad.isfinite().all()
"""
        subprocess.run([sys.executable, "-c", program], check=True)

    def test_startup_policy_and_user_device_override(self):
        program = """
from unittest.mock import patch
import torch
torch.set_default_device('meta')
import forest_p
expected = torch.device(forest_p.environment['pytorch']['selected_device'])
assert forest_p.device == expected
rescan = AssertionError('The framework must reuse its startup policy')
with patch.object(torch.cuda, 'is_available', side_effect=rescan), \
     patch.object(torch.backends.mps, 'is_available', side_effect=rescan):
    assert forest_p.select_device() == expected
    assert forest_p.select_device('cpu') == torch.device('cpu')
    assert forest_p.device == expected
    assert torch.get_default_device() == torch.device('meta')
"""
        subprocess.run([sys.executable, "-c", program], check=True)

    def test_backend_selection(self):
        self.assertTrue(forest_p.backend_info("cpu")["available"])
        self.assertEqual(forest_p.backend_info("cpu")["implementation"], "pytorch")
        self.assertEqual(forest_p.backend_info(), forest_p.backend_info("cuda"))
        selected = forest_p.select_device()
        self.assertTrue(forest_p.backend_info(selected)["available"])
        self.assertEqual(forest_p.select_device("cpu"), torch.device("cpu"))
        with self.assertRaises(ValueError):
            forest_p.select_device("meta")

    def test_existing_norm_owns_same_parameter(self):
        original = torch.nn.RMSNorm(8, eps=1e-5)
        optimizer = torch.optim.SGD(original.parameters(), lr=0.1)
        block = ResidualRMSNorm.from_rms_norm(original)
        self.assertIs(original.weight, block.weight)
        self.assertEqual(list(block.state_dict()), list(original.state_dict()))
        x = torch.rand(3, 8)
        y, skip = block(x, x)
        torch.testing.assert_close(y, original(skip))
        y.sum().backward()
        optimizer.step()
        self.assertFalse(torch.equal(block.weight, torch.ones_like(block.weight)))
        direct = ResidualRMSNorm.from_rms_norm(torch.nn.RMSNorm(8, elementwise_affine=False))
        torch.testing.assert_close(direct(x, x)[0], torch.nn.functional.rms_norm(2*x, (8,)))


@unittest.skipUnless(MPS["device_supported"], "requires Apple GPU and MPS shader compilation")
class AppleTrainingTests(unittest.TestCase):
    def test_compiled_bf16_ffn_falls_back_for_a_graph_break(self):
        from unittest.mock import patch

        from forest_p import _mps_bf16_ffn
        from forest_p.nn import GELUMLP, compile_training

        if not _mps_bf16_ffn.available():
            self.skipTest("requires the qualified M5 BF16 FFN kernels")

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.break_graph = True
                self.ffn = GELUMLP.from_layers(
                    torch.nn.Linear(512, 2048, bias=False, device="mps"),
                    torch.nn.GELU(),
                    torch.nn.Linear(2048, 512, bias=False, device="mps"),
                )

            def forward(self, x, allow_break):
                output = self.ffn(x)
                if allow_break and self.break_graph:
                    torch._dynamo.graph_break()
                return output

        model = Model()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        source = torch.ones(_mps_bf16_ffn.SHAPE, device="mps", dtype=torch.bfloat16, requires_grad=True)
        inputs = (source, *model.parameters())
        with (compile_training(model, optimizer, backend="eager") as session,
              torch.autocast("mps", dtype=torch.bfloat16),
              patch("forest_p._compiled_ffn.perf_counter", return_value=0.0) as clock,
              patch.object(session, "_bound", wraps=session._bound) as capture):
            self.assertEqual(session.capability, "m5_bf16")
            expected = model(source, True)
            actual = session(source, True)
            self.assertTrue(session._pending.invalid)
            self.assertEqual(session._pending.calls, 0)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            actual_gradients = torch.autograd.grad(actual.float().sum(), inputs)
            expected_gradients = torch.autograd.grad(expected.float().sum(), inputs)
            torch.testing.assert_close(actual_gradients, expected_gradients, rtol=0, atol=0)

            session(source, True)
            self.assertEqual(capture.call_count, 1)
            session(source, False)
            self.assertEqual(capture.call_count, 2)
            self.assertEqual(session._pending.calls, 1)
            optimizer.step()
            self.assertEqual(session.training_report()["workloads"], [])

            # The same input recovers once the model state changes and a retry is due.
            model.break_graph = False
            session(source, True)
            self.assertEqual(capture.call_count, 2)
            self.assertTrue(session._pending.invalid)
            optimizer.step()
            session(source, True)
            self.assertEqual(capture.call_count, 3)
            self.assertEqual(session._pending.calls, 1)
            self.assertFalse(session._pending.invalid)
            optimizer.step()

            session(source, True)
            state = session._pending.state
            optimizer.step()
            for _ in range(3):
                session(source, True)
                clock.return_value += 0.01
                optimizer.step()
            self.assertIsNotNone(state.trial.pending)
            learning = session.training_report()
            model.break_graph = True
            session(source, True)
            self.assertIsNone(state.trial)
            for delay in (2, 4, 8, 16, 32, 32):
                with self.subTest(delay=delay):
                    attempts = capture.call_count
                    for _ in range(delay - 1):
                        optimizer.step()
                    with patch.object(torch.mps, "synchronize", wraps=torch.mps.synchronize) as synchronize:
                        session(source, True)
                    synchronize.assert_not_called()
                    self.assertIsNone(session._pending.started)
                    self.assertEqual(capture.call_count, attempts)
                    optimizer.step()
                    session(source, True)
                    self.assertEqual(capture.call_count, attempts + 1)
                    self.assertTrue(session._pending.invalid)
                    self.assertIsNone(session._pending.started)
            self.assertEqual(session.training_report(), learning)

            # An elapsed deadline also allows recovery without an optimizer update.
            model.break_graph = False
            clock.return_value = 2.0
            attempts = capture.call_count
            session(source, True)
            self.assertEqual(capture.call_count, attempts + 1)
            self.assertEqual(session._pending.calls, 1)
            optimizer.step()
            self.assertEqual(session.training_report(), learning)
            session(source, True)
            self.assertEqual(session._pending.trial.position, 0)

    def test_compiled_bf16_ffn_matches_native_higher_derivatives(self):
        from forest_p import _mps_bf16_ffn
        from forest_p.nn import GELUMLP, compile_training

        if not _mps_bf16_ffn.available():
            self.skipTest("requires the qualified M5 BF16 FFN kernels")
        up = torch.nn.Linear(512, 2048, bias=False, device="mps")
        activation = torch.nn.GELU()
        down = torch.nn.Linear(2048, 512, bias=False, device="mps")
        model = GELUMLP.from_layers(up, activation, down)
        native = torch.nn.Sequential(up, activation, down)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        rng = torch.Generator(device="cpu").manual_seed(145)
        source = torch.randn(_mps_bf16_ffn.SHAPE, generator=rng, device="cpu")
        source = source.to("mps", torch.bfloat16).requires_grad_()
        inputs = (source, up.weight, down.weight)

        def derivatives(fn):
            x = source + up.weight[0].to(torch.bfloat16)
            with torch.autocast("mps", dtype=torch.bfloat16):
                output = fn(x)
            first = torch.autograd.grad(output.float().sum(), inputs, create_graph=True)
            second = torch.autograd.grad(sum(value.float().sum() for value in first), inputs)
            return first, second

        with compile_training(model, optimizer, backend="eager") as session:
            with torch.autocast("mps", dtype=torch.bfloat16):
                self.assertTrue(model.supports(source))
            actual = derivatives(session)
            self.assertEqual(session.capability, "m5_bf16")
            self.assertEqual(session._pending.calls, 1)
        torch.testing.assert_close(actual, derivatives(native), rtol=0, atol=0)

    def test_compiled_bf16_ffn_accepts_strided_saved_tensors_in_both_routes(self):
        from unittest.mock import patch

        from forest_p import _mps_bf16_ffn
        from forest_p.nn import GELUMLP, compile_training

        if not _mps_bf16_ffn.available():
            self.skipTest("requires the qualified M5 BF16 FFN kernels")
        up = torch.nn.Linear(512, 2048, bias=False, device="mps")
        down = torch.nn.Linear(2048, 512, bias=False, device="mps")
        model = GELUMLP.from_layers(up, torch.nn.GELU(), down)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        rng = torch.Generator(device="cpu").manual_seed(57)
        source = torch.rand(_mps_bf16_ffn.SHAPE, generator=rng).to("mps", torch.bfloat16).requires_grad_()
        operands = (source, up.weight, down.weight)

        def evaluate(session):
            with torch.autocast("mps", dtype=torch.bfloat16):
                out = session(source)
            return out, torch.autograd.grad(out.float().sum(), operands)

        def pack(tensor):
            tensor = tensor.detach()
            return tensor if tensor.ndim == 0 else torch.stack((tensor, torch.zeros_like(tensor)), dim=-1)

        def unpack(tensor):
            return tensor if tensor.ndim == 0 else tensor[..., 0]

        routes = ((_mps_bf16_ffn.NATIVE, {"gelu_mlp"}), (_mps_bf16_ffn.METAL, set()))
        for route, native in routes:
            with (self.subTest(route=route),
                  patch("forest_p._compiled_ffn.policy._native_choices", return_value=native),
                  compile_training(model, optimizer, backend="eager") as session):
                self.assertEqual(session.capability, "m5_bf16")
                expected = evaluate(session)
                with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
                    actual = evaluate(session)
                self.assertEqual(session._pending.route, route)
                self.assertEqual(session._pending.calls, 2)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_compiled_bf16_ffn_preserves_autograd_transforms(self):
        from forest_p import _mps_bf16_ffn
        from forest_p.nn import GELUMLP, compile_training

        if not _mps_bf16_ffn.available():
            self.skipTest("requires the qualified M5 BF16 FFN kernels")

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.ffn = GELUMLP.from_layers(
                    torch.nn.Linear(512, 2048, bias=False, device="mps"),
                    torch.nn.GELU(),
                    torch.nn.Linear(2048, 512, bias=False, device="mps"),
                )

            def forward(self, x, use_ffn):
                return self.ffn(x) if use_ffn else x.square()

        model = Model()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        source = torch.randn(_mps_bf16_ffn.SHAPE, device="mps", dtype=torch.bfloat16, requires_grad=True)
        with compile_training(model, optimizer, backend="eager") as session, torch.autocast("mps", dtype=torch.bfloat16):
            self.assertEqual(session.capability, "m5_bf16")
            session(source, True)
            pending = session._pending
            self.assertEqual(pending.calls, 1)

            # Native MPS linear does not provide a forward rule on this build.
            # The pointwise branch can still run under a dual level.
            with self.subTest(transform="forward_ad"), torch.autograd.forward_ad.dual_level():
                dual = torch.autograd.forward_ad.make_dual(source, torch.ones_like(source))
                expected = torch.autograd.forward_ad.unpack_dual(model(dual, False))
                actual = torch.autograd.forward_ad.unpack_dual(session(dual, False))
                self.assertIsNotNone(actual.tangent)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

            with self.subTest(transform="func_grad"):
                expected = torch.func.grad(lambda x: model(x, True).float().sum())(source)
                actual = torch.func.grad(lambda x: session(x, True).float().sum())(source)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

            self.assertIs(session._pending, pending)
            self.assertEqual(pending.calls, 1)

    def test_token_embedding_forward_ad_uses_native_tangent(self):
        from forest_p import _mps_token_embedding
        from forest_p.nn import TokenEmbedding

        layer = TokenEmbedding(65, 512, device="mps")
        ids = torch.arange(2048, device="mps").reshape(4, 512) % 65
        weight = layer.weight
        if not _mps_token_embedding.supports(ids, weight):
            self.skipTest("requires ordered M5 embedding gradients")
        self.assertEqual(type(layer(ids).grad_fn).__name__, "_EmbeddingBackward")

        tangent = torch.arange(weight.numel(), device="mps", dtype=weight.dtype).reshape_as(weight)
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(weight, tangent)
            actual = torch.autograd.forward_ad.unpack_dual(
                torch.func.functional_call(layer, {"weight": dual}, (ids,)))
        torch.testing.assert_close(actual.primal, torch.nn.functional.embedding(ids, weight))
        torch.testing.assert_close(actual.tangent, torch.nn.functional.embedding(ids, tangent))
        self.assertGreater(actual.tangent.abs().sum().item(), 0.)

    def test_metal_numerics(self):
        for dtype_name in MPS["dtypes"]:
            dtype = getattr(torch, dtype_name)
            for shape in ((2, 37), (129, 256), (3, 1023)):
                with self.subTest(dtype=dtype, shape=shape):
                    gen = torch.Generator().manual_seed(133)
                    source = [torch.randn(shape, generator=gen).to(dtype) for _ in range(2)]
                    weight = torch.randn(shape[-1], generator=gen)
                    x, residual, w = [t.to("mps").requires_grad_() for t in [*source, weight]]
                    upstream = [torch.randn(shape[::-1], generator=gen).to(dtype).T for _ in range(2)]
                    out = forest_p.residual_rms_norm(x, residual, w)
                    grads = torch.autograd.grad(out, (x, residual, w), tuple(t.to("mps") for t in upstream))
                    inputs = [t.detach().requires_grad_() for t in [*source, weight]]
                    summed = inputs[0] + inputs[1]
                    values = summed.double()
                    expected_norm = (values * (values.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
                                     * inputs[2].double()).to(dtype)
                    expected_grad = torch.autograd.grad((expected_norm, summed), inputs, upstream)
                    atol, rtol = (0.07, 0.025) if dtype == torch.bfloat16 else (2e-5, 2e-5)
                    for a, b in zip((*out, *grads), (expected_norm, summed, *expected_grad)):
                        torch.testing.assert_close(a.cpu(), b, atol=atol, rtol=rtol)

    def test_compiled_gradients_and_unused_weight(self):
        x = torch.randn(4, 19, device="mps", requires_grad=True)
        w = torch.ones(19, device="mps", requires_grad=True)
        op = torch.compile(forest_p.residual_rms_norm, fullgraph=True)
        y, _ = op(x, x, w)
        native, _ = forest_p.residual_rms_norm(x, x, w, enabled=False)
        for actual, expected in zip(torch.autograd.grad(y.sum(), (x,w)),
                                    torch.autograd.grad(native.sum(), (x,w))):
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        _, skip = forest_p.residual_rms_norm(x, x, w)
        skip.sum().backward()
        self.assertIsNone(w.grad)

    def test_compiled_tiled_norm_without_skip_gradient(self):
        from forest_p import _mps

        if _mps._tiled_256_library() is None:
            self.skipTest("requires the 256-thread Metal kernels")
        # The final tile has 13 rows. The activation also has a nonzero storage offset.
        shape = (3, 47, 256)
        generator = torch.Generator().manual_seed(311)
        source = torch.randn(3 * 47 * 256 + 1, generator=generator).to("mps")
        x = source[1:].view(shape).requires_grad_()
        weight = torch.randn(256, generator=generator).to("mps").requires_grad_()
        upstream = torch.randn(shape, generator=generator).to("mps")
        compiled = torch.compile(forest_p.residual_rms_norm, fullgraph=True)
        normalized, summed = compiled(x, x, weight)
        expected, expected_sum = forest_p.residual_rms_norm(x, x, weight, enabled=False)
        actual_grad = torch.autograd.grad(normalized, (x, weight), upstream)
        expected_grad = torch.autograd.grad(expected, (x, weight), upstream)
        for actual, reference in zip((normalized, summed, *actual_grad),
                                     (expected, expected_sum, *expected_grad)):
            torch.testing.assert_close(actual, reference, rtol=3e-5, atol=3e-5)

    def test_unsupported_layout_falls_back_on_mps(self):
        x = torch.randn(8, 12, device="mps").T
        w = torch.ones(8, device="mps")
        for got, expected in zip(forest_p.residual_rms_norm(x,x,w),
                                 forest_p.residual_rms_norm(x,x,w,enabled=False)):
            self.assertEqual(got.device.type, "mps")
            torch.testing.assert_close(got, expected)
