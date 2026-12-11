import importlib.util
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks._test_support import setUpModule, torch

if torch is not None:
    from torch import nn

    from benchmarks.competitors import (
        _install_competitor,
        _TransformerEngineResidualNorm,
        check_competitor_numerics,
        check_competitor_trace,
        configure_competitor,
    )
    from benchmarks.tiny_decoder import EPS, TinyDecoder


class CompetitorTests(unittest.TestCase):
    def test_adapted_parameter_keeps_native_checkpoint_keys_and_gradient(self):
        # Exercise the weight binding on CPU with a public RMSNorm module that
        # owns a real Parameter. The vendor's CUDA implementation is tested below.
        model = TinyDecoder(65, enabled=False)
        before = set(model.state_dict())
        block = model.blocks[0]
        scale = block.ffn_norm_weight
        norm = nn.RMSNorm(scale.numel(), eps=EPS)
        block.competitor_norm = _TransformerEngineResidualNorm(norm, scale)
        self.assertEqual(set(model.state_dict()), before)
        self.assertEqual(sum(p is scale for p in model.parameters()), 1)
        self.assertIs(norm.weight, scale)
        model.eval()
        self.assertFalse(norm.training)
        check_competitor_numerics(model)

    def test_missing_optional_package_does_not_time_native(self):
        model = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device=torch.device("cuda"))]),
                                blocks=[])
        with patch.dict(sys.modules, {"liger_kernel.ops.fused_add_rms_norm": None}):
            with self.assertRaisesRegex(RuntimeError, "liger dependency"):
                configure_competitor(model, "liger")

    def test_model_profiles_keep_parameter_identity_and_visit_all_sites(self):
        # CPU fixture for installation, execution evidence and parity checks.
        # Numerical vendor behavior is covered separately on CUDA.
        class Norm(nn.RMSNorm):
            def __init__(self, width, eps, device, params_dtype, zero_centered_gamma):
                assert not zero_centered_gamma
                super().__init__(width, eps=eps, device=device, dtype=params_dtype)

        class Linear(nn.Linear):
            def __init__(self, i, o, bias, device, params_dtype, init_method):
                super().__init__(i, o, bias=bias, device=device, dtype=params_dtype)

        def norm(x, w, eps, offset, casting, in_place, row_mode):
            assert offset == 0 and casting == "gemma" and not in_place and row_mode is None
            return torch.nn.functional.rms_norm(x, (w.numel(),), w, eps)

        def fused(u, x, w, eps, offset, casting, in_place):
            summed = u + x
            return norm(summed, w, eps, offset, casting, in_place, None), summed

        fixture = {
            "transformer_engine.pytorch": SimpleNamespace(RMSNorm=Norm, Linear=Linear),
            "liger_kernel.ops.rms_norm": SimpleNamespace(LigerRMSNormFunction=SimpleNamespace(apply=norm)),
            "liger_kernel.ops.fused_add_rms_norm": SimpleNamespace(
                LigerFusedAddRMSNormFunction=SimpleNamespace(apply=fused)),
        }
        with patch.dict(sys.modules, fixture), patch("benchmarks.competitors.version", return_value="fixture"):
            for name, count in (("liger-model", 9), ("transformer-engine-model", 25)):
                with self.subTest(name=name):
                    model = TinyDecoder(65, enabled=False)
                    weights = {name: id(w) for name, w in model.named_parameters()}
                    metadata = _install_competitor(model, name)
                    self.assertEqual(metadata["replaced"], count)
                    self.assertEqual(weights, {name: id(w) for name, w in model.named_parameters()})
                    self.assertEqual(set(model.state_dict()), set(weights))
                    evidence = check_competitor_numerics(model)["model"]["module_calls"]
                    self.assertEqual(set(metadata["modules"]), set(evidence))
                    self.assertTrue(all(counts == {"forward": 1, "backward": 1} for counts in evidence.values()))

    def test_accepts_vendor_device_kernels_in_both_directions_only(self):
        kernels = {
            "liger": ("_fused_add_rms_norm_forward_kernel", "_fused_add_rms_norm_backward_kernel"),
            "transformer-engine": ("transformer_engine::normalization::rmsnorm_fwd_tuned_kernel",
                                   "transformer_engine::normalization::rmsnorm_bwd_tuned_kernel"),
        }
        for name, (fwd, bwd) in kernels.items():
            with self.subTest(name=name):
                cpu = torch.autograd.DeviceType.CPU
                cuda = torch.autograd.DeviceType.CUDA
                events = [SimpleNamespace(name=fwd, device_type=cuda), SimpleNamespace(name=bwd, device_type=cpu)]
                with self.assertRaisesRegex(RuntimeError, "forward/backward"):
                    check_competitor_trace(name, events)
                events[1].device_type = cuda
                self.assertEqual(check_competitor_trace(name, events), {"forward": [fwd], "backward": [bwd]})
                if name == "liger":
                    with self.assertRaisesRegex(RuntimeError, "forward/backward"):
                        check_competitor_trace("liger-model", events)
                    for phase in ("forward", "backward"):
                        events.append(SimpleNamespace(name=f"_rms_norm_{phase}_kernel", device_type=cuda))
                    self.assertEqual(len(check_competitor_trace("liger-model", events)), 4)


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "requires an NVIDIA GPU")
class VendorCudaTests(unittest.TestCase):
    def check_site(self, name, package):
        if importlib.util.find_spec(package) is None:
            self.skipTest(f"{package} is unavailable")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
        model = TinyDecoder(65, enabled=False, activation_dtype=dtype).cuda()
        keys = set(model.state_dict())
        weights = list(model.parameters())
        metadata = configure_competitor(model, name)
        expected = {"liger-model": 9, "transformer-engine-model": 25}
        self.assertEqual(metadata["replaced"], expected.get(name, len(model.blocks)))
        self.assertEqual(keys, set(model.state_dict()))
        self.assertEqual([id(p) for p in weights], [id(p) for p in model.parameters()])
        check_competitor_numerics(model)

    def test_liger(self):
        self.check_site("liger", "liger_kernel")

    def test_transformer_engine(self):
        self.check_site("transformer-engine", "transformer_engine")

    def test_liger_model(self):
        self.check_site("liger-model", "liger_kernel")

    def test_transformer_engine_model(self):
        self.check_site("transformer-engine-model", "transformer_engine")
