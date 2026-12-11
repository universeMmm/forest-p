"""Verify the selected public AdamW backend and native optimizer compatibility."""
import copy
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from benchmarks._test_support import torch, setUpModule
from forest_p.optim import _supports_fused_m5


requires_fused_m5 = unittest.skipUnless(
    torch is not None and torch.backends.mps.is_available() and _supports_fused_m5(torch),
    "requires an Apple M5 GPU with fused AdamW",
)


class AdamWFactoryTests(unittest.TestCase):
    def test_missing_mps_fusion_leaves_native_choice(self):
        dispatch = Mock(return_value=True)
        runtime = SimpleNamespace(
            _fused_adamw_=lambda: None,
            _C=SimpleNamespace(_dispatch_has_kernel_for_dispatch_key=dispatch),
            backends=SimpleNamespace(mps=SimpleNamespace(get_name=lambda: "Apple M5")),
        )
        self.assertTrue(_supports_fused_m5(runtime))
        dispatch.assert_called_once_with("aten::_fused_adamw_", "MPS")
        dispatch.return_value = False
        self.assertFalse(_supports_fused_m5(runtime))
        dispatch.side_effect = RuntimeError("operator does not exist")
        self.assertFalse(_supports_fused_m5(runtime))
        del runtime._C
        self.assertFalse(_supports_fused_m5(runtime))
        del runtime._fused_adamw_
        self.assertFalse(_supports_fused_m5(runtime))

    def test_cpu_preserves_optimizer_scheduler_and_resume(self):
        from forest_p.optim import adamw

        a = torch.nn.Parameter(torch.arange(17, dtype=torch.float32))
        b = torch.nn.Parameter(a.detach().clone())
        options = dict(lr=0.017, betas=(0.88, 0.92), weight_decay=0.1, amsgrad=True)
        managed = adamw((p for p in (a,)), **options)
        self.assertIs(type(managed), torch.optim.AdamW)
        raw = torch.optim.AdamW([b], **options)
        schedulers = [torch.optim.lr_scheduler.StepLR(op, 1, gamma=0.97) for op in (managed, raw)]
        for i in range(3):
            for opt, p, schedule in zip((managed, raw), (a, b), schedulers):
                p.grad = torch.cos(p.detach()) * (i + 1)
                opt.step()
                schedule.step()
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        resumed = adamw([b], lr=1e-3)
        resumed.load_state_dict(copy.deepcopy(raw.state_dict()))
        for opt, p in ((managed, a), (resumed, b)):
            p.grad = torch.sin(p.detach())
            opt.step()
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        for name in managed.state[a]:
            torch.testing.assert_close(managed.state[a][name], resumed.state[b][name], rtol=0, atol=0)

    def test_explicit_constructor_choice_is_preserved(self):
        from forest_p.optim import adamw

        for kwargs in (dict(fused=False), dict(foreach=False), dict(foreach=True), dict(fused=True)):
            p = torch.nn.Parameter(torch.ones(4))
            opt = adamw([p], **kwargs)
            for k, v in kwargs.items():
                self.assertIs(opt.param_groups[0][k], v)

    @requires_fused_m5
    def test_auto_fusion_rejects_overlapping_parameters_but_accepts_disjoint_views(self):
        from forest_p.optim import adamw

        width = 8192

        def params(offset):
            backing = torch.arange(width + offset, dtype=torch.float32, device="mps") / width + 1
            shared = [torch.nn.Parameter(backing[:width]), torch.nn.Parameter(backing[offset:])]
            return shared + [torch.nn.Parameter(torch.ones(width, device="mps")) for _ in range(6)]

        for offset in (0, width // 2):
            with self.subTest(offset=offset):
                a, b = params(offset), params(offset)
                opt = adamw(a, lr=.1, weight_decay=.1)
                ref = torch.optim.AdamW(b, lr=.1, weight_decay=.1, fused=False, foreach=False)
                self.assertIs(opt.param_groups[0]["fused"], False)
                self.assertIs(opt.param_groups[0]["foreach"], False)
                for i, (p, q) in enumerate(zip(a, b)):
                    p.grad = torch.full_like(p, 1. if i == 0 else -3.)
                    q.grad = p.grad.clone()
                opt.step()
                ref.step()
                torch.testing.assert_close(a, b, atol=0, rtol=0)
        self.assertIs(adamw(params(width)).param_groups[0]["fused"], True)
        self.assertIs(adamw(params(0), fused=True).param_groups[0]["fused"], True)

    @requires_fused_m5
    def test_auto_fusion_checks_storage_again_on_rebind_and_restore(self):
        from forest_p.optim import adamw

        a = [torch.nn.Parameter(torch.ones(8192, device="mps")) for _ in range(8)]
        opt = adamw(a, lr=.1, weight_decay=.1)
        self.assertIs(opt.param_groups[0]["fused"], True)
        for p in a:
            p.grad = torch.ones_like(p)
        opt.step()

        saved = opt.state_dict()
        b = [torch.nn.Parameter(p.detach().clone()) for p in a]
        c = [torch.nn.Parameter(p.detach().clone()) for p in a]
        c[1].data = c[0].detach()
        resumed = adamw(c)
        resumed.load_state_dict(copy.deepcopy(saved))
        self.assertIs(resumed.param_groups[0]["fused"], False)
        self.assertIs(resumed.param_groups[0]["foreach"], False)

        ref = torch.optim.AdamW(b, fused=False)
        ref.load_state_dict(copy.deepcopy(saved))
        ref.param_groups[0]["fused"] = ref.param_groups[0]["foreach"] = False
        a[1].data = a[0].detach()
        b[1].data = b[0].detach()
        for i, (p, q, restored) in enumerate(zip(a, b, c)):
            p.grad = torch.full_like(p, 1. if i == 0 else -3.)
            q.grad = p.grad.clone()
            restored.grad = p.grad.clone()
        self.assertIs(opt.param_groups[0]["fused"], True)
        opt.step()
        ref.step()
        resumed.step()
        self.assertIs(opt.param_groups[0]["fused"], False)
        self.assertIs(opt.param_groups[0]["foreach"], False)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        torch.testing.assert_close(c, b, atol=0, rtol=0)
        for p, q in zip(a, b):
            for key in ("exp_avg", "exp_avg_sq", "step"):
                torch.testing.assert_close(opt.state[p][key], ref.state[q][key], atol=0, rtol=0)

    @requires_fused_m5
    def test_auto_fusion_rejects_writable_gradient_aliases(self):
        from forest_p.optim import adamw

        def params():
            values = [torch.nn.Parameter(torch.full((65_536,), .01, device="mps")) for _ in range(8)]
            for p in values:
                p.grad = torch.ones_like(p)
            values[1].grad = values[0].detach()
            return values

        a, b = params(), params()
        managed = adamw(a, lr=.15)
        reference = torch.optim.AdamW(b, lr=.15, fused=False, foreach=False)
        self.assertIs(managed.param_groups[0]["fused"], True)
        managed.step()
        reference.step()
        self.assertIs(managed.param_groups[0]["fused"], False)
        self.assertIs(managed.param_groups[0]["foreach"], False)
        torch.testing.assert_close(a, b, atol=0, rtol=0)

    @requires_fused_m5
    def test_auto_fusion_accepts_shared_read_only_and_disjoint_gradient_views(self):
        from forest_p.optim import adamw

        backing = torch.linspace(1, 2, 8192, device="mps")
        params = [torch.nn.Parameter(backing[:4096])]
        params.extend(torch.nn.Parameter(torch.ones_like(params[0])) for _ in range(7))
        shared_grad = backing[4096:]
        copies = [torch.nn.Parameter(p.detach().clone()) for p in params]
        managed = adamw(params)
        reference = torch.optim.AdamW(copies, fused=True)
        for p, q in zip(params, copies):
            p.grad = shared_grad
            q.grad = shared_grad.clone()
        managed.step()
        reference.step()
        self.assertIs(managed.param_groups[0]["fused"], True)
        torch.testing.assert_close(params, copies, atol=0, rtol=0)
        for p, q in zip(params, copies):
            torch.testing.assert_close(managed.state[p]["exp_avg"], reference.state[q]["exp_avg"], atol=0, rtol=0)

    @requires_fused_m5
    def test_auto_fusion_rejects_aliased_checkpoint_moments(self):
        from forest_p.optim import adamw

        a = [torch.nn.Parameter(torch.full((8192,), .01, device="mps")) for _ in range(8)]
        managed = adamw(a, lr=.15)
        for i, p in enumerate(a):
            p.grad = torch.full_like(p, -3.0 if i == 1 else 1.0)
        managed.step()
        self.assertIs(managed.param_groups[0]["fused"], True)
        b = [torch.nn.Parameter(p.detach().clone()) for p in a]
        reference = torch.optim.AdamW(b, fused=False, foreach=False)
        state = managed.state_dict()

        def shared_moments():
            saved = copy.deepcopy(state)
            saved["state"][1]["exp_avg"] = saved["state"][0]["exp_avg"].view_as(a[1])
            return saved

        reference.load_state_dict(shared_moments())
        reference.param_groups[0]["fused"] = reference.param_groups[0]["foreach"] = False
        managed.load_state_dict(shared_moments())
        self.assertIs(managed.param_groups[0]["fused"], False)
        self.assertIs(managed.param_groups[0]["foreach"], False)
        self.assertEqual(managed.state[a[0]]["exp_avg"].data_ptr(), managed.state[a[1]]["exp_avg"].data_ptr())

        for p, q in zip(a, b):
            q.grad = p.grad.clone()
        managed.step()
        reference.step()
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        for p, q in zip(a, b):
            for key in ("exp_avg", "exp_avg_sq", "step"):
                torch.testing.assert_close(managed.state[p][key], reference.state[q][key], atol=0, rtol=0)

    @requires_fused_m5
    def test_layout_fallback_before_updating_moments_or_step(self):
        from forest_p.optim import adamw

        for case in ("gradient", "closure", "pre_hook", "loaded_moment"):
            with self.subTest(case=case):
                a = [torch.nn.Parameter(torch.eye(8, device="mps")) for _ in range(8)]
                managed = adamw(a)
                for p in a:
                    p.grad = torch.ones_like(p)
                managed.step()
                self.assertIs(managed.param_groups[0]["fused"], True)
                b = [torch.nn.Parameter(p.detach().clone()) for p in a]
                saved = copy.deepcopy(managed.state_dict())
                if case == "loaded_moment":
                    saved["state"][0]["exp_avg"] = saved["state"][0]["exp_avg"].T
                managed.load_state_dict(copy.deepcopy(saved))
                raw = torch.optim.AdamW(b)
                raw.load_state_dict(saved)
                raw.param_groups[0]["fused"] = False
                for p, q in zip(a, b):
                    p.grad = torch.ones_like(p)
                    q.grad = p.grad.clone()
                gradient = torch.arange(64, dtype=torch.float32, device="mps").reshape(8, 8)
                b[0].grad = gradient if case == "loaded_moment" else gradient.T
                if case == "closure":
                    calls = []

                    def closure():
                        calls.append(True)
                        a[0].grad = gradient.T
                        return gradient

                    self.assertIs(managed.step(closure=closure), gradient)
                    self.assertEqual(calls, [True])
                elif case == "pre_hook":
                    def replace_gradient(opt, _args, _kwargs):
                        opt.param_groups[0]["params"][0].grad = gradient.T

                    managed.register_step_pre_hook(replace_gradient)
                    managed.step()
                else:
                    a[0].grad = b[0].grad
                    managed.step()
                raw.step()
                self.assertIsNone(managed.param_groups[0]["fused"])
                for p, q in zip(a, b):
                    torch.testing.assert_close(p, q, atol=0, rtol=0)
                    for key in ("exp_avg", "exp_avg_sq", "step"):
                        torch.testing.assert_close(managed.state[p][key], raw.state[q][key], atol=0, rtol=0)
                    self.assertEqual(managed.state[p]["step"].item(), 2)

    @requires_fused_m5
    def test_auto_fusion_falls_back_with_a_cpu_step_counter(self):
        from forest_p.optim import adamw

        params = [torch.nn.Parameter(torch.linspace(.1, .9, 256, device="mps")) for _ in range(8)]
        managed = adamw(params)
        for param in params:
            param.grad = torch.ones_like(param)
        managed.step()
        self.assertIs(managed.param_groups[0]["fused"], True)

        copies = [torch.nn.Parameter(param.detach().clone()) for param in params]
        reference = torch.optim.AdamW(copies)
        reference.load_state_dict(copy.deepcopy(managed.state_dict()))
        reference.param_groups[0]["fused"] = reference.param_groups[0]["foreach"] = False
        for optimizer, param in ((managed, params[3]), (reference, copies[3])):
            optimizer.state[param]["step"] = optimizer.state[param]["step"].cpu()

        for param, copy_param in zip(params, copies):
            param.grad = param.detach().sin()
            copy_param.grad = param.grad.clone()
        managed.step()
        reference.step()

        self.assertIsNone(managed.param_groups[0]["fused"])
        self.assertEqual(managed.state[params[3]]["step"].device.type, "cpu")
        torch.testing.assert_close(params, copies, rtol=0, atol=0)
        for param, copy_param in zip(params, copies):
            torch.testing.assert_close(managed.state[param], reference.state[copy_param], rtol=0, atol=0)
            self.assertEqual(managed.state[param]["step"].item(), 2)

    @requires_fused_m5
    def test_m5_selects_per_group_and_preserves_checkpoint(self):
        from forest_p.optim import adamw

        def params():
            return [torch.nn.Parameter(torch.linspace(0.1, 0.9, 256, device="mps")) for _ in range(28)]
        a = params()
        b = [torch.nn.Parameter(p.detach().clone()) for p in a]
        small = torch.nn.Parameter(torch.ones(256, device="mps"))
        fixed = [torch.nn.Parameter(p.detach().clone()) for p in a]
        opt = adamw([{"params": iter(a)}, {"params": [small]}, {"params": fixed, "foreach": False}], lr=0.01)
        wanted = opt.param_groups
        self.assertIs(wanted[0]["fused"], True)
        self.assertIsNone(wanted[1]["fused"])
        self.assertIsNone(wanted[2]["fused"])
        self.assertIs(wanted[2]["foreach"], False)
        ref = torch.optim.AdamW(b, lr=0.01, fused=True)
        for _ in range(4):
            for p, q in zip(a, b):
                p.grad = torch.sin(p.detach())
                q.grad = p.grad.clone()
            opt.step()
            ref.step()
        for p, q in zip(a, b):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
        self.assertEqual(len(opt.state), len(a))
        clone = [[torch.nn.Parameter(p.detach().clone()) for p in g["params"]] for g in wanted]
        # A plain PyTorch optimizer reads the factory checkpoint and continues exactly.
        resumed = torch.optim.AdamW([{"params": v} for v in clone])
        resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
        for p, q in zip(a, clone[0]):
            grad = torch.cos(p.detach())
            p.grad = grad
            q.grad = grad.clone()
        opt.step()
        resumed.step()
        for p, q in zip(a, clone[0]):
            torch.testing.assert_close(p, q, atol=0, rtol=0)
            for key in opt.state[p]:
                torch.testing.assert_close(opt.state[p][key], resumed.state[q][key], atol=0, rtol=0)
        # New groups retain native defaults.
        opt.add_param_group({"params": [torch.nn.Parameter(torch.zeros(2, device="mps"))]})
        self.assertIsNone(opt.param_groups[-1]["fused"])
        self.assertIsNone(opt.param_groups[-1]["foreach"])


if __name__ == "__main__":
    unittest.main()
