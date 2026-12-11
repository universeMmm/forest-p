"""Compiled feed-forward routing for ordinary PyTorch training loops."""

from collections import OrderedDict
from dataclasses import dataclass
from time import perf_counter
from weakref import finalize, ref

from torch import nn
from torch.nn.modules import module as torch_module

from . import _orchestration as policy
from ._mps_bf16_ffn import HIDDEN, METAL, NATIVE, SHAPE, _receipt, available
from ._optional import require_torch
from ._torch_ops import _uses_autograd_transforms


torch = require_torch()
FFN = "gelu_mlp"
_INITIAL_CAPTURE_RETRY_UPDATES = 2
_MAX_CAPTURE_RETRY_UPDATES = 32
_CAPTURE_RETRY_SECONDS = 1.0


def _has_hooks(module):
    return any((module._forward_hooks, module._forward_pre_hooks, module._backward_hooks,
                module._backward_pre_hooks))


class GELUMLP(nn.Sequential):
    """Preserve the existing Linear/GELU/Linear modules and their parameter keys."""

    def __init__(self, modules):
        super().__init__(modules)
        self.register_buffer("_route_token", None, persistent=False)

    @classmethod
    def from_layers(cls, up, activation, down):
        if not isinstance(up, nn.Linear) or not isinstance(activation, nn.GELU) or not isinstance(down, nn.Linear):
            raise TypeError("Expected Linear, GELU and Linear modules")
        return cls(OrderedDict((("0", up), ("1", activation), ("2", down))))

    @classmethod
    def from_sequential(cls, layers):
        if type(layers) is not nn.Sequential or len(layers) != 3 or _has_hooks(layers):
            raise ValueError("Expected a three-layer Sequential without container hooks")
        up, activation, down = layers
        if not isinstance(up, nn.Linear) or not isinstance(activation, nn.GELU) or not isinstance(down, nn.Linear):
            raise TypeError("Expected Linear, GELU and Linear modules")
        if hasattr(layers, "_route_token"):
            raise ValueError("The source Sequential already uses the reserved _route_token name.")
        if "forward" in layers.__dict__:
            raise ValueError("Cannot convert a Sequential with an instance-level forward override.")
        if any((layers._state_dict_pre_hooks, layers._state_dict_hooks,
                layers._load_state_dict_pre_hooks, layers._load_state_dict_post_hooks)):
            raise ValueError("Cannot convert a Sequential with checkpoint hooks.")
        replacement = cls(OrderedDict(layers._modules.items()))
        for name, parameter in layers._parameters.items():
            replacement.register_parameter(name, parameter)
        for name, buffer in layers._buffers.items():
            replacement.register_buffer(name, buffer, persistent=name not in layers._non_persistent_buffers_set)
        replacement.training = layers.training
        return replacement

    def _supported_layers(self):
        if len(self) != 3:
            return False
        up, activation, down = self
        return (type(up) is nn.Linear and type(activation) is nn.GELU and type(down) is nn.Linear
                and up.bias is None and down.bias is None and activation.approximate == "none"
                and up.weight.shape == (HIDDEN, SHAPE[-1]) and down.weight.shape == (SHAPE[-1], HIDDEN)
                and up.weight.dtype == down.weight.dtype == torch.float32
                and up.weight.requires_grad and down.weight.requires_grad
                and up.weight.is_contiguous() and down.weight.is_contiguous()
                and not any(_has_hooks(layer) or "forward" in layer.__dict__ for layer in self))

    def supports(self, x):
        return (x.device.type == "mps" and x.dtype == torch.bfloat16 and x.shape == SHAPE
                and torch.is_grad_enabled() and torch.is_autocast_enabled("mps")
                and torch.get_autocast_dtype("mps") == torch.bfloat16 and x.requires_grad and x.is_contiguous()
                and not any((torch_module._global_forward_hooks, torch_module._global_forward_pre_hooks,
                             torch_module._global_backward_hooks, torch_module._global_backward_pre_hooks))
                and self._supported_layers() and self[0].weight.device == self[2].weight.device == x.device)

    def forward(self, x):
        if self._route_token is not None and self.training and self.supports(x):
            return torch.ops.forest_p.mps_bf16_ffn_route.default(
                x, self[0].weight, self[2].weight, self._route_token)[0]
        return super().forward(x)


@dataclass
class _Pending:
    key: object
    state: object
    trial: object
    route: int
    started: float | None
    calls: int = 0
    invalid: bool = False
    updating: bool = False


@dataclass(frozen=True)
class _CaptureRetry:
    delay: int
    after_update: int
    after_time: float


def _describe(value):
    if isinstance(value, torch.Tensor):
        shape = () if value.is_nested else tuple(value.shape)
        strides = tuple(value.stride()) if value.layout == torch.strided and not value.is_nested else ()
        return (shape, strides, value.layout, value.dtype, value.device, value.requires_grad)
    if isinstance(value, (tuple, list)):
        return tuple(_describe(v) for v in value)
    if isinstance(value, dict):
        return tuple((k, _describe(v)) for k, v in value.items())
    if isinstance(value, (type(None), bool, int, float, str)):
        return (type(value), value)
    return type(value)


def _remove_hooks(handles):
    for handle in handles:
        handle.remove()


class CompiledTraining:
    """Call the compiled model and learn from ordinary optimizer updates."""

    def __init__(self, model, optimizer, *, backend="inductor"):
        self.model = model
        self._pending = None
        self._last_key = None
        self._optimizer_closure = False
        self._workloads = {}
        self._completed_updates = 0
        self._capture_retries = {}
        self._hooks = []
        self._hook_cleanup = None
        self._tokens = ()
        self.device = next((p.device for p in model.parameters()), torch.device("cpu"))
        available_device = self.device.type == "mps" and all(p.device == self.device for p in model.parameters())
        members = {id(p) for group in optimizer.param_groups for p in group["params"]}
        names = tuple((f"{name}." if name else "") + "_route_token"
                      for name, module in model.named_modules()
                      if isinstance(module, GELUMLP) and module._supported_layers()
                      and all(id(p) in members for p in module.parameters()))
        self.capability = "pytorch"
        if available_device and names and available():
            self.capability = "m5_bf16"
        self._plain = torch.compile(model, backend=backend)
        if self.capability == "m5_bf16":
            self._tokens = tuple(torch.tensor(branch, device="cpu", dtype=torch.int64)
                                 for branch in (NATIVE, METAL))

            def forward(route, *args, **kwargs):
                buffers = dict.fromkeys(names, route)
                return torch.func.functional_call(model, buffers, args, kwargs)

            self._bound = torch.compile(forward, fullgraph=True, backend=backend)
            self._register_hooks(optimizer)

    def _register_hooks(self, optimizer):
        owner = ref(self)

        def before(*args):
            current = owner()
            if current is not None:
                current._before_update(*args)

        def after(*args):
            current = owner()
            if current is not None:
                current._after_update(*args)

        self._hooks = [optimizer.register_step_pre_hook(before), optimizer.register_step_post_hook(after)]
        self._hook_cleanup = finalize(self, _remove_hooks, tuple(self._hooks))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self._hook_cleanup is not None:
            self._hook_cleanup()
        self._hooks.clear()
        self._pending = None
        self._capture_retries.clear()
        self._tokens = ()

    def __call__(self, *args, **kwargs):
        transforming = bool(self._tokens) and _uses_autograd_transforms()
        if (transforming or not self._tokens or not self.model.training or not torch.is_grad_enabled()
                or self._optimizer_closure or not torch.is_autocast_enabled("mps")
                or torch.get_autocast_dtype("mps") != torch.bfloat16):
            if self._pending is not None and self._pending.started is not None:
                self._pending.invalid = True
            if transforming:
                # Native eager execution preserves dual tensors and torch.func rules.
                return self.model(*args, **kwargs)
            return self._plain(*args, **kwargs)
        key = (_describe(args), _describe(kwargs))
        retry = self._capture_retries.get(key)
        defer_capture = (retry is not None and self._completed_updates < retry.after_update
                         and perf_counter() < retry.after_time)
        visit = self._pending
        if visit is None or visit.updating:
            state = self._workloads.setdefault(key, policy._Workload())
            trial = state.next_trial() if retry is None and state.steps >= 2 else None
            route = NATIVE if FFN in policy._native_choices(state.selected, trial) else METAL
            started = None
            if trial is not None and trial.timed:
                torch.mps.synchronize()
                started = perf_counter()
            visit = self._pending = _Pending(key, state, trial, route, started)
        elif visit.key != key:
            visit.invalid = True
        if defer_capture:
            visit.invalid = True
            return self._plain(*args, **kwargs)
        receipts = []
        context = _receipt.set(receipts)
        try:
            value = self._bound(self._tokens[visit.route], *args, **kwargs)
        except BaseException as error:
            if (receipts or not isinstance(error, torch._dynamo.exc.Unsupported)
                    or not error.real_stack):
                self._pending = None
                raise
            # A graph break during capture can run through the ordinary compiler.
            # Discard timing for the entire update if any forward used this path.
            visit.invalid = True
            failed_workload = self._workloads.get(key)
            if failed_workload is not None:
                # A recovered graph can have different costs for the same input signature.
                failed_workload.trial = None
            delay = (_INITIAL_CAPTURE_RETRY_UPDATES if retry is None
                     else min(2 * retry.delay, _MAX_CAPTURE_RETRY_UPDATES))
            self._capture_retries[key] = _CaptureRetry(
                delay, self._completed_updates + delay, perf_counter() + _CAPTURE_RETRY_SECONDS)
        else:
            if retry is not None:
                self._capture_retries.pop(key, None)
            visit.calls += len(receipts)
            visit.invalid |= any(route != visit.route for route in receipts)
            return value
        finally:
            _receipt.reset(context)
        return self._plain(*args, **kwargs)

    def _before_update(self, optimizer, args, kwargs):
        self._optimizer_closure = (kwargs.get("closure") is not None or (len(args) > 1 and callable(args[1])))
        if self._pending is not None:
            self._pending.invalid |= self._pending.updating or self._optimizer_closure
            self._pending.updating = True

    def _after_update(self, optimizer, args, kwargs):
        self._optimizer_closure = False
        self._completed_updates += 1
        visit, self._pending = self._pending, None
        if visit is None or visit.invalid or not visit.updating or not visit.calls:
            self._last_key = None
            return
        frame = policy._Step(self.device)
        frame.calls[FFN] = {(SHAPE, torch.bfloat16): visit.calls}
        elapsed = None
        if visit.started is not None:
            torch.mps.synchronize()
            elapsed = perf_counter() - visit.started
        visit.state.commit(frame, visit.trial, elapsed)
        visit.state.observe_boundary(self.device, continuous=visit.key == self._last_key)
        self._last_key = visit.key

    def training_report(self):
        return {"capability": self.capability, "workloads": [s.report(str(k)) for k, s in self._workloads.items() if s.steps]}


def compile_training(model, optimizer, *, backend="inductor"):
    """Preserve the model, optimizer, parameter ownership and caller training loop."""
    return CompiledTraining(model, optimizer, backend=backend)
