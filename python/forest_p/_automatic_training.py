"""Associate ordinary optimizer updates with forest-p operator choices."""

import asyncio
from contextvars import ContextVar
from dataclasses import dataclass
from math import isfinite
import os
from statistics import median
from threading import Lock, get_ident
from time import perf_counter
from weakref import WeakKeyDictionary, WeakSet, ref

from . import _drift
from . import _orchestration as policy


_window = ContextVar("forest_p_optimizer_window", default=None)
_states = WeakKeyDictionary()
_cpu_optimizers = WeakSet()
_lock = Lock()
_hooks = None
# The fixed-dispatch control is set before import in isolated benchmark processes.
static_dispatch = os.environ.get("FOREST_P_STATIC_DISPATCH") == "1"

# Limits count visits to the receiver's exact shape, including when GPU
# timestamps are unavailable or interleaving prevents contiguous drift windows.
_RARE_VISITS = 32
_BORROWED_VISITS = 64
_HOLD_VISITS = (_RARE_VISITS + _BORROWED_VISITS) // 2
_HOT_STREAK = 3
_EVIDENCE_AGE = 128  # optimizer updates, including other sequence lengths


def _execution():
    try:
        task = asyncio.current_task()
    except RuntimeError:
        task = None
    return get_ident(), None if task is None else id(task)


def _family(calls, device):
    """Only compare complete, eligible [batch, sequence, feature] operator mixes."""
    shape_key = []
    batch_length = None
    for name, signatures in calls.items():
        for signature, count in signatures.items():
            if len(signature) != 3:  # Explicit steps and compiled graphs stay exact.
                return None
            shape, dtype, context = signature
            if name == "packed_causal_attention" and len(shape) == 5 and device.type == "mps":
                batch, length, packed, heads, head_dim = shape
                if packed != 3:
                    return None
                from . import _mps_attention
                tile_fn = getattr(_mps_attention, "_short_tile", None)
                tile = tile_fn(length) if tile_fn is not None else None
                # New short shapes reach _route only with the corresponding
                # specialized forward/backward available. Generic and legacy
                # fallback-capable shapes remain isolated by length.
                branch = ("short", tile) if tile == 16 else ("exact", length)
                shape_key.append((name, batch, heads, head_dim, dtype, context, count, branch))
                if batch_length is not None and batch_length != (batch, length):
                    return None
                batch_length = (batch, length)
                continue
            if len(shape) != 3:
                return None
            batch, length, width = shape
            if batch_length is not None and batch_length != (batch, length):
                return None
            batch_length = (batch, length)
            specialized = False
            if device.type == "mps" and width == 256:
                if name == "gelu_mlp":
                    from ._mps_mlp import _tiny, _tiny_backward, _tiny_down
                    rows = batch * length
                    specialized = (_tiny(width, rows), _tiny_backward(width, rows), _tiny_down(width, rows))
                else:
                    specialized = batch * length >= 128
            shape_key.append((name, batch, width, dtype, context, count, specialized))
    return length, tuple(shape_key)


@dataclass
class _Evidence:
    epoch: int
    step: int
    fused: bool
    other_routes: dict
    pairs: int
    median_ratio: float
    hold_only: bool
    marginal: bool = False


class _AutomaticWorkload(policy._Workload):
    def __init__(self):
        super().__init__()
        self.family = None
        self.length = 0
        self.streak = 0
        self.waiting = set()
        self.borrowed = set()
        self.evidence = {}
        self.exercised = set()
        self.changed_operators = set()
        self.eager_sequence = False
        self.upcoming_trial = None
        self.upcoming_native = frozenset()
        self.incumbent_control = None

    def invalidate_monitor(self):
        self.incumbent_control = None
        super().invalidate_monitor()

    def observe_trial(self, trial, seconds, epoch):
        # Allow a different operator at this exact workload to use the last
        # real wall-clock measurement of the all-incumbent configuration.
        # Save the prior at the first warmed visit, before replacing it.
        if trial.screen_events is not None and trial.position == 2:
            control = self.incumbent_control
            if control is not None and control["operator"] != trial.operator:
                trial.shared_control = control
        if trial.shared_control is not None and epoch - trial.shared_control["epoch"] > _RARE_VISITS:
            trial.shared_control = None
        if (seconds is not None and isfinite(seconds) and seconds > 0
                and not policy._CHALLENGER[trial.position]):
            self.incumbent_control = dict(operator=trial.operator, epoch=epoch, incumbent_ms=1000 * seconds)

    def on_call_change(self, frame, trial, seconds):
        # Gradients, weight ownership or call counts changed at this shape.
        # Keep the incumbent while measuring the new workload from scratch.
        self.trial = None
        self.revisit.clear()
        self.drift_due.clear()
        self.changed_operators = set(frame.calls)
        for name in frame.calls:
            self.due[name] = self.steps
        if trial is not None:
            if policy._CHALLENGER[trial.position] and trial.operator in frame.calls:
                self.challenger_steps += 1
            if seconds is not None:
                self.measured_steps += 1
        return None

    def prepare_next_visit(self):
        # Between visits to this exact shape its choices and trial position
        # stay fixed, even when another length runs on the same optimizer.
        self.upcoming_trial = self.next_trial()
        trial = self.upcoming_trial
        if trial is not None and trial.position == 0 and trial.operator in self.changed_operators:
            trial.reason = "structure"
        if self.eager_sequence and trial is not None and trial.position == 0:
            if trial.reason in ("initial", "neighbor_check"):
                trial.screen_events = []
            elif trial.reason == "periodic" and trial.operator in self.exercised:
                trial.position = 2  # Both routes already ran on this exact call signature.
        self.upcoming_native = policy._native_choices(self.selected, self.upcoming_trial)

    def nearby(self, other):
        return (other is not self and other.family == self.family
                and max(self.length, other.length) <= 2 * min(self.length, other.length))

    def other_routes(self, name):
        return {op: route for op, route in self.selected.items() if op != name}

    def learn_evidence(self, decision, epoch, trial):
        name = decision["operator"]
        self.waiting.discard(name)
        self.borrowed.discard(name)
        self.evidence.pop(name, None)
        ratios = decision["challenger_over_incumbent"]
        if not trial.same_workload or len(ratios) != len(decision["pairs"]):
            return
        # First-use timings alone cannot teach a different shape a new choice.
        # A warmed opposite-order confirmation may support a bounded hold.
        screened = decision["stop_reason"] == "confirmed_slow_first_use"
        if len(ratios) < 2 and not screened:
            return
        typical = median(ratios)
        strong = decision["previous"] != decision["selected"] or trial.clear_loss()
        # A consistent but smaller loss can postpone another shape's identical
        # choice. It cannot change a route, nor renew an existing deferral.
        hold = min(ratios) >= 1 and typical >= 1 / policy._SWITCH_RATIO
        # When both timed orders are within the switch margin or favor the
        # incumbent, a net local loss can justify a shorter hold on sparse kin.
        marginal = (min(ratios) >= policy._SWITCH_RATIO and typical >= 1 + (1 - policy._SWITCH_RATIO) / 2
                    and trial.elapsed_ratio() > 1)
        if strong or hold or screened or marginal:
            self.evidence[name] = _Evidence(epoch, self.steps, self.selected[name],
                                            self.other_routes(name), len(ratios), typical, not strong,
                                            marginal and not (strong or hold or screened))

    def inherit(self, name, source, evidence):
        chosen = evidence.fused
        lease = _HOLD_VISITS if evidence.hold_only else _BORROWED_VISITS
        if evidence.marginal:
            lease = _RARE_VISITS
        previous = self.selected[name]
        if previous != chosen:
            self.invalidate_monitor()
        self.selected[name] = chosen
        self.borrowed.add(name)
        self.waiting.remove(name)
        self.due[name] = self.steps + lease
        self.decisions.append(dict(step=self.steps, operator=name, previous=policy._label(previous),
                                   selected=policy._label(chosen), reason="neighbor", stop_reason="borrowed",
                                   pairs=[], valid_pairs=0, challenger_over_incumbent=[], confirmation_pairs=None,
                                   source_length=source.length, source_step=evidence.step,
                                   source_valid_pairs=evidence.pairs, hold_only=evidence.hold_only,
                                   marginal=evidence.marginal,
                                   source_challenger_over_incumbent=evidence.median_ratio,
                                   revisit_after_steps=lease, monitored_revisit_after_steps=lease))


class _OptimizerState:
    def __init__(self, device, optimizer):
        self.device = device
        self.weights = {id(p) for group in optimizer.param_groups for p in group["params"]}
        self.workloads = {}
        self.epoch = 0

    def get_workload(self, key):
        workload = self.workloads.get(key)
        if workload is None:
            if len(self.workloads) >= 64:
                self.workloads.pop(next(iter(self.workloads)))
            workload = self.workloads[key] = _AutomaticWorkload()
        return workload

    def adapt_sequence(self, workload, trial, changed, continuous):
        if changed:
            first = workload.steps == 1
            workload.evidence.clear()
            workload.exercised.clear()
            workload.eager_sequence = any(len(sig) == 3 for calls in workload.last_calls.values() for sig in calls)
            # After a structural change (including gradients or call counts)
            # reopen local verification, even when an old lease has time left.
            for name in workload.waiting | workload.borrowed:
                workload.due[name] = workload.steps
            workload.waiting.clear()
            description = _family(workload.last_calls, self.device)
            workload.family = None
            if description is not None:
                workload.length, workload.family = description
                if first and any(workload.nearby(peer) for peer in self.workloads.values()):
                    # The first representative in a neighborhood explores as usual.
                    # Let rarer arrivals use real evidence from that exploration.
                    workload.waiting.update(workload.selected)
                    for name in workload.waiting:
                        workload.due[name] = _RARE_VISITS
        if trial is not None and workload.decisions and workload.decisions[-1]["step"] == workload.steps:
            workload.changed_operators.discard(trial.operator)
            if trial.same_workload:
                workload.exercised.add(trial.operator)
            if workload.family is None:
                workload.borrowed.discard(trial.operator)
            else:
                workload.learn_evidence(workload.decisions[-1], self.epoch, trial)
        if workload.family is None:
            return
        workload.streak = workload.streak + 1 if continuous else 1
        if workload.streak == _HOT_STREAK or workload.drift_due:
            for name in workload.waiting | workload.borrowed:
                workload.due[name] = workload.steps
            workload.waiting.clear()
        if not workload.waiting or workload.trial is not None:
            return
        # Search only while gathering first evidence on a secondary length.
        # An inherited route never serves as another length's evidence.
        for name in workload.selected:
            if name not in workload.waiting:
                continue
            if workload.steps >= workload.due[name]:
                workload.waiting.remove(name)
                continue
            candidates = []
            for peer in self.workloads.values():
                evidence = peer.evidence.get(name)
                if evidence is None or not workload.nearby(peer) or name in peer.drift_due:
                    continue
                if (self.epoch - evidence.epoch <= _EVIDENCE_AGE and peer.selected[name] == evidence.fused
                        and evidence.other_routes == peer.other_routes(name) == workload.other_routes(name)):
                    candidates.append((peer, evidence))
            if candidates and all(e.fused == candidates[0][1].fused for _, e in candidates):
                source, evidence = min(candidates, key=lambda p: (p[1].hold_only, p[1].marginal,
                                       abs(workload.length - p[0].length), -p[1].epoch))
                if not evidence.hold_only or evidence.fused == workload.selected[name]:
                    workload.inherit(name, source, evidence)


def _screen_marker(device):
    try:
        return _drift._record(device)
    except (AttributeError, NotImplementedError, RuntimeError, TypeError, ValueError):
        return None


class _Window:
    def __init__(self, optimizer, state, previous_shape, owner):
        self.optimizer = ref(optimizer)
        self.state = state
        self.epoch = state.epoch
        self.owner = owner
        self.previous_shape = previous_shape
        self.expected = previous_shape
        self.first = None
        self.frame = policy._Step(state.device)
        self.prepare(state.workloads.get(previous_shape))
        self.started = None
        self.screen_start = None
        self.compiled = False
        self.invalid = False
        self.recheck = False
        self.updating = False

    def prepare(self, workload):
        self.trial = workload.upcoming_trial if workload is not None else None
        self.frame.native = workload.upcoming_native if workload is not None else frozenset()
        self.timed = self.trial is not None and self.trial.timed

    def start(self):
        policy._synchronize(self.state.device)
        self.started = perf_counter()


def _device(optimizer):
    devices = {p.device for group in optimizer.param_groups for p in group["params"]}
    if len(devices) == 1:
        return devices.pop()
    return None


def _before_update(optimizer, args, kwargs):
    window = _window.get()
    if window is not None:
        if window.owner != _execution():
            _window.set(None)
            return
        # A second pre-hook without the expected post-hook follows a failed update.
        if (window.updating or window.optimizer() is not optimizer
                or kwargs.get("closure") is not None
                or (len(args) > 1 and callable(args[1]))):
            window.invalid = True
        window.updating = True


def _after_update(optimizer, args, kwargs):
    window = _window.get()
    _window.set(None)
    if window is not None:
        window.frame.open = False
    if policy._active.get() is not None:
        return
    owner = _execution() if window is not None else None
    match = (window is not None and window.optimizer() is optimizer
             and window.owner == owner and window.updating and not window.invalid)
    with _lock:
        if optimizer in _cpu_optimizers:
            first = next((p for group in optimizer.param_groups for p in group["params"]), None)
            if first is None or first.device.type == "cpu":
                return
            _cpu_optimizers.discard(optimizer)
        state = _states.get(optimizer)
        if window is not None and window.optimizer() is optimizer and window.recheck:
            device = _device(optimizer)
            if state is not None and state.device == device:
                state.weights = {id(p) for group in optimizer.param_groups for p in group["params"]}
            else:
                _states.pop(optimizer, None)
                state = None
        if state is None:
            device = _device(optimizer)
            if device is None or device.type not in {"mps", "cuda"}:
                if device is not None and device.type == "cpu":
                    _cpu_optimizers.add(optimizer)
                return
            state = _OptimizerState(device, optimizer)
            _states[optimizer] = state
        match = match and window.epoch == state.epoch
        state.epoch += 1
        epoch = state.epoch
        if match and not window.frame.calls and window.trial is None and not window.invalid:
            window.frame.open = True
            window.updating = False
            window.epoch = epoch
            window.previous_shape = None
            _window.set(window)
            return
    commit = match and window.frame.calls and (not window.timed or window.started is not None)
    seconds = None
    if commit and window.screen_start is not None and not window.compiled:
        end = _screen_marker(state.device)
        if end is not None:
            window.frame.screen_interval = (window.screen_start, end)
    if commit and window.timed:
        policy._synchronize(state.device)
        seconds = perf_counter() - window.started
    with _lock:
        if commit and state.epoch == epoch:
            trial = window.trial if window.expected == window.first else None
            workload = state.get_workload(window.first)
            previous_calls = workload.last_calls
            if trial is not None and workload.eager_sequence and not window.compiled:
                workload.observe_trial(trial, seconds, epoch)
            workload.commit(window.frame, trial, seconds if trial is not None else None)
            continuous = window.previous_shape == window.first
            state.adapt_sequence(workload, trial, previous_calls is not workload.last_calls, continuous)
            workload.observe_boundary(state.device, continuous=continuous)
            if workload.drift_due:
                workload.incumbent_control = None
            workload.prepare_next_visit()
        following = _Window(optimizer, state, window.first if match else None,
                            owner if owner is not None else _execution())
    # A full graph cannot execute a Python wall-clock read at its first kernel.
    # For compiled trials the boundary is the preceding optimizer completion.
    if following.timed and match and window.compiled:
        following.start()
    _window.set(following)


def register_optimizer_hooks():
    global _hooks
    if not static_dispatch and _hooks is None:
        from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook

        _hooks = (register_optimizer_step_pre_hook(_before_update),
                  register_optimizer_step_post_hook(_after_update))


def training_report(optimizer):
    """Return a snapshot for one optimizer, including completed training intervals."""
    with _lock:
        state = _states.get(optimizer)
        device = _device(optimizer) if state is None else state.device
        workloads = [] if state is None else [
            workload.report(f"{name} {shape} {dtype}") for (name, shape, dtype), workload in state.workloads.items()
            if workload.steps
        ]
        return dict(device=str(device) if device is not None else None, workloads=workloads)


def automatic_preference(name, tensor, parameter, compiled, inputs=()):
    window = _window.get()
    if window is None or window.updating or window.invalid:
        return True
    if not window.frame.open:
        return True
    if compiled and window.owner[1] is not None:
        return True
    if not compiled and ((window.owner[1] is not None and window.owner != _execution())
                         or window.owner[0] != get_ident()):
        return True
    if (window.state.device != tensor.device or
            parameter is not None and id(parameter) not in window.state.weights):
        window.invalid = True
        window.recheck = True
        return True
    shape = tensor.shape
    dtype = tensor.dtype
    first_call = window.first is None
    if first_call:
        window.first = (name, tuple(shape), str(dtype))
        if not compiled and window.expected != window.first:
            window.expected = window.first
            window.prepare(window.state.workloads.get(window.first))
    if compiled:
        window.compiled = True
    else:
        if window.timed and window.started is None:
            window.start()
        if (first_call and window.trial is not None and window.trial.position < 2
                and window.trial.screen_events is not None):
            window.screen_start = _screen_marker(window.state.device)
    if not compiled and len(shape) == 3 and name in ("gelu_mlp", "residual_rms_norm"):
        # Keep identities of weights, never of per-step activations. The mask
        # distinguishes e.g. down-projection-only from full MLP backward.
        if len(inputs) == 2:
            left, right = inputs
            if name == "gelu_mlp":
                context = (id(parameter), tensor.requires_grad, id(left), left.dtype, left.requires_grad,
                           id(right), right.dtype, right.requires_grad)
            else:
                context = (id(parameter), tensor.requires_grad, left.requires_grad,
                           id(right), right.dtype, right.requires_grad)
        else:
            weights = inputs if name == "gelu_mlp" else inputs[1:]
            context = (id(parameter), tensor.requires_grad, tuple((id(p), p.dtype) for p in weights),
                       tuple(t.requires_grad for t in inputs))
        signature = (shape, dtype, context)
    elif not compiled and name == "rms_norm" and len(shape) == 3:
        # Track the scale identity, not the per-update activation tensor.
        signature = (shape, dtype, (id(parameter), tensor.requires_grad, inputs[0].requires_grad))
    elif not compiled and name == "packed_causal_attention" and len(shape) == 5:
        signature = (shape, dtype, tensor.requires_grad)
    else:
        signature = (shape, dtype)
    calls = window.frame.calls
    counts = calls.setdefault(name, {})
    counts[signature] = counts.get(signature, 0) + 1
    return window.expected != window.first or name not in window.frame.native


def interrupt_evaluation(compiled):
    window = _window.get()
    if window is not None and (compiled or window.owner == _execution()):
        window.previous_shape = None
        if window.started is not None or window.frame.calls:
            window.invalid = True


def _after_fork():
    global _states, _lock, _cpu_optimizers
    _states = WeakKeyDictionary()
    _cpu_optimizers = WeakSet()
    _lock = Lock()
    _window.set(None)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)
