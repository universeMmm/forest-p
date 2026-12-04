"""Associate successful training updates with forest-p operator choices."""

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from math import isfinite
import os
from statistics import median
from threading import Lock, get_ident
from time import perf_counter
from types import SimpleNamespace
from weakref import WeakKeyDictionary, WeakSet, ref

from . import _drift
from . import _orchestration as policy


_window = ContextVar("forest_p_optimizer_window", default=None)
_collective_window = ContextVar("forest_p_collective_window", default=None)
_collective_optimizer = ContextVar("forest_p_collective_optimizer", default=None)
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
_COLLECTIVE_PROBE_IDLE = 12
_COLLECTIVE_LOSS_HOLD = 24
_COLLECTIVE_LAYOUT_VISITS = 3
_D16_OPERATOR = "packed_causal_attention"
_MICROBATCH_LOSS_RATIO = 1.10
_MICROBATCH_LOSS_MS = 1.0


def _execution():
    try:
        task = asyncio.current_task()
    except RuntimeError:
        task = None
    return get_ident(), None if task is None else id(task)


def _owned_collective():
    window = _collective_window.get()
    if window is not None and window.frame.open and window.owner == _execution():
        return window
    return None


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
        self.microbatch_probe = None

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
        self.microbatch_probe = None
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

    def prepare_next_visit(self, *, screen=True):
        # Between visits to this exact shape its choices and trial position
        # stay fixed, even when another length runs on the same optimizer.
        self.upcoming_trial = self.next_trial()
        trial = self.upcoming_trial
        if trial is not None and trial.position == 0 and trial.operator in self.changed_operators:
            trial.reason = "structure"
        if self.eager_sequence and trial is not None and trial.position == 0:
            if screen and trial.reason in ("initial", "neighbor_check"):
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


class _RoutingState:
    def __init__(self, device, parameter_ids):
        self.device = device
        self.weights = set(parameter_ids)
        self.workloads = {}
        self.epoch = 0

    def get_workload(self, key):
        workload = self.workloads.get(key)
        if workload is None:
            if len(self.workloads) >= 64:
                self.workloads.pop(next(iter(self.workloads)))
            workload = self.workloads[key] = _AutomaticWorkload()
        return workload

    def adapt_sequence(self, workload, trial, changed, continuous, *, borrow=True):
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
                if borrow and first and any(workload.nearby(peer) for peer in self.workloads.values()):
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
        if workload.family is None or not borrow:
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


class _OptimizerState(_RoutingState):
    def __init__(self, device, optimizer):
        super().__init__(device, (id(p) for group in optimizer.param_groups for p in group["params"]))


class _CollectiveState(_RoutingState):
    def __init__(self, device, parameter_ids):
        super().__init__(device, parameter_ids)
        self.probe = None
        self.recent_loss = None
        self.deferred = {"active_comparison": 0, "recent_loss": 0}

    def loss_profile(self, key, workload, trial):
        calls = workload.last_calls
        if len(calls) != 1 or trial.operator not in calls:
            return None
        signatures = calls[trial.operator]
        # A proven loss can postpone a duplicate comparison on a nearby shard.
        # It never selects a different implementation for that shard.
        operator_shapes = {}
        for (shape, *signature), count in signatures.items():
            # The M5 D16 kernel uses the same specialization across batch widths.
            if (self.device.type == "mps" and trial.operator == "packed_causal_attention"
                    and len(shape) == 5 and shape[-1] == 16):
                shape = shape[1:]
            operator_shape = (shape, *signature)
            operator_shapes[operator_shape] = operator_shapes.get(operator_shape, 0) + count
        length, _, cap, _ = key[0]
        return trial.operator, length, cap, operator_shapes

    def defer_probe(self, key, workload, trial):
        probe = self.probe
        if probe is not None and probe[0] != key and self.epoch < probe[1]:
            return "active_comparison"
        loss = self.recent_loss
        if (loss is not None and self.epoch < loss[2] and trial.position == 0 and trial.incumbent
                and trial.reason == "initial" and abs(key[0][1] - loss[1]) <= key[0][2]
                and loss[0] == self.loss_profile(key, workload, trial)):
            return "recent_loss"
        return None

    def record_probe(self, window, workload, trial):
        if window.deferred is not None:
            self.deferred[window.deferred] += 1
        if trial is None:
            return
        key = window.first
        if workload.trial is trial:
            workload.probe_epoch = self.epoch
            self.probe = (key, self.epoch + _COLLECTIVE_PROBE_IDLE)
            return
        if self.probe is not None and self.probe[0] == key:
            self.probe = None
        if not workload.decisions or not trial.incumbent:
            return
        decision = workload.decisions[-1]
        if (decision["step"] == workload.steps and decision["selected"] == "fused"
                and decision["total_challenger_over_incumbent"] is not None
                and decision["total_challenger_over_incumbent"] >= 1.10
                and (trial.clear_loss() or decision["stop_reason"] == "confirmed_slow_first_use")):
            profile = self.loss_profile(key, workload, trial)
            if profile is not None:
                self.recent_loss = (profile, key[0][1], self.epoch + _COLLECTIVE_LOSS_HOLD)


def _screen_marker(device):
    try:
        return _drift._record(device)
    except (AttributeError, NotImplementedError, RuntimeError, TypeError, ValueError):
        return None


class _MicrobatchScreen:
    """Observe two real callbacks without timing a whole challenger shard."""

    def __init__(self, device, signature, previous):
        self.device = device
        self.signature = signature
        self.previous = previous
        self.challenger_index = int(previous is not None)
        self.executed = False
        self.cancelled = False
        self.active = None
        self.intervals = []
        self.observation = None

    def begin(self, index):
        start = _screen_marker(self.device)
        self.active = (index, start, [])

    def prefer_fused(self, name, signature):
        if self.active is None or self.cancelled:
            return None
        index, start, calls = self.active
        if name != _D16_OPERATOR or signature != self.signature:
            self.cancelled = True
            return None
        calls.append(signature)
        if start is not None and index == self.challenger_index:
            self.executed = True
            return False
        return True

    def finish(self):
        index, start, calls = self.active
        self.active = None
        end = _screen_marker(self.device) if start is not None else None
        self.intervals.append((index, start, end, calls))

    def read(self):
        if self.cancelled or not self.executed or len(self.intervals) != 2:
            return
        first, second = self.intervals
        if [first[0], second[0]] != [0, 1] or not first[3] or first[3] != second[3]:
            return
        timings = []
        try:
            for _, start, end, _ in self.intervals:
                if start is None or end is None or not start.query() or not end.query():
                    return
                timings.append(start.elapsed_time(end))
        except (AttributeError, NotImplementedError, RuntimeError, TypeError, ValueError):
            return
        if not all(isfinite(ms) and ms > 0 for ms in timings):
            return
        challenger = timings[self.challenger_index]
        incumbent = timings[1 - self.challenger_index]
        self.observation = (len(first[3]), incumbent, challenger)

    @staticmethod
    def clear_loss(observation):
        if observation is None:
            return False
        _, incumbent, challenger = observation
        return (challenger / incumbent >= _MICROBATCH_LOSS_RATIO and challenger - incumbent >= _MICROBATCH_LOSS_MS)


class _Window:
    def __init__(self, optimizer, state, previous_shape, owner, *, partition=None, allow_probe=True):
        self.optimizer = ref(optimizer) if optimizer is not None else None
        self.state = state
        self.partition = partition
        self.allow_probe = allow_probe
        self.epoch = state.epoch
        self.owner = owner
        self.previous_shape = previous_shape
        self.expected = previous_shape
        self.first = None
        self.frame = policy._Step(state.device)
        self.microbatch = None
        self.prepare(state.workloads.get(previous_shape))
        self.started = None
        self.screen_start = None
        self.compiled = False
        self.invalid = False
        self.recheck = False
        self.updating = False

    def prepare(self, workload):
        if self.microbatch is not None:
            # The first actual call differs from the predicted workload. Keep
            # incumbent dispatch throughout this step and discard split evidence.
            self.microbatch.cancelled = True
            self.trial = None
            self.deferred = None
            self.timed = False
            self.frame.native = policy._native_choices(workload.selected, None) if workload is not None else frozenset()
            return
        self.trial = workload.upcoming_trial if workload is not None else None
        self.frame.native = workload.upcoming_native if workload is not None else frozenset()
        self.deferred = None
        if self.partition is not None and self.trial is not None:
            if self.allow_probe:
                last_measurement = getattr(workload, "probe_epoch", None)
                if (self.trial.position and last_measurement is not None
                        and self.state.epoch - last_measurement >= _COLLECTIVE_PROBE_IDLE):
                    self.trial = policy._Trial(self.trial.operator, self.trial.incumbent, self.trial.reason)
                    self.frame.native = policy._native_choices(workload.selected, self.trial)
                self.deferred = self.state.defer_probe(self.expected, workload, self.trial)
            if not self.allow_probe or self.deferred is not None:
                self.trial = None
                self.frame.native = policy._native_choices(workload.selected, None)
        self.timed = self.trial is not None and self.trial.timed

    def start(self):
        policy._synchronize(self.state.device)
        self.started = perf_counter()

    def microbatch_screen(self, full_batches):
        trial = self.trial
        if (full_batches < 2 or trial is None or self.state.device.type != "mps"
                or trial.operator != _D16_OPERATOR or not trial.incumbent or trial.reason != "initial"
                or trial.position != 0):
            return None
        partition, name, shape, dtype = self.expected
        length, _, width, _ = partition
        if (name != _D16_OPERATOR or length not in (32, 48, 64) or dtype != "torch.float32"
                or shape != (width, length, 3, 4, 16)):
            return None
        workload = self.state.workloads[self.expected]
        calls = workload.last_calls
        if calls.keys() != {_D16_OPERATOR}:
            return None
        signature = next((item for item in calls[name] if len(item) == 3 and item[0] == shape
                          and str(item[1]) == dtype and item[2] is True), None)
        if signature is None:
            return None
        previous = None
        if workload.microbatch_probe is not None and workload.microbatch_probe[0] is trial:
            previous = workload.microbatch_probe[1]
            if previous is None:
                return None
            if self.state.epoch - workload.probe_epoch >= _COLLECTIVE_PROBE_IDLE:
                previous = None
        self.microbatch = _MicrobatchScreen(self.state.device, signature, previous)
        self.frame.native = policy._native_choices(workload.selected, None)
        return self.microbatch

    def challenged(self):
        if self.microbatch is not None:
            return self.microbatch.executed
        trial = self.trial
        return (not self.invalid and trial is not None and policy._CHALLENGER[trial.position]
                and trial.operator in self.frame.calls)


def _commit_microbatch_screen(window, workload, trial, unchanged):
    screen = window.microbatch
    if screen.executed:
        workload.challenger_steps += 1
    if trial is None or not unchanged:
        return None
    observation = screen.observation
    if observation is not None:
        workload.measured_steps += 1
    workload.microbatch_probe = (trial, None)
    workload.trial = trial
    if not screen.clear_loss(observation):
        return trial
    previous = screen.previous
    if previous is None:
        workload.microbatch_probe = (trial, observation)
        return trial
    if previous[0] != observation[0]:
        return trial
    # This evidence covers the measured callback only. It can keep the
    # incumbent for this exact layout, but cannot teach another layout a route.
    delay = policy._REVISIT
    workload.trial = workload.microbatch_probe = None
    workload.revisit[trial.operator] = delay
    workload.due[trial.operator] = workload.steps + delay
    workload.decisions.append(dict(step=workload.steps, operator=trial.operator, previous="fused", selected="fused",
                                   reason=trial.reason, stop_reason="microbatch_early_loss", pairs=[], valid_pairs=0,
                                   challenger_over_incumbent=[], total_challenger_over_incumbent=None,
                                   first_use_pair=None, warm_device_pair=None, screen_basis="gpu_microbatch",
                                   shared_control=None, confirmation_pairs=None,
                                   microbatch_pairs=[dict(incumbent_ms=base, challenger_ms=challenger)
                                                     for _, base, challenger in (previous, observation)],
                                   revisit_after_steps=delay, monitored_revisit_after_steps=delay))
    return trial


def _commit_window(window, seconds):
    state = window.state
    collective = window.partition is not None
    trial = window.trial if window.expected == window.first else None
    workload = state.get_workload(window.first)
    previous_calls = workload.last_calls
    if window.microbatch is not None:
        workload.commit(window.frame, None, None)
        state.adapt_sequence(workload, None, previous_calls is not workload.last_calls, False, borrow=False)
        trial = _commit_microbatch_screen(window, workload, trial, previous_calls == window.frame.calls)
        state.record_probe(window, workload, trial)
        if workload.steps >= _HOT_STREAK:
            workload.prepare_next_visit(screen=False)
        return
    timing = seconds if trial is not None and trial.timed else None
    if trial is not None and workload.eager_sequence and not window.compiled:
        if collective and previous_calls == window.frame.calls:
            trial.observe_local_first_use(seconds)
        workload.observe_trial(trial, timing, state.epoch)
    workload.commit(window.frame, trial, timing)
    continuous = window.previous_shape == window.first
    state.adapt_sequence(workload, trial, previous_calls is not workload.last_calls, continuous, borrow=not collective)
    if collective:
        state.record_probe(window, workload, trial)
    else:
        workload.observe_boundary(state.device, continuous=continuous)
        if workload.drift_due:
            workload.incumbent_control = None
    if not collective or workload.steps >= _HOT_STREAK:
        # The collective's synchronized local timer excludes Store waits.
        workload.prepare_next_visit(screen=not collective)


class CollectiveRouting:
    """Stage eager observations locally, then learn after weight application succeeds."""

    def __init__(self, device, parameter_ids, *, dynamic=False):
        self.state = _CollectiveState(device, parameter_ids)
        self.previous_shape = None
        self.gradient_signature = None
        self.dynamic = dynamic
        self.last_partition = None
        self.partition_visits = 0
        self.ready_partitions = {}

    @contextmanager
    def capture(self, partition, *, allow_probe=True):
        explicit = policy._active.get()
        if explicit is not None and explicit.open:
            yield None
            return
        owner = _execution()
        parent = _collective_window.get()
        if parent is not None and parent.frame.open and parent.owner == owner:
            parent.invalid = True
            yield None
            return
        if self.dynamic and partition not in self.ready_partitions:
            # Most transient allocations never yield comparable local steps.
            ordinary = _window.set(None)
            try:
                yield None
            finally:
                _window.reset(ordinary)
            return
        previous = self.previous_shape
        if previous is not None and previous[0] != partition:
            previous = None
        window = _Window(None, self.state, previous, owner, partition=partition, allow_probe=allow_probe)
        token = _collective_window.set(window)
        ordinary = _window.set(None)
        try:
            yield window
        finally:
            window.frame.open = False
            _window.reset(ordinary)
            _collective_window.reset(token)

    def commit(self, partition, window, seconds, trainable, gradients):
        if self.dynamic and partition not in self.ready_partitions:
            if partition != self.last_partition:
                self.last_partition = partition
                self.partition_visits = 0
            self.partition_visits += 1
            if self.partition_visits >= _COLLECTIVE_LAYOUT_VISITS:
                if len(self.ready_partitions) >= 64:
                    self.ready_partitions.pop(next(iter(self.ready_partitions)))
                self.ready_partitions[partition] = None
        elif self.dynamic:
            self.last_partition = None
            self.partition_visits = 0
        if window is None or window.invalid or not window.frame.calls or not isfinite(seconds) or seconds <= 0:
            return
        signature = (tuple(trainable), tuple(gradients))
        if self.gradient_signature is not None and self.gradient_signature != signature:
            self.state.workloads.clear()
            self.state.probe = self.state.recent_loss = None
            self.previous_shape = None
            self.gradient_signature = signature
            # This calculation may already have exercised a route from the old gradient regime.
            return
        self.gradient_signature = signature
        self.state.epoch += 1
        _commit_window(window, seconds)
        self.previous_shape = window.first

    def report(self):
        return dict(device=str(self.state.device), deferred_probes=dict(self.state.deferred), workloads=[
            workload.report(f"{name} {shape} {dtype}, microbatches {partition}")
            for (partition, name, shape, dtype), workload in list(self.state.workloads.items())
        ])


@contextmanager
def collective_optimizer(optimizer):
    scope = SimpleNamespace(optimizer=optimizer, owner=_execution())
    token = _collective_optimizer.set(scope)
    try:
        yield
    finally:
        scope.optimizer = None
        _collective_optimizer.reset(token)


def _collective_manages(optimizer):
    scope = _collective_optimizer.get()
    return ((scope is not None and scope.optimizer is optimizer and scope.owner == _execution())
            or _owned_collective() is not None)


def _device(optimizer):
    devices = {p.device for group in optimizer.param_groups for p in group["params"]}
    if len(devices) == 1:
        return devices.pop()
    return None


def _before_update(optimizer, args, kwargs):
    window = _window.get()
    if _collective_manages(optimizer):
        if window is not None and window.optimizer() is optimizer and window.owner == _execution():
            window.frame.open = False
            _window.set(None)
        return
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
    if _collective_manages(optimizer):
        return
    window = _window.get()
    _window.set(None)
    if window is not None:
        window.frame.open = False
    explicit = policy._active.get()
    if explicit is not None and explicit.open:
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
            _commit_window(window, seconds)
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
    collective = None if compiled else _owned_collective()
    window = collective if collective is not None else _window.get()
    if window is None or window.updating or window.invalid:
        return True
    if not window.frame.open:
        return True
    if compiled and window.owner[1] is not None:
        return True
    if collective is None and not compiled and ((window.owner[1] is not None and window.owner != _execution())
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
        first = (name, tuple(shape), str(dtype))
        window.first = first if collective is None else (window.partition, *first)
        if not compiled and window.expected != window.first:
            window.expected = window.first
            window.prepare(window.state.workloads.get(window.first))
    if compiled:
        window.compiled = True
    elif collective is None:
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
    if collective is not None and window.microbatch is not None:
        fused = window.microbatch.prefer_fused(name, signature)
        if fused is not None:
            return fused
    return window.expected != window.first or name not in window.frame.native


def interrupt_evaluation(compiled):
    collective = None if compiled else _owned_collective()
    window = collective if collective is not None else _window.get()
    if window is not None and (compiled or window.owner == _execution()):
        window.previous_shape = None
        if window.started is not None or window.frame.calls:
            window.invalid = True


def interrupt_collective():
    window = _owned_collective()
    if window is not None:
        window.invalid = True


def _after_fork():
    global _states, _lock, _cpu_optimizers
    _states = WeakKeyDictionary()
    _cpu_optimizers = WeakSet()
    _lock = Lock()
    _window.set(None)
    _collective_window.set(None)
    _collective_optimizer.set(None)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)
