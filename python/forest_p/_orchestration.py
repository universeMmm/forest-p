"""Online operator selection using timed, unmodified training steps."""

from collections import deque
from contextlib import contextmanager
from copy import deepcopy
from contextvars import ContextVar
from dataclasses import dataclass, field
from math import isfinite
from statistics import median
from threading import Lock
from time import perf_counter

from ._drift import DriftMonitor
from ._optional import require_torch


_active = ContextVar("forest_p_training_step", default=None)
# Give each path an untimed first use, then compare adjacent real steps in both orders.
_CHALLENGER = (True, False, False, True, True, False, False, True, True, False)
_REVISIT = 128
_MAX_REVISIT = 1024
_CLEAR_LOSS = 1.05
_SWITCH_RATIO = .98
_REQUIRED_WINS = 3
_MAX_PAIRS = (len(_CHALLENGER) - 2) // 2


def _synchronize(device):
    import torch

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


@dataclass
class _Trial:
    operator: str
    incumbent: bool
    reason: str
    same_workload: bool = True
    position: int = 0
    pending: tuple | None = None
    ratios: list = field(default_factory=list)
    pairs: list = field(default_factory=list)
    confirmation_pairs: list | None = None
    screen_events: list | None = None
    first_use_pair: dict | None = None
    first_use_challenger_ms: float | None = None
    shared_control: dict | None = None
    screen_basis: str | None = None

    @property
    def timed(self):
        return self.position >= 2

    def clear_loss(self):
        return (self.same_workload and len(self.ratios) == len(self.pairs) >= 2
                and min(self.ratios) >= _CLEAR_LOSS)

    def read_screen(self):
        # Time C then A on the stream. The existing warmed A then C wall-clock
        # pair includes the whole update and its normal end fence.
        intervals, self.screen_events = self.screen_events, None
        try:
            if len(intervals) != 2 or not all(e.query() for pair in intervals for e in pair):
                return
            challenger, incumbent = (start.elapsed_time(end) for start, end in intervals)
        except (AttributeError, NotImplementedError, RuntimeError, TypeError, ValueError):
            return
        if all(isfinite(t) and t > 0 for t in (challenger, incumbent)):
            self.first_use_pair = dict(incumbent_ms=incumbent, challenger_ms=challenger, comparable=True)

    def observe_local_first_use(self, seconds):
        if self.position == 0:
            self.first_use_challenger_ms = 1000 * seconds
        elif self.position == 1 and self.first_use_challenger_ms is not None:
            self.first_use_pair = dict(incumbent_ms=1000 * seconds,
                                       challenger_ms=self.first_use_challenger_ms, comparable=True)
            self.first_use_challenger_ms = None

    def screen_loss(self, warmed):
        # Durations on different clocks cannot be subtracted. Compare ratios
        # within each order. Cold timings can only support keeping an incumbent.
        cold = self.first_use_pair
        device_ratio = cold["challenger_ms"] / cold["incumbent_ms"]
        wall_ratio = warmed["challenger_ms"] / warmed["incumbent_ms"]
        low, high = sorted((device_ratio, wall_ratio))
        if low < _CLEAR_LOSS:
            return None
        if low >= 1.10:
            return "large_loss"
        if high <= low * _CLEAR_LOSS:
            return "consistent_ratio"
        if self.shared_control is not None:
            lo, hi = sorted((self.shared_control["incumbent_ms"], warmed["incumbent_ms"]))
            if hi <= lo * _CLEAR_LOSS and warmed["challenger_ms"] >= hi * _CLEAR_LOSS:
                return "shared_incumbent"
        return None

    def finish(self, calls, seconds):
        use_challenger = _CHALLENGER[self.position]
        self.position += 1
        if self.position <= 2:
            return None
        if self.pending is None:
            self.pending = (calls, seconds)
            return None
        previous, self.pending = self.pending, None
        current = (calls, seconds)
        alt, base = (current, previous) if use_challenger else (previous, current)
        comparable = (base[0] == alt[0] and self.operator in base[0]
                      and all(isfinite(s) and s > 0 for s in (base[1], alt[1])))
        pair = dict(incumbent_ms=base[1] * 1000, challenger_ms=alt[1] * 1000, comparable=comparable)
        self.pairs.append(pair)
        if comparable:
            self.ratios.append(alt[1] / base[1])
        if self.position == 4 and self.screen_events is not None:
            self.read_screen()
        if self.position == 4 and self.first_use_pair and self.same_workload and comparable:
            self.screen_basis = self.screen_loss(pair)
            if self.screen_basis is not None:
                return "confirmed_slow_first_use"
        if self.reason == "stable_recheck":
            if not self.same_workload or not comparable or self.ratios[-1] < _CLEAR_LOSS:
                return "requires_full_trial"
            return "stable_confirmed" if len(self.pairs) == 2 else None
        remaining = _MAX_PAIRS - len(self.pairs)
        if remaining == 0:
            return "pair_budget"
        # Even winning every remaining pair could no longer justify switching.
        wins = sum(r < 1 for r in self.ratios)
        if len(self.ratios) >= 2 and wins + remaining < _REQUIRED_WINS:
            return "wins_unreachable"
        return None

    def elapsed_ratio(self):
        pairs = [pair for pair in self.pairs if pair["comparable"]]
        if pairs:
            return sum(p["challenger_ms"] for p in pairs) / sum(p["incumbent_ms"] for p in pairs)
        return None

    def selected(self, elapsed_ratio):
        if (sum(r < 1 for r in self.ratios) >= _REQUIRED_WINS
                and median(self.ratios) <= _SWITCH_RATIO and elapsed_ratio < 1):
            return not self.incumbent
        return self.incumbent


@dataclass
class _Workload:
    steps: int = 0
    measured_steps: int = 0
    challenger_steps: int = 0
    selected: dict = field(default_factory=dict)
    due: dict = field(default_factory=dict)
    revisit: dict = field(default_factory=dict)
    monitored_due: dict = field(default_factory=dict)
    drift_due: set = field(default_factory=set)
    last_calls: dict | None = None
    trial: _Trial | None = None
    decisions: deque = field(default_factory=lambda: deque(maxlen=64))
    drift: DriftMonitor | None = None

    def defer_review(self, name):
        return (self.steps < self.monitored_due.get(name, self.steps)
                and self.drift is not None and self.drift.covering(self.steps))

    def invalidate_monitor(self):
        # A different mix of calls or routes changes the workload on which
        # an incumbent earned extra time. Reopen just those protected choices.
        for name in self.monitored_due:
            self.due[name] = self.steps
        self.monitored_due.clear()
        if self.drift is not None:
            self.drift.reset()

    def next_trial(self):
        if self.trial:
            return self.trial
        for name, due in self.due.items():
            if self.steps >= due and name in self.last_calls and not self.defer_review(name):
                reason = "periodic" if name in self.revisit else "initial"
                if name in getattr(self, "borrowed", ()):
                    reason = "neighbor_check"
                if name in self.drift_due:
                    reason = "drift"
                elif name in self.monitored_due and self.drift is not None:
                    if self.drift.covering(self.steps):
                        # Both routes were exercised at the preceding comparison.
                        # Start with the first measured pair, bypassing two warmups.
                        return _Trial(name, self.selected[name], "stable_recheck", position=2)
                    reason = "monitor_stale"
                return _Trial(name, self.selected[name], reason)
        return None

    def on_call_change(self, frame, trial, seconds):
        if trial is not None:
            trial.same_workload = False
        return trial

    def commit(self, frame, trial, seconds):
        self.steps += 1
        if frame.calls != self.last_calls:
            if self.last_calls is not None:
                self.invalidate_monitor()
                trial = self.on_call_change(frame, trial, seconds)
            self.last_calls = frame.calls
        for name in frame.calls:
            if name not in self.selected:
                self.selected[name] = True
                self.due[name] = self.steps
        if trial is None:
            return
        if _CHALLENGER[trial.position] and trial.operator in frame.calls:
            self.challenger_steps += 1
        if seconds is not None:
            self.measured_steps += 1
        if trial.screen_events is not None and trial.position < 2:
            if frame.screen_interval is None:
                trial.screen_events = None
            else:
                trial.screen_events.append(frame.screen_interval)
        stop_reason = trial.finish(frame.calls, seconds)
        if stop_reason is None:
            self.trial = trial
            return
        if trial.reason == "stable_recheck" and (stop_reason == "requires_full_trial"
                                                or not self.drift.covering(self.steps)):
            # A cold or ambiguous observation cannot switch or settle the route.
            self.trial = _Trial(trial.operator, trial.incumbent, "recheck_inconclusive",
                                confirmation_pairs=trial.pairs)
            return
        elapsed_ratio = trial.elapsed_ratio()
        chosen = trial.selected(elapsed_ratio)
        delay = _REVISIT
        if chosen == trial.incumbent and (len(trial.ratios) >= 2 or stop_reason == "confirmed_slow_first_use"):
            delay = min(2 * self.revisit.get(trial.operator, _REVISIT), _MAX_REVISIT)
        self.drift_due.discard(trial.operator)
        # The first two pairs run in opposite orders. Require complete pairs
        # and a clear loss every time before relying on the passive monitor.
        clear_loss = trial.clear_loss() or stop_reason == "confirmed_slow_first_use"
        if chosen != trial.incumbent:
            self.invalidate_monitor()
        if trial.reason == "structure" and chosen == trial.incumbent:
            # The incumbent came from a different training regime. Confirm it
            # once soon even if the first measurement in the new regime was clear.
            delay = _REVISIT // 8
            clear_loss = False
        self.revisit[trial.operator] = delay
        self.selected[trial.operator] = chosen
        self.due[trial.operator] = self.steps + delay
        monitored_delay = _MAX_REVISIT if clear_loss else delay
        if clear_loss:
            self.monitored_due[trial.operator] = self.steps + monitored_delay
        else:
            self.monitored_due.pop(trial.operator, None)
        self.decisions.append(dict(step=self.steps, operator=trial.operator,
                                   previous=_label(trial.incumbent), selected=_label(chosen),
                                   challenger_over_incumbent=trial.ratios, valid_pairs=len(trial.ratios),
                                   total_challenger_over_incumbent=elapsed_ratio,
                                   pairs=trial.pairs, first_use_pair=trial.first_use_pair, warm_device_pair=None,
                                   screen_basis=trial.screen_basis, shared_control=trial.shared_control,
                                   reason=trial.reason, stop_reason=stop_reason,
                                   confirmation_pairs=trial.confirmation_pairs,
                                   revisit_after_steps=delay, monitored_revisit_after_steps=monitored_delay))
        self.trial = None

    def observe_boundary(self, device, *, continuous):
        # Include only consecutive updates on one workload's settled choices.
        if not continuous or not self.selected:
            if self.drift is not None:
                self.drift.reset()
            return
        calibrating = (self.trial is not None or any(d <= self.steps and n in self.last_calls and not self.defer_review(n)
                                                     for n, d in self.due.items())
                       or (self.decisions and self.decisions[-1]["step"] == self.steps))
        if calibrating:
            if self.drift is not None:
                self.drift.pause()
            return
        if self.drift is None:
            self.drift = DriftMonitor()
        if self.drift.observe(device, self.steps):
            self.revisit.clear()
            self.monitored_due.clear()
            self.drift_due.update(self.selected)
            for name in self.selected:
                self.due[name] = self.steps

    def report(self, label=None):
        return dict(workload=label, steps=self.steps, measured_steps=self.measured_steps,
                    challenger_steps=self.challenger_steps,
                    selected={k: _label(v) for k, v in self.selected.items()},
                    decisions=deepcopy(list(self.decisions)), drift=self.drift.report() if self.drift else None)


def _label(fused):
    return "fused" if fused else "native"


def _native_choices(selected, trial):
    # A calibration visit to the incumbent can reuse the ordinary compiled graph.
    native = {name for name, fused in selected.items() if not fused}
    if trial is not None:
        if trial.incumbent == _CHALLENGER[trial.position]:
            native.add(trial.operator)
        else:
            native.discard(trial.operator)
    return frozenset(native)


class _Step:
    def __init__(self, device, native=frozenset()):
        self.device = device
        self.screen_interval = None
        self.native = native
        self.calls = {}
        self.open = True


def prefer_fused(name, device):
    """Called only after both implementations have passed device and tensor checks."""
    step = _active.get()
    if step is None or not step.open or device.type != step.device.type or device.type == "cpu":
        return True
    if device.type == "cuda" and device.index != step.device.index:
        return True
    step.calls[name] = step.calls.get(name, 0) + 1
    return name not in step.native


class TrainingOrchestrator:
    """Choose eligible operators from complete training-step timings.

    Create one controller per training session/device. Wrap sampling, forward,
    backward and optimizer update in one step. Use separate workload labels for
    different models, input shapes, precisions or training configurations.
    """
    def __init__(self, device="auto"):
        from . import select_device

        torch = require_torch()
        self.device = torch.device(select_device(device))
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self._workloads = {}
        self._in_step = Lock()
        self._snapshot = Lock()

    @contextmanager
    def step(self, workload=None):
        """Observe one successful optimizer step, without retrying or replaying it."""
        if workload is not None and not isinstance(workload, str):
            raise TypeError("workload must be a string or None")
        enclosing = _active.get()
        if enclosing is not None and enclosing.open:
            raise RuntimeError("TrainingOrchestrator steps cannot be nested")
        if not self._in_step.acquire(blocking=False):
            raise RuntimeError("TrainingOrchestrator already has an active step")
        try:
            from ._automatic_training import interrupt_collective

            interrupt_collective()
            state = self._workloads.get(workload)
            if state is None:
                state = _Workload()
            trial = state.next_trial()
            frame = _Step(self.device, _native_choices(state.selected, trial))
            timed = trial is not None and trial.timed
            token = _active.set(frame)
            try:
                if timed:
                    _synchronize(self.device)
                    start = perf_counter()
                yield
                seconds = None
                if timed:
                    _synchronize(self.device)
                    seconds = perf_counter() - start
            finally:
                frame.open = False
                _active.reset(token)
            with self._snapshot:
                state.commit(frame, trial, seconds)
                self._workloads[workload] = state
        finally:
            self._in_step.release()

    def report(self):
        """Return a JSON-compatible snapshot, including the last 64 decisions per workload."""
        with self._snapshot:
            workloads = [state.report(label) for label, state in self._workloads.items()]
            return dict(device=str(self.device), workloads=workloads)
