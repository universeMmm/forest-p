"""Choose a training group from isolated, synchronized trials of the user's workload."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import tempfile
import time
from types import MethodType
from typing import Callable

from ._detect import detect_environment
from ._optional import require_torch
from ._probe_schedule import make_schedule, project, remaining_work
from ._selection_preview import observed_savings, pays_off, summarize, winning_savings


@dataclass(frozen=True)
class AutoDevices:
    """Optional launch policy. The application entry point is never used as a probe.

    probe(ctx, *args) is a context manager yielding step(index) on disposable
    training state. By default each candidate starts fresh processes. Step zero is cold,
    followed by repeats timed updates. Use identical work per global step.
    probe_window_steps groups consecutive warm updates under one outer
    device synchronization. The cold step always has its own timer. Use
    at least three equal windows and no step_cycle when grouping. Reports
    repeat each window's mean per-step duration for every update in it.
    step_cycle optionally describes a repeating tuple of positive integer
    cost classes, such as sequence lengths. In that mode step(index) must
    support replaying nonconsecutive global indices on disposable state.
    For a finite, non-repeating plan supply TrainingJob.step_classes and
    pass the bound job.probe instead of specifying step_cycle.
    The schedule affects only probe sampling and projected cost. It does
    not change the real batch order, trainer, optimizer or checkpoints.
    Do not opt in for callbacks requiring every preceding update.
    With a cache, workload must identify the model, data shapes, optimizer,
    precision, thread settings and any other application-specific costs.
    root_node pins the data owner when work cannot move to a different host.
    max_probe_fraction limits the number of calibration updates relative to
    the training budget on a cache miss. None bypasses step-based limits.
    inline_single permits a single selected worker on a single host to run
    in the launcher process. It must be safe to change its torch state.
    With local_single_trials=True, limit automatic search to single devices
    on this host and run disposable TrainingJob probes in this same process.
    Requires inline_single and a bound TrainingJob.probe with matching steps.
    Use only with replayable factories and callbacks free of external side
    effects. Restoring RNG streams cannot undo mutations to user data.
    Leave this off to retain process isolation and multi-device candidates.
    Pass a local perf_counter reading as target_start_time to charge time
    before selection to the target, independently of the probe budget.
    local_probe_reserves gives (device, seconds) pairs for guarded probes.
    local_budget_history uses observed per-device calibration costs and a
    conservative floor on target estimates from comparable warm launches.
    local_fallback="auto" allows recent manual controls on every eligible
    local device to set the direct alternative when probing is too costly.
    "interval" instead requires a strict gain even for the slowest observed
    winner against each fastest rival. Two recent fallback slowdowns can
    withdraw this preference but never confer a vote on another device.
    A device name also supplies a cold preference absent contrary evidence.
    This option neither schedules a trial nor supplies a vote for history.
    local_trial_order="cpu_first" moves CPU probes ahead of accelerators
    without changing candidate eligibility, tie breaks or the no-probe
    fallback. With two eligible devices, "challenge" probes only the
    alternative to the fallback. It requires a selection target, charges
    at most one trial and never creates a calibration for future runs.
    guard_challenge_target checks the remaining target time before a
    challenge. It includes startup, elapsed selection and root cost, plus
    any enabled worker floor and per-device or explicit probe reserve.
    It does not limit the real job or spend a probe to populate an estimate.
    challenge_cutoff="elapsed" rechecks the budget and target after each
    synchronized trial window. "bound" can also stop when even zero time
    for every remaining sample would miss the target under the projection
    rule. A partial trial is never eligible, ranked or cached.
    selection_target_seconds lets a local search stop as soon
    as a candidate fits a user-specified estimate (selection so far plus
    projected worker cost, root charge and uncertainty). This is not a
    deadline or a claim that the device is fastest. It never creates a
    partial calibration cache. Forced full calibration ignores the target.
    Set precision inside the training
    recipe and thread limits in the process environment for comparable work.
    expected_runs includes this job and requires a cache for reuse.
    expected_steps is an optional pre-launch estimate for early stopping.
    Use it for the cost of a trial, timing comparisons and device scoring.
    It never limits training, changes probe inputs, or relabels feedback.
    Explicit saving_per_run_seconds should already reflect that estimate.
    explain_selection adds the forecast and observed worker time to the
    coordinator's returned membership.selection["explanation"]. TrainingJob
    times its rank-zero update loop, including checkpoint commits. Custom
    workers may call ctx.report_training_time once on rank zero instead.
    This does not require a history directory or run an additional probe.
    probe_budget_seconds is a soft wall-clock
    budget checked between trials. An in-flight collective is never cancelled.
    guard_probe_budget estimates the time to finish comparing all remaining
    groups at the fastest observed trial time. Stop before another trial if
    that estimate would exceed the seconds budget. A later trial can be
    faster or slower than the completed ones, so this is still a soft cap.
    With history_dir, first skip probing if even two thirds of the fastest
    recent complete calibration exceeds the budget. One successful trial
    can inform this check but cannot select a device through profile reuse.
    probe_forecast_tolerance_seconds allows both guard forecasts to exceed
    the budget by a fixed amount. Elapsed time and overruns still use the
    original budget. A trial already running can finish beyond both limits.
    Optional probe_cost_seconds and saving_per_run_seconds are prior estimates,
    not measurements. root_costs_seconds gives extra per-run setup costs by
    physical node, e.g. an external data transfer absent from the probe
    and formal worker time. Charge it once to the first rank's host when
    comparing candidates, including recommendations from history. Never
    price a transfer here if it already runs inside the timed callback.
    history_dir opts in to local timing records on the coordinator. Repeated
    complete calibrations may veto an uneconomical new trial for the same
    workload at a different step count. Explicit cost estimates take priority.
    probe_payback="median" compares the median cost of up to five recent
    complete calibrations with the best median paired saving over the
    expected runs. A single sample may veto a new probe but cannot choose
    devices. The default "optimistic" needs two samples for this comparison
    and allows for measurement variation. "eligible" uses the median cost
    and only credits a group on trials it wins under the current selection
    thresholds. "robust" needs at least two records when pricing a probe
    from history. It requires a strict majority for a fixed group, discounts
    savings by their median absolute deviation and adverse same-length
    prediction errors, and charges the median probe cost plus its median
    absolute deviation. "observed" additionally caps unconfirmed gains at
    past job lengths and discounts adverse errors in measured training loops.
    Use explain_selection on full calibrations to collect loop durations.
    A step_cycle retains robust pricing. These policies leave scoring intact.
    reuse_calibrations allows two or more matching full trials to choose the
    training group after rescoring each for this budget. It does not run any
    additional trials. Set probe_budget_seconds=0 to forbid new calibration.
    require_calibration_agreement applies those checks even on cache hits.
    The coordinator needs history_dir. A cache can corroborate a completed
    measurement, never stand in for one. Explicit choices and conclusive
    same-budget training times remain higher priority.
    reuse_first_batch separately opts into adjusting the first dynamic split
    of an eligible pair. Only use it with a batch-independent objective.
    check_cpu_load takes a short host-wide CPU sample on each node. Only
    reuse evidence observed under light load. Otherwise use a feasible
    singleton without probing, except for explicitly requested calibration.
    accelerator_primary explicitly restricts automatic selection to groups
    led by an accelerator. CPUs may contribute as helpers. An eligible
    accelerator at the data owner is required when root_node is pinned.
    fixed_devices names a single device per registered node, in node order.
    It bypasses trial selection and can be used with probe=None.
    For single-host restarts, pass the bound TrainingJob.probe directly.
    A resume with unchanged topology uses the saved devices, before any
    trial or reuse. Use an explicit group for shrinking or multi-host jobs.
    """
    probe: Callable | None
    steps: int
    workload: str
    cache_dir: str | os.PathLike | None = None
    repeats: int = 3
    min_gain: float = .05
    root_node: int | None = None
    max_age_seconds: float = 3600
    max_probe_fraction: float | None = .25
    inline_single: bool = False
    local_workload: str = ""
    expected_runs: int = 1
    probe_budget_seconds: float | None = None
    probe_cost_seconds: float | None = None
    saving_per_run_seconds: float | None = None
    root_costs_seconds: tuple[float, ...] = ()
    history_dir: str | os.PathLike | None = None
    max_candidates: int | None = None
    check_links: bool = False
    fixed_ranks: tuple[int, ...] | None = None
    reuse_first_batch: bool = False
    fixed_devices: tuple[str, ...] | None = None
    reuse_calibrations: bool = False
    check_cpu_load: bool = False
    require_calibration_agreement: bool = False
    guard_probe_budget: bool = False
    step_cycle: tuple[int, ...] = ()
    probe_forecast_tolerance_seconds: float = 0.
    probe_window_steps: int = 1
    accelerator_primary: bool = False
    probe_payback: str = "optimistic"
    expected_steps: int | None = None
    explain_selection: bool = False
    local_single_trials: bool = False
    local_trial_order: str = "registered"
    selection_target_seconds: float | None = None
    target_start_time: float | None = None
    local_probe_reserves: tuple[tuple[str, float], ...] = ()
    local_budget_history: bool = False
    local_fallback: str | None = None
    guard_challenge_target: bool = False
    challenge_cutoff: str = "off"

    @property
    def projected_steps(self):
        return self.steps if self.expected_steps is None else self.expected_steps

    @property
    def _classes(self):
        job = _bound_job(self.probe)
        return job.step_classes if job is not None and job.step_classes else self.step_cycle

    def __post_init__(self):
        if type(self.explain_selection) is not bool:
            raise ValueError("explain_selection must be a boolean")
        if type(self.probe_payback) is not str or self.probe_payback not in (
                "optimistic", "median", "eligible", "robust", "observed"):
            raise ValueError("probe_payback must be 'optimistic', 'median', 'eligible', 'robust' or 'observed'")
        if type(self.accelerator_primary) is not bool:
            raise ValueError("accelerator_primary must be a boolean")
        if self.accelerator_primary and (self.fixed_devices is not None or self.fixed_ranks is not None):
            raise ValueError("accelerator_primary applies only to automatic choices, not a fixed group")
        if self.fixed_devices is not None:
            if (not isinstance(self.fixed_devices, tuple) or not self.fixed_devices
                    or any(type(name) is not str or not re.fullmatch(r"cpu|mps|cuda:(?:0|[1-9][0-9]*)", name)
                           for name in self.fixed_devices)):
                raise ValueError("fixed_devices requires a tuple of cpu, mps or cuda:N names in node order")
            if self.fixed_ranks is not None:
                raise ValueError("Choose only one of fixed_devices and fixed_ranks")
        if not callable(self.probe) and not (self.probe is None and self.fixed_devices is not None):
            raise ValueError("probe must be a training probe factory")
        if not isinstance(self.workload, str) or not self.workload.strip():
            raise ValueError("workload must identify the training configuration")
        if type(self.steps) is not int or not 1 <= self.steps <= 2**63 - 1:
            raise ValueError("steps must be a positive training budget")
        if self.expected_steps is not None and (
                type(self.expected_steps) is not int or not 1 <= self.expected_steps <= self.steps):
            raise ValueError("expected_steps must be a positive integer no greater than steps")
        if type(self.repeats) is not int or not 3 <= self.repeats <= 100:
            raise ValueError("repeats must be an integer in [3, 100]")
        if type(self.step_cycle) is not tuple or any(type(n) is not int or not 0 < n < 2**63 for n in self.step_cycle):
            raise ValueError("step_cycle must be a tuple of positive 63-bit integer cost classes")
        job = _bound_job(self.probe)
        if job is not None and job.step_classes and (self.step_cycle or self.steps != job.steps):
            raise ValueError("TrainingJob.step_classes requires matching steps and no step_cycle")
        width = self.probe_window_steps
        if type(width) is not int or width < 1 or self.repeats % width or self.repeats // width < 3:
            raise ValueError("probe_window_steps must divide repeats into at least three equal windows")
        if width > 1 and self._classes:
            raise ValueError("Grouped probe_window_steps cannot be combined with step_cycle or step_classes")
        if type(self.min_gain) not in (int, float) or not 0 <= self.min_gain < 1:
            raise ValueError("min_gain must be in [0, 1)")
        if self.root_node is not None and (type(self.root_node) is not int or self.root_node < 0):
            raise ValueError("root_node must be a nonnegative node index")
        if not _duration(self.max_age_seconds):
            raise ValueError("max_age_seconds must be positive and finite")
        if self.max_probe_fraction is not None and not _duration(self.max_probe_fraction):
            raise ValueError("max_probe_fraction must be positive and finite or None")
        if type(self.inline_single) is not bool:
            raise ValueError("inline_single must be a boolean")
        if type(self.local_single_trials) is not bool:
            raise ValueError("local_single_trials must be a boolean")
        if type(self.local_trial_order) is not str or self.local_trial_order not in ("registered", "cpu_first", "challenge"):
            raise ValueError("local_trial_order must be 'registered', 'cpu_first' or 'challenge'")
        if self.local_trial_order == "challenge" and (
                self.selection_target_seconds is None or self.max_probe_fraction is None):
            raise ValueError("challenge requires selection_target_seconds and cannot force full calibration")
        if type(self.guard_challenge_target) is not bool or (
                self.guard_challenge_target and self.local_trial_order != "challenge"):
            raise ValueError("guard_challenge_target must be a boolean and requires local_trial_order='challenge'")
        if (type(self.challenge_cutoff) is not str or self.challenge_cutoff not in ("off", "elapsed", "bound")
                or self.challenge_cutoff != "off" and self.local_trial_order != "challenge"):
            raise ValueError("challenge_cutoff must be off, elapsed or bound and requires local_trial_order='challenge'")
        if self.local_fallback is not None and (
                not self.local_single_trials or type(self.local_fallback) is not str
                or not re.fullmatch(r"auto|interval|cpu|mps|cuda:(?:0|[1-9][0-9]*)", self.local_fallback)):
            raise ValueError("local_fallback requires local_single_trials and auto, interval, cpu, mps or cuda:N")
        if self.selection_target_seconds is not None and not _duration(self.selection_target_seconds):
            raise ValueError("selection_target_seconds must be positive and finite")
        if self.target_start_time is not None and (
                self.selection_target_seconds is None or type(self.target_start_time) not in (int, float)
                or not -1e20 < self.target_start_time < 1e20):
            raise ValueError("target_start_time requires selection_target_seconds and a perf_counter reading")
        if type(self.local_budget_history) is not bool or (self.local_budget_history and (
                not self.local_single_trials or self.history_dir is None
                or not (self.guard_probe_budget or self.selection_target_seconds is not None))):
            raise ValueError("local_budget_history requires local_single_trials, history_dir and a guard or target")
        if type(self.local_probe_reserves) is not tuple or any(
                type(pair) is not tuple or len(pair) != 2 or type(pair[0]) is not str
                or not re.fullmatch(r"cpu|mps|cuda:(?:0|[1-9][0-9]*)", pair[0]) or not _duration(pair[1])
                for pair in self.local_probe_reserves):
            raise ValueError("local_probe_reserves requires (device, positive seconds) pairs")
        if self.local_probe_reserves and (not self.local_single_trials
                or not (self.guard_probe_budget or self.guard_challenge_target)
                or len(dict(self.local_probe_reserves)) != len(self.local_probe_reserves)):
            raise ValueError("local_probe_reserves requires local_single_trials, a budget or challenge guard "
                             "and unique devices")
        if not self.local_single_trials and (self.local_trial_order != "registered"
                                             or self.selection_target_seconds is not None):
            raise ValueError("local_trial_order and selection_target_seconds require local_single_trials")
        if self.local_single_trials:
            if not self.inline_single:
                raise ValueError("local_single_trials requires inline_single=True")
            if not _matches_training_job(self.probe, self.steps):
                raise ValueError("local_single_trials requires a bound TrainingJob.probe with matching steps")
        if type(self.check_links) is not bool:
            raise ValueError("check_links must be a boolean")
        if type(self.check_cpu_load) is not bool:
            raise ValueError("check_cpu_load must be a boolean")
        if type(self.require_calibration_agreement) is not bool:
            raise ValueError("require_calibration_agreement must be a boolean")
        if type(self.guard_probe_budget) is not bool or (self.guard_probe_budget and self.probe_budget_seconds is None):
            raise ValueError("guard_probe_budget must be a boolean and requires probe_budget_seconds when enabled")
        if type(self.reuse_first_batch) is not bool or (self.reuse_first_batch and self.history_dir is None):
            raise ValueError("reuse_first_batch must be a boolean and requires history_dir when enabled")
        if type(self.reuse_calibrations) is not bool or (self.reuse_calibrations and self.history_dir is None):
            raise ValueError("reuse_calibrations must be a boolean and requires history_dir when enabled")
        if self.fixed_ranks is not None and (type(self.fixed_ranks) is not tuple or not self.fixed_ranks
                or any(type(i) is not int or i < 0 for i in self.fixed_ranks)
                or len(set(self.fixed_ranks)) != len(self.fixed_ranks)):
            raise ValueError("fixed_ranks must be a tuple of distinct original rank indices")
        if not isinstance(self.local_workload, str):
            raise ValueError("local_workload must be a string")
        if type(self.expected_runs) is not int or not 1 <= self.expected_runs <= 2**31 - 1:
            raise ValueError("expected_runs must be a positive integer")
        if self.max_candidates is not None and (type(self.max_candidates) is not int or self.max_candidates < 2):
            raise ValueError("max_candidates must be at least two")
        if type(self.root_costs_seconds) is not tuple:
            raise ValueError("root_costs_seconds must be a tuple in node order")
        for value in (self.probe_budget_seconds, self.probe_cost_seconds, self.saving_per_run_seconds,
                      *self.root_costs_seconds):
            if value is not None and (type(value) not in (float, int) or not 0 <= value < 1e20):
                raise ValueError("Cost and budget estimates must be finite nonnegative seconds")
        if None in self.root_costs_seconds:
            raise ValueError("Missing root cost")
        tolerance = self.probe_forecast_tolerance_seconds
        if type(tolerance) not in (float, int) or not 0 <= tolerance < 1e20:
            raise ValueError("probe_forecast_tolerance_seconds must be finite and nonnegative")
        if tolerance and (not self.guard_probe_budget or tolerance > self.probe_budget_seconds):
            raise ValueError("Positive probe_forecast_tolerance_seconds requires guard_probe_budget "
                             "and cannot exceed probe_budget_seconds")
        if self.saving_per_run_seconds is not None and self.probe_cost_seconds is None:
            raise ValueError("saving_per_run_seconds requires probe_cost_seconds")

    def contract(self):
        agreement = {"require_calibration_agreement": True} if self.require_calibration_agreement else {}
        if self.local_single_trials:
            agreement["local_single_trials"] = True
            if self.local_trial_order != "registered":
                agreement["local_trial_order"] = self.local_trial_order
            if self.guard_challenge_target:
                agreement["guard_challenge_target"] = True
            if self.challenge_cutoff != "off":
                agreement["challenge_cutoff"] = self.challenge_cutoff
            if self.selection_target_seconds is not None:
                agreement["selection_target_seconds"] = self.selection_target_seconds
            if self.target_start_time is not None:
                agreement["include_target_startup"] = True
            if self.local_budget_history:
                agreement["local_budget_history"] = True
            if self.local_fallback is not None:
                agreement["local_fallback"] = self.local_fallback
            if self.local_probe_reserves:
                agreement["local_probe_reserves"] = dict(self.local_probe_reserves)
        if self.explain_selection:
            agreement["explain_selection"] = True
        if self.expected_steps is not None:
            agreement["expected_steps"] = self.expected_steps
        if self.probe_payback != "optimistic":
            agreement["probe_payback"] = self.probe_payback
        if self.accelerator_primary:
            agreement["accelerator_primary"] = True
        if self.guard_probe_budget:
            agreement["guard_probe_budget"] = True
        if self.probe_forecast_tolerance_seconds:
            agreement["probe_forecast_tolerance_seconds"] = self.probe_forecast_tolerance_seconds
        if self.step_cycle:
            agreement["step_cycle"] = _digest(("cycle-v1", self.step_cycle))
        elif self._classes:
            agreement["step_classes_sha256"] = _bound_job(self.probe)._plan_digest
        if self.probe_window_steps > 1:
            agreement["probe_window_steps"] = self.probe_window_steps
        return dict(**agreement, workload=sha256(self.workload.encode()).hexdigest(), steps=self.steps,
                    repeats=self.repeats, min_gain=self.min_gain, root_node=self.root_node,
                    max_probe_fraction=self.max_probe_fraction, inline_single=self.inline_single,
                    expected_runs=self.expected_runs, probe_budget_seconds=self.probe_budget_seconds,
                    probe_cost_seconds=self.probe_cost_seconds, saving_per_run_seconds=self.saving_per_run_seconds,
                    root_costs_seconds=list(self.root_costs_seconds), max_candidates=self.max_candidates,
                    check_links=self.check_links, check_cpu_load=self.check_cpu_load,
                    fixed_ranks=list(self.fixed_ranks) if self.fixed_ranks else None,
                    reuse_first_batch=self.reuse_first_batch, reuse_calibrations=self.reuse_calibrations,
                    fixed_devices=list(self.fixed_devices) if self.fixed_devices else None)


def _duration(x):
    return type(x) in (int, float) and 0 < x < 1e20


def _candidates(pool, root_node):
    """Linear-size shortlist. Never reorder device ordinals within a host."""
    if root_node is not None and root_node >= pool.num_nodes:
        raise ValueError("root_node is outside the registered topology")
    groups = {}
    def add(members):
        members = tuple(members)
        if members and (root_node is None or members[0].node_rank == root_node):
            groups[tuple(m.rank for m in members)] = None

    for m in pool.ranks:
        add((m,))
    for node in range(pool.num_nodes):
        local = [m for m in pool.ranks if m.node_rank == node]
        add(m for m in local if m.device != "cpu")
        add(local)
    ordered = sorted(pool.ranks, key=lambda m: m.node_rank != root_node) if root_node is not None else pool.ranks
    add(m for m in ordered if m.device != "cpu")
    add(ordered)
    # Grow a feasible root one participant at a time. Keep the original device
    # identifiers even when the requested data host is not the first host.
    anchor = next((m for m in ordered if m.device != "cpu"
                   and (root_node is None or m.node_rank == root_node)), ordered[0])
    for other in ordered:
        if other.node_rank != anchor.node_rank:
            add((anchor, other))
    return list(groups)


def _shortlist(pool, policy):
    groups = _candidates(pool, policy.root_node)
    original_count = len(groups)
    if policy.local_single_trials:
        groups = [g for g in groups if len(g) == 1]
    if policy.accelerator_primary:
        # Filter existing groups without reordering ranks or relocating the data.
        groups = [g for g in groups if pool.ranks[g[0]].device != "cpu"]
        if not groups:
            raise ValueError("accelerator_primary requires an eligible accelerator on the selected root")
    if policy.root_costs_seconds and len(policy.root_costs_seconds) != pool.num_nodes:
        raise ValueError("Supply one root cost per physical node")
    def priority(group):
        rank = pool.ranks[group[0]]
        extra = policy.root_costs_seconds[rank.node_rank] if policy.root_costs_seconds else 0.
        return extra, rank.device == "cpu"

    singles = sorted((g for g in groups if len(g) == 1), key=priority)
    if policy.max_candidates is None or len(groups) <= policy.max_candidates:
        return groups, singles[0], original_count - len(groups)
    # Never label a single device as the fastest measured one after silently
    # dropping a competing single device. Limit groups after reserving singles.
    if policy.max_candidates < len(singles):
        raise ValueError("max_candidates is smaller than the number of eligible single devices")
    combined = sorted((g for g in groups if len(g) > 1), key=lambda g: (priority(g), len(g)))
    return (singles + combined)[:policy.max_candidates], singles[0], original_count - policy.max_candidates


def _probe_plan(policy, candidate_count, *, check_full_cost=True):
    """Decide before running any candidate. No hindsight from this job."""
    challenge = policy.local_trial_order == "challenge"
    updates = (1 if challenge else candidate_count) * (policy.repeats + 1)
    # One new calibration cannot guarantee agreement on later launches.
    effective_runs = (policy.expected_runs
                      if policy.cache_dir is not None and not policy.require_calibration_agreement and not challenge else 1)
    total = policy.projected_steps * effective_runs
    budget = policy.probe_budget_seconds
    cost = policy.probe_cost_seconds
    gain = policy.saving_per_run_seconds
    reason = None
    if budget is not None and (not budget or (check_full_cost and cost is not None and cost > budget)):
        reason = "seconds_budget_exceeded"
    elif policy.max_probe_fraction is not None:
        if updates > total * policy.max_probe_fraction:
            reason = "probe_budget_exceeded"
        elif gain is not None:
            if not pays_off(gain, effective_runs, cost):
                reason = "estimated_cost_exceeds_savings"
        elif policy.min_gain and updates >= total * policy.min_gain:
            # In the absence of wall-time evidence, compare update counts at
            # the requested minimum gain. This is a heuristic, not a forecast.
            reason = "insufficient_amortization"
    schedule = make_schedule(policy._classes, policy.steps, policy.repeats, expected_steps=policy.expected_steps)
    if schedule is not None and not schedule["covered"] and reason is None:
        reason = "incomplete_step_coverage"
    options = {"step_cycle": schedule} if schedule is not None else {}
    if schedule is not None and not policy.step_cycle:
        options["step_plan"] = "finite"
    if policy.local_single_trials:
        options.update(local_single_trials=True, local_trial_order=policy.local_trial_order)
        if policy.selection_target_seconds is not None:
            options["target"] = dict(limit_seconds=policy.selection_target_seconds, checks=[])
    if policy.expected_steps is not None:
        options.update(expected_steps=policy.expected_steps, max_steps=policy.steps)
    if policy.probe_payback != "optimistic":
        options["probe_payback"] = policy.probe_payback
    if policy.accelerator_primary:
        options["accelerator_primary"] = True
    if policy.probe_forecast_tolerance_seconds:
        options["probe_forecast_tolerance_seconds"] = policy.probe_forecast_tolerance_seconds
    if policy.probe_window_steps > 1:
        options["probe_window_steps"] = policy.probe_window_steps
    return dict(**options,
                expected_runs=policy.expected_runs, effective_runs=effective_runs,
                cost_source="explicit" if cost is not None else "step_count",
                probe_steps=updates, budget_seconds=budget,
                probe_cost_seconds=cost, saving_per_run_seconds=gain, skip_reason=reason)


def _forecast_exceeds_budget(plan, total):
    # Allow one ULP for rounded estimates such as 0.1 + 2 * 0.1. Actual
    # deadlines and explicit costs use the original, strict comparisons.
    limit = plan["budget_seconds"] + plan.get("probe_forecast_tolerance_seconds", 0)
    if type(total) is int and type(limit) is int:
        return total > limit
    return total > math.nextafter(limit, math.inf)


def _admit_trial(plan, elapsed, remaining):
    """Only the coordinator estimates the cost. Partial rankings are never usable."""
    budget = plan["budget_seconds"]
    guard = plan.get("budget_guard")
    if guard is None:
        return elapsed < budget
    rows = plan["probe_timing"]
    if "local_budget" in plan:
        from ._local_budget import forecast
        estimate = forecast(plan, remaining)
    else:
        estimate = remaining * min(row["wall_seconds"] for row in rows) if rows else None
    action = "run"
    if elapsed >= budget:
        action = "exhausted"
    elif estimate is not None and _forecast_exceeds_budget(plan, elapsed + estimate):
        action = "estimated_over_budget"
        plan["skip_reason"] = "estimated_probe_over_budget"
    guard["checks"].append(dict(elapsed_seconds=elapsed, remaining_candidates=remaining,
                                estimated_seconds=estimate, decision=action))
    return action == "run"


def _price_next_only(policy):
    return (policy.guard_probe_budget and (policy.local_budget_history or bool(policy.local_probe_reserves))
            and policy.selection_target_seconds is not None and policy.max_probe_fraction is not None)


def _guard_start(plan, costs):
    """Compare whole-job costs without charging the current startup twice."""
    if plan["skip_reason"] or not costs:
        return
    minimum = min(seconds for _, seconds in costs)
    if not _duration(minimum):
        return
    # Allow a new launch to cut a third off the fastest previous full
    # comparison. This margin is a heuristic, not a timing guarantee.
    estimate = minimum * 2 / 3
    skip = _forecast_exceeds_budget(plan, estimate)
    plan["probe_history"] = dict(runs=len(costs), source_steps=[n for n, _ in costs],
                                 minimum_seconds=minimum, estimated_seconds=estimate,
                                 decision="skip" if skip else "run")
    if skip:
        plan["skip_reason"] = "historical_probe_over_budget"


def _root_charges(policy, pool):
    if not any(policy.root_costs_seconds):
        return {}
    return {m.rank: policy.root_costs_seconds[m.node_rank] for m in pool.ranks}


def _apply_cost_history(policy, pool, history_key, groups, fallback, plan, *, snapshot=None, payback_samples=None,
                        errors=None):
    """Historical evidence may veto an otherwise eligible probe, never enable it."""
    if plan["skip_reason"] or policy.probe_cost_seconds is not None or policy.max_probe_fraction is None:
        return
    from . import _selection_history
    costs = _root_charges(policy, pool)
    if policy.probe_payback != "optimistic" and payback_samples is not None:
        # One sample is sufficient only at this gate. Never pass it to
        # profile voting, even when a matching cache is available.
        snapshot = payback_samples
    prior = _selection_history.calibration_prior(policy.history_dir, history_key, policy.projected_steps, groups,
                                                 fallback=fallback, root_costs=costs, min_gain=policy.min_gain,
                                                 max_age_seconds=policy.max_age_seconds, snapshot=snapshot,
                                                 schedule=plan.get("step_cycle"),
                                                 probe_window_steps=policy.probe_window_steps)
    if prior is None:
        return
    if policy.probe_payback != "optimistic":
        # Pair each candidate with the fallback within the same launch,
        # then compare medians. Taking the best device in *each* launch
        # first would credit an oracle that can see the current run.
        saving = max(row["median_saving_seconds"] for row in prior["candidates"])
        cost = prior["median_probe_cost_seconds"]
        if policy.probe_payback in ("eligible", "robust", "observed"):
            # Use the very same snapshot for eligibility and cost. A lone
            # trial may veto a probe, but never appoint the training group.
            if not snapshot:
                return
            scores = [_score(policy, trial["candidates"], pool) for _, trial in snapshot]
            credit = winning_savings(scores, fallback)
            prior.update(eligible_savings=credit, unfiltered_saving_seconds=max(0., saving))
            saving = max(item["saving_seconds"] for item in credit)
            if policy.probe_payback in ("robust", "observed"):
                adjusted = winning_savings(scores, fallback, errors=errors or {})
                prior.update(robust_savings=adjusted, eligible_saving_per_run_seconds=saving)
                if policy.probe_payback == "observed":
                    if policy._classes:
                        prior["observed_fallback"] = "step_cycle" if policy.step_cycle else "step_classes"
                    else:
                        adjusted = observed_savings(scores, snapshot, fallback, adjusted, policy.projected_steps)
                        prior["observed_savings"] = adjusted
                saving = max(item["saving_seconds"] for item in adjusted)
                # Median + MAD cannot exceed the observed maximum in exact
                # arithmetic. Keep rounding inside the validated time range.
                cost = min(max(t["seconds"] for _, t in snapshot), cost + prior["probe_cost_mad_seconds"])
        prior.update(optimistic_probe_cost_seconds=prior["probe_cost_seconds"],
                     optimistic_saving_per_run_seconds=prior["saving_per_run_seconds"],
                     probe_cost_seconds=cost,
                     saving_per_run_seconds=max(0., saving))
    estimate = replace(policy, probe_cost_seconds=prior["probe_cost_seconds"],
                       saving_per_run_seconds=prior["saving_per_run_seconds"])
    # A target may only need the first candidate. Keep the full payback
    # test, but leave admission under the time cap to the next-device guard.
    recosted = _probe_plan(estimate, len(groups), check_full_cost=not _price_next_only(policy))
    # Pricing the probe cannot restart the user's target clock.
    recosted.pop("target", None)
    plan.update(recosted)
    plan.update(cost_source="history", cost_prior=prior)


def _attach_partition(decision, history):
    ranks = decision["selected_ranks"]
    if len(ranks) != 2:
        decision["partition_reason"] = "requires_pair"
        return
    if history["invalidate"]:
        decision["partition_reason"] = history["reason"]
        return
    observed = next((row.get("partition") for row in history["observations"] if row["ranks"] == ranks), None)
    decision["partition_reason"] = observed["reason"] if observed else "insufficient_batches"
    if observed and observed["reason"] == "stable_bottleneck":
        decision["partition_hint"] = dict(ranks=ranks, reference=observed["reference"],
                                          allocations=observed["allocations"], runs=observed["runs"])


def _subset(pool, ranks, report):
    members = []
    counts = {}
    for i in ranks:
        m = pool.ranks[i]
        local = counts.get(m.node_rank, 0)
        members.append(replace(m, rank=len(members), local_rank=local))
        counts[m.node_rank] = local + 1
    return replace(pool, ranks=tuple(members), selection=report)


def _score(policy, profiles, pool=None):
    """Project cold and steady steps. Prefer a single device on noisy ties."""
    estimates = []
    schedule = make_schedule(policy._classes, policy.steps, policy.repeats, expected_steps=policy.expected_steps)
    for p in profiles:
        extra = policy.root_costs_seconds[pool.ranks[p["ranks"][0]].node_rank] if policy.root_costs_seconds else 0.
        if schedule is None:
            warm = p["step_seconds"][1:]
            typical = median(warm)
            deviation = median(abs(v - typical) for v in warm)
            projected = extra + p["setup_seconds"] + p["step_seconds"][0] + (policy.projected_steps - 1) * typical
            uncertainty = (policy.projected_steps - 1) * deviation
            details = dict(median_step_seconds=typical)
        else:
            duration, uncertainty, classes = project(schedule, p["step_seconds"])
            projected = extra + p["setup_seconds"] + duration
            details = dict(step_classes=classes)
        estimates.append(dict(**p, projected_seconds=projected, root_cost_seconds=extra,
                              uncertainty_seconds=uncertainty, **details))
    single = min((e for e in estimates if len(e["ranks"]) == 1), key=lambda e: e["projected_seconds"])
    best = single
    for e in estimates:
        if len(e["ranks"]) == 1:
            continue
        saving = single["projected_seconds"] - e["projected_seconds"]
        margin = max(policy.min_gain * single["projected_seconds"],
                     single["uncertainty_seconds"] + e["uncertainty_seconds"])
        if saving > margin and e["projected_seconds"] < best["projected_seconds"]:
            best = e
    return dict(baseline_rank=single["ranks"][0], selected_ranks=best["ranks"],
                reason="best_single_or_insufficient_gain" if best is single else "measured_group_gain",
                projected_saving_seconds=single["projected_seconds"] - best["projected_seconds"],
                steps=policy.steps, min_gain=policy.min_gain, candidates=estimates)


def _target_met(policy, pool, plan, row, elapsed):
    """A target can accept one candidate, never rank an incomplete trial."""
    _validated([row], [tuple(row["ranks"])], policy.repeats, policy.probe_window_steps)
    item, = _score(policy, [row], pool)["candidates"]
    cost = item["projected_seconds"]
    uncertainty = item["uncertainty_seconds"]
    target = plan["target"]
    extra = {}
    estimate = target.get("startup_seconds", 0.) + elapsed + cost + uncertainty
    if policy.local_budget_history:
        budget = next(p for p in plan["local_budget"]["candidates"] if p["ranks"] == row["ranks"])
        floor = budget["worker_floor_seconds"]
        extra["worker_floor_seconds"] = floor
        estimate = max(estimate, target.get("startup_seconds", 0.) + elapsed + floor + item["root_cost_seconds"])
    decision = "continue"
    if policy.probe_budget_seconds is not None and elapsed >= policy.probe_budget_seconds:
        decision = "over_budget"
    elif estimate <= policy.selection_target_seconds:
        decision = "accept"
    target["checks"].append(dict(**extra, ranks=row["ranks"], elapsed_seconds=elapsed,
                                         projected_seconds=cost, uncertainty_seconds=uncertainty,
                                         estimated_seconds=estimate, decision=decision))
    return decision == "accept"


def _rescore_profiles(policy, pool, trials, observations):
    """Require independent profiles to agree at this budget, including setup and root costs."""
    evidence = dict(runs=len(trials), source_steps=[steps for steps, _ in trials])
    if len(trials) < 2:
        return None, dict(evidence, reason="insufficient_profiles")
    scores = [_score(policy, trial["candidates"], pool) for _, trial in trials]
    selected = scores[0]["selected_ranks"]
    baseline = [scores[0]["baseline_rank"]]
    evidence.update(trial_winners=[s["selected_ranks"] for s in scores],
                    baseline_ranks=[s["baseline_rank"] for s in scores])
    if any(s["selected_ranks"] != selected or s["baseline_rank"] != baseline[0] for s in scores):
        return None, dict(evidence, reason="profile_disagreement")

    estimates = []
    for runs in zip(*(s["candidates"] for s in scores), strict=True):
        projections = [r["projected_seconds"] for r in runs]
        center = median(projections)
        spread = median(abs(t - center) for t in projections)
        entry = dict(ranks=runs[0]["ranks"], root_cost_seconds=runs[0]["root_cost_seconds"],
                     projected_seconds=center, trial_projected_seconds=projections, projection_mad_seconds=spread,
                     uncertainty_seconds=median(r["uncertainty_seconds"] for r in runs))
        estimates.append(entry)
        if (entry["ranks"] in (selected, baseline)
                and max(projections) - min(projections) > .15 * center):
            return None, dict(evidence, reason="projection_drift", unstable_ranks=entry["ranks"])

    # A stable budget-specific winner must also clear between-trial variation
    # in the paired saving. This is a conservative heuristic, not a confidence interval.
    single = next(e for e in estimates if e["ranks"] == baseline)
    best = next(e for e in estimates if e["ranks"] == selected)
    savings = [s["projected_saving_seconds"] for s in scores]
    saving = median(savings)
    spread = median(abs(v - saving) for v in savings)
    margin = max(policy.min_gain * single["projected_seconds"],
                 single["uncertainty_seconds"] + best["uncertainty_seconds"]) + spread
    evidence.update(paired_savings_seconds=savings, saving_mad_seconds=spread, required_saving_seconds=margin)
    if len(selected) > 1 and min(saving, single["projected_seconds"] - best["projected_seconds"]) <= margin:
        return None, dict(evidence, reason="uncertain_profile_gain")
    if len(selected) == 1:
        # _score ranks individual devices by point estimate. Even unanimous
        # votes can switch a zero-probe job to a CPU on a noisy near-tie.
        for other in estimates:
            if len(other["ranks"]) != 1 or other is best:
                continue
            gaps = [a - b for a, b in zip(other["trial_projected_seconds"],
                                          best["trial_projected_seconds"], strict=True)]
            gap = median(gaps)
            required = max(policy.min_gain * other["projected_seconds"],
                           other["uncertainty_seconds"] + best["uncertainty_seconds"])
            required += median(abs(t - gap) for t in gaps)
            if min(gap, other["projected_seconds"] - best["projected_seconds"]) <= required:
                return None, dict(evidence, reason="uncertain_single_gain", competing_ranks=other["ranks"],
                                  single_savings_seconds=gaps, required_single_saving_seconds=required)

    # Do not override a contrary same-budget comparison, even if it is
    # still too small to justify a recommendation on its own.
    charges = _root_charges(policy, pool)
    actual = {tuple(row["ranks"]): row["median_seconds"] + charges.get(row["ranks"][0], 0.)
              for row in observations if row["runs"]}
    if tuple(selected) in actual and min(actual.values()) < actual[tuple(selected)]:
        return None, dict(evidence, reason="contrary_training_times")
    return dict(baseline_rank=baseline[0], selected_ranks=selected, reason="consistent_calibrations",
                projected_saving_seconds=single["projected_seconds"] - best["projected_seconds"],
                steps=policy.steps, min_gain=policy.min_gain, candidates=estimates), dict(evidence, reason="accepted")


def _reuse_profiles(policy, pool, groups, history_key, history, plan, *, trials=None, cached=None):
    """Only independently completed trials can vote, even when a cache is present."""
    if not (policy.reuse_calibrations or policy.require_calibration_agreement):
        return None
    evidence = {}
    if policy.require_calibration_agreement:
        evidence["cache_status"] = "miss"
        if cached is not None:
            raw = [{k: row[k] for k in ("ranks", "setup_seconds", "step_seconds")}
                   for row in cached["candidates"]]
            matched = any(raw == trial["candidates"] for _, trial in trials)
            evidence.update(cache_status="matched" if matched else "unverified",
                            cache_selected_ranks=cached["selected_ranks"], cache_baseline_rank=cached["baseline_rank"])
    plan["profile_reuse"] = evidence
    if policy.max_probe_fraction is None or policy.probe_cost_seconds is not None:
        evidence.update(reason="explicit_probe_policy")
        return None
    if history["invalidate"] or history["reason"] not in ("no_history", "insufficient_evidence"):
        evidence.update(reason=history["reason"])
        return None
    if trials is None:
        from . import _selection_history
        trials = _selection_history.calibration_profiles(
            policy.history_dir, history_key, policy.projected_steps, groups, repeats=policy.repeats,
            min_gain=policy.min_gain,
            max_age_seconds=policy.max_age_seconds, probe_window_steps=policy.probe_window_steps,
            root_costs=_root_charges(policy, pool))
    decision, scoring = _rescore_profiles(policy, pool, trials, history["observations"])
    evidence.update(scoring)
    if evidence.get("cache_status") == "unverified" and len(trials) >= 2:
        evidence.update(reason="cache_not_in_history")
        return None
    if decision is not None:
        for veto in history.get("profile_vetoes", ()):
            if veto["ranks"] == decision["selected_ranks"]:
                evidence.update(reason="contrary_training_times", feedback=veto)
                return None
    return decision


def _sync(torch, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@contextmanager
def _probe_settings(torch, local):
    """Keep a local factory's thread and precision choices out of the next candidate."""
    if not local:
        yield
        return
    # The bound TrainingJob manages gradients and random streams. Avoid a
    # thread-pool rebuild when a replayable callback leaves its team intact.
    threads = torch.get_num_threads()
    dtype = torch.get_default_dtype()
    precision = torch.get_float32_matmul_precision()
    try:
        yield
    finally:
        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)
        if torch.get_default_dtype() != dtype:
            torch.set_default_dtype(dtype)
        if torch.get_float32_matmul_precision() != precision:
            torch.set_float32_matmul_precision(precision)


def measure_worker(ctx, policy, *args):
    """Run only on a candidate's ranks. Training workers get a separate Store namespace."""
    torch = require_torch()
    schedule = make_schedule(policy._classes, policy.steps, policy.repeats)
    indices = schedule["indices"] if schedule is not None else range(policy.repeats + 1)
    cutoff = None
    if policy.challenge_cutoff != "off":
        from ._challenge_cutoff import assess
        if ctx.world_size != 1 or ctx.membership.num_nodes != 1 or ctx.rank != 0:
            raise ValueError("Challenge cutoffs require a single inline worker")
        cutoff = ctx.membership.selection["_cutoff"]
        times = []
    checking = 0.
    started = time.perf_counter()
    with _probe_settings(torch, policy.local_single_trials), policy.probe(ctx, *args) as step:
        _sync(torch, ctx.device)
        ctx.store.set(f"ready/{ctx.rank}", b"1")
        ctx.store.wait([f"ready/{i}" for i in range(ctx.world_size)])
        elapsed = []
        start = None
        for position, i in enumerate(indices):
            if start is None:
                start = time.perf_counter()
            step(i)
            # Position zero is cold, even when later indices wrap to zero.
            if position % policy.probe_window_steps == 0:
                _sync(torch, ctx.device)
                end = time.perf_counter()
                elapsed.append(end - start)
                start = None
                if cutoff is not None and position + 1 < len(indices):
                    # Only a synchronized prefix can be abandoned. Always
                    # finish unwinding the disposable training context.
                    times.append(end - cutoff["start"])
                    decision = assess(policy, cutoff, elapsed, times[-1])
                    checking += time.perf_counter() - end
                    if decision["decision"] != "continue":
                        break
        if cutoff is not None:
            publishing = time.perf_counter()
        data = elapsed if cutoff is None else dict(windows=elapsed, times=times)
        ctx.store.set(f"elapsed/{ctx.rank}", json.dumps(data, allow_nan=False))
        if cutoff is not None:
            checking += time.perf_counter() - publishing
    # Selection still pays for decisions and publishing in full. The real
    # training job won't repeat them, so exclude them from modeled setup.
    ctx.store.set(f"runtime/{ctx.rank}", str(time.perf_counter() - started - checking))


def _trial_durations(policy, workers):
    """Charge each aligned window to its slowest rank, preserving the step budget."""
    width = policy.probe_window_steps
    expected = 1 + policy.repeats // width
    if not workers or any(type(times) is not list or len(times) != expected or not all(map(_duration, times))
                          for times in workers):
        raise ValueError("Invalid probe worker timings")
    totals = [max(t) for t in zip(*workers, strict=True)]
    if width == 1:
        return totals
    # Repeating each mean gives every window equal weight in the median
    # and MAD, while sum(step_seconds) still accounts for every update.
    durations = [totals[0]]
    for total in totals[1:]:
        durations.extend([total / width] * width)
    return durations


def _validated(rows, candidates, repeats, probe_window_steps=1):
    from ._selection_history import _valid_windows

    if not isinstance(rows, list) or len(rows) != len(candidates):
        raise ValueError("Incomplete device profile")
    for row, ranks in zip(rows, candidates):
        if (not isinstance(row, dict) or set(row) != {"ranks", "step_seconds", "setup_seconds"}
                or row["ranks"] != list(ranks) or any(type(i) is not int for i in row["ranks"])
                or not _duration(row["setup_seconds"]) or type(row["step_seconds"]) is not list
                or len(row["step_seconds"]) != repeats + 1 or not all(map(_duration, row["step_seconds"]))
                or not _valid_windows(row["step_seconds"], probe_window_steps)):
            raise ValueError("Invalid device profile")
    return rows


def _read(path, policy, candidates, *, metadata=None):
    try:
        item = json.loads(path.read_bytes())
        if (type(item) is dict and _duration(item.get("time"))
                and (not policy.check_cpu_load or item.get("cpu_load") == "clear-v1")
                and 0 <= time.time() - item["time"] <= policy.max_age_seconds):
            rows = _validated(item["profiles"], candidates, policy.repeats, policy.probe_window_steps)
            if metadata is not None:
                metadata["time"] = item["time"]
            return rows
    except (OSError, ValueError, KeyError, RecursionError):
        pass
    return None


def _write(path, rows, *, cpu_clear=False):
    tmp = None
    try:
        path.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
            tmp = Path(out.name)
            entry = dict(time=time.time(), profiles=rows)
            if cpu_clear:
                entry["cpu_load"] = "clear-v1"
            json.dump(entry, out, allow_nan=False)
        tmp.replace(path)
        return True
    except OSError:
        return False
    finally:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _link_version(policy, version, current):
    """Keep the first usable reference stable until material drift or expiry."""
    from . import _selection_link
    directory = policy.history_dir if policy.history_dir is not None else policy.cache_dir
    if directory is None:
        return version, "untracked"
    path = Path(directory) / "links" / (version + ".json")
    reason = "new"
    try:
        item = json.loads(path.read_bytes())
        if (isinstance(item, dict) and _duration(item.get("time"))
                and 0 <= time.time() - item["time"] <= policy.max_age_seconds):
            previous = item.get("profiles")
            if not _selection_link.changed(previous, current):
                return _digest((version, previous)), "stable"
            reason = "changed"
    except (OSError, ValueError, RecursionError):
        pass
    if not _write(path, current):
        reason = "unavailable"
    return _digest((version, current)), reason


def _named_group(pool, devices, root_node):
    if len(devices) != pool.num_nodes:
        raise ValueError("fixed_devices requires exactly one device per node")
    ranks = []
    for node, device in enumerate(devices):
        matches = [r.rank for r in pool.ranks if r.node_rank == node and r.device == device]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one {device} device on node {node}, got {len(matches)}")
        ranks.append(matches[0])
    if root_node is not None:
        if root_node >= len(ranks):
            raise ValueError("root_node is outside the registered topology")
        ranks.insert(0, ranks.pop(root_node))
    return tuple(ranks)


def observe_load(pool, scope, wait, phase):
    """Sample concurrently on all launchers. Exchange only aggregate utilization."""
    from . import _cpu_load
    keys = [f"selection/cpu_load/{phase}/{i}" for i in range(pool.num_nodes)]
    scope.set(keys[pool.node_rank], json.dumps(_cpu_load.observe(), allow_nan=False))
    wait(keys)
    hosts = [json.loads(scope.get(key)) for key in keys]
    if not all(_cpu_load.validate(row) for row in hosts):
        raise ValueError("Invalid CPU load observation")
    states = {row["status"] for row in hosts}
    status = next(s for s in ("busy", "unavailable", "uncertain", "clear") if s in states)
    return dict(status=status, hosts=hosts)


def _load_fallback(pool, policy, groups, load):
    # A pinned data owner cannot be moved, even if its CPU is busy.
    def priority(group):
        worker = pool.ranks[group[0]]
        node = worker.node_rank
        transfer = policy.root_costs_seconds[node] if policy.root_costs_seconds else 0.
        return transfer, worker.device == "cpu", load["hosts"][node]["status"] != "clear"
    return min((g for g in groups if len(g) == 1), key=priority)


def _bound_job(probe):
    if not isinstance(probe, MethodType):
        return None
    from .training import TrainingJob
    if isinstance(probe.__self__, TrainingJob) and probe.__func__ is TrainingJob.probe:
        return probe.__self__
    return None


def _resume_selection(pool, policy, roster, started):
    """Route a bound single-host TrainingJob without probing the wrong batch prefix."""
    job = _bound_job(policy.probe)
    if pool.num_nodes != 1 or job is None:
        return None
    spec = job.checkpoints
    if spec is None or not spec.resume or spec.allow_shrink:
        return None
    if job.steps != policy.steps:
        raise ValueError("AutoDevices.steps must match the total TrainingJob.steps on resume")
    from ._training_checkpoint import _resume_group
    skipped = {}
    ranks, cursor = _resume_group(job, pool, skipped=skipped)
    if policy.local_single_trials and len(ranks) != 1:
        raise ValueError("Multi-device checkpoints require cluster.launch without local_single_trials")
    if policy.accelerator_primary and pool.ranks[ranks[0]].device == "cpu":
        raise ValueError("Saved CPU checkpoint is incompatible with accelerator_primary")
    # max_candidates limits search, not the ranks needed by a saved model.
    # The worker revalidates the entire checkpoint, including restored state.
    # The generation actually loaded there may be older than this hint.
    report = dict(source="checkpoint", action="direct", reason="resume_topology",
                  selected_ranks=list(ranks), baseline_rank=None, candidates=[], roster=roster,
                  steps=policy.steps, checkpoint_cursor_hint=cursor, checkpoint_skipped_hint=skipped,
                  cache_written=False,
                  remaining_hint=remaining_work(policy._classes, cursor, policy.steps),
                  calibration_seconds=time.perf_counter() - started,
                  plan=dict(candidate_count=0, completed_candidates=0, probe_steps=0,
                            skip_reason="resume_topology"))
    return _subset(pool, ranks, report)


def _inline_precision(torch, ranks):
    """Identify launcher settings that can affect an in-process winner.

    Only read device types present in the pool. No context creation or
    device changes are necessary. Keep restricted runtimes in a distinct
    namespace if they cannot supply a precision setting.
    """
    try:
        devices = sorted({r.device.split(":")[0] for r in ranks})
        casts = [(kind, str(torch.get_autocast_dtype(kind))) for kind in devices
                 if torch.is_autocast_enabled(kind)]
        return (str(torch.get_default_dtype()), torch.get_float32_matmul_precision(),
                torch.is_autocast_cache_enabled(), casts)
    except (AttributeError, NotImplementedError, RuntimeError, TypeError):
        return None


def select(pool, policy, scope, run, wait, local_settings, *, preview=False):
    """One coordinator admits the same ranked subset everywhere, including idle hosts."""
    start = time.perf_counter()
    if policy.target_start_time is not None and not 0 <= start - policy.target_start_time < 1e20:
        raise ValueError("target_start_time must be a prior local perf_counter reading")
    if preview and pool.num_nodes != 1:
        raise ValueError("Device preview requires a single host")
    if policy.local_single_trials and pool.num_nodes != 1:
        raise ValueError("local_single_trials requires a single host")
    fixed = policy.fixed_ranks
    roster = [dict(rank=m.rank, node=m.node_rank, device=m.device) for m in pool.ranks]
    if fixed is None and policy.fixed_devices is None:
        resumed = _resume_selection(pool, policy, roster, start)
        if resumed is not None:
            if policy.root_node not in (None, 0) or len(policy.root_costs_seconds) > 1:
                raise ValueError("Checkpoint device policy does not match the single-host topology")
            if preview:
                return summarize(policy, resumed.selection, [], None, start)
            if policy.explain_selection:
                from ._selection_explanation import explain
                resumed.selection["explanation"] = explain(policy, resumed.selection)
            return resumed
    if policy.fixed_devices is not None:
        if policy.root_costs_seconds and len(policy.root_costs_seconds) != pool.num_nodes:
            raise ValueError("Supply one root cost per physical node")
        fixed = _named_group(pool, policy.fixed_devices, policy.root_node)
        groups, fallback, pruned = [fixed], None, 0
    else:
        groups, fallback, pruned = _shortlist(pool, policy)
    if fixed is not None and fixed not in groups:
        raise ValueError("fixed_ranks must identify an eligible shortlisted group in rank order")
    challenge = policy.local_trial_order == "challenge"
    if challenge and fixed is None and len(groups) > 2:
        raise ValueError("challenge requires exactly two eligible local devices")
    plan = _probe_plan(policy, len(groups))
    if policy.target_start_time is not None:
        plan["target"]["startup_seconds"] = start - policy.target_start_time
    schedule = plan.get("step_cycle")
    covered = schedule is None or schedule["covered"]
    if pool.node_rank == 0 and fixed is None and policy.probe_payback != "optimistic" and policy.history_dir is None:
        raise ValueError(f"probe_payback={policy.probe_payback!r} requires history_dir on node 0")
    if len(groups) == 1 and fixed is None:
        extra = {}
        if (policy.accelerator_primary or policy.local_single_trials or policy.probe_payback != "optimistic"
                or policy.expected_steps is not None):
            plan.update(skip_reason="only_eligible_group", candidate_count=1, pruned_candidates=pruned,
                        completed_candidates=0, probe_steps=0, overrun_seconds=0.)
            extra["plan"] = plan
        only = dict(source="only_device", action="direct", selected_ranks=list(groups[0]),
                    baseline_rank=groups[0][0], candidates=[], roster=roster, calibration_seconds=0., **extra)
        if policy.explain_selection and not preview:
            from ._selection_explanation import explain
            only["explanation"] = explain(policy, only, fallback)
        return summarize(policy, only, groups, fallback, start) if preview else _subset(pool, groups[0], only)
    node = pool.node_rank
    # Never share the hardware inventory itself. Include each host's software and team limits.
    torch = require_torch()
    runtime = None
    # A coordinator can cache decisions even when helpers have no local
    # storage configured. Each host must then contribute its runtime.
    if pool.num_nodes > 1 or policy.history_dir is not None or policy.cache_dir is not None:
        from ._experiment_context import context_key
        runtime = context_key(policy.workload, "device-selection-v4")
        if policy.inline_single and pool.num_nodes == 1:
            runtime = _digest((runtime, "inline-precision-v1", _inline_precision(torch, pool.ranks)))
    signature = _digest((detect_environment(), torch.version.git_version, torch.get_num_threads(),
                         local_settings, policy.local_workload, runtime))
    scope.set(f"selection/host/{node}", signature)
    keys = [f"selection/host/{i}" for i in range(pool.num_nodes)]
    wait(keys)
    link = None
    if policy.check_links and pool.num_nodes > 1:
        from . import _selection_link
        link = _selection_link.observe(scope, node, pool.num_nodes)
        if policy.check_cpu_load and pool.num_nodes > 2:
            # The coordinator probes peers in sequence. The first peer
            # must not sample while the last link is still being measured.
            if node == 0:
                scope.set("selection/link/finished", b"1")
            else:
                wait(["selection/link/finished"])
    load = observe_load(pool, scope, wait, "start") if policy.check_cpu_load else None
    blocked = load is not None and load["status"] != "clear"
    cache = None
    cached = None
    cache_metadata = {}
    history = None
    history_key = None
    replayed = None
    trials = None
    payback_samples = None
    target_timings = {}
    manual_timings = {}
    fallback_timings = {}
    errors = {}
    costs = []
    if node == 0:
        if policy.require_calibration_agreement and policy.history_dir is None and fixed is None:
            raise ValueError("require_calibration_agreement requires history_dir on node 0")
        history_groups = groups
        if policy.fixed_devices is not None and policy.history_dir is not None and not blocked:
            history_groups = _named_history_groups(pool, policy, groups)
        version = _digest(("v4", [scope.get(k).decode() for k in keys], pool.ranks, pool._native_libuv,
                           policy.workload, policy.repeats, policy.inline_single, history_groups))
        if policy.local_single_trials:
            # max_candidates can produce an identical roster of spawned
            # probes. Never share estimates with that different runtime.
            version = _digest((version, "local-single-trials-v1"))
            # First use can change device setup and cold-step time. Keep
            # reordered measurements distinct even with identical ranks.
            # A challenge can consume a complete registered comparison
            # but can never publish one, even if the target is missed.
            if policy.local_trial_order == "cpu_first":
                version = _digest((version, policy.local_trial_order))
        if policy.accelerator_primary:
            version = _digest((version, "accelerator-primary-v1"))
        if policy.probe_window_steps > 1:
            # Short workloads may wrap within a window. Reuse only when
            # probes had access to the same number of distinct updates.
            version = _digest((version, "probe-window-v1", policy.probe_window_steps,
                               min(policy.steps, policy.repeats + 1)))
        elif schedule is None:
            # Legacy per-step cache keys cannot tell whether a probe wrapped.
            # Invalidate them even for full-length jobs.
            version = _digest((version, "probe-span-v1"))
        if schedule is not None:
            # Counts change with the budget. Reweight the same observed
            # steps, but never transfer timings to a different sample.
            if policy.step_cycle:
                version = _digest((version, "cycle-v1", policy.step_cycle, schedule["indices"]))
            else:
                version = _digest((version, "finite-v1", _bound_job(policy.probe)._plan_digest, schedule["indices"]))
        if link is not None and blocked:
            link_status = "cpu_load"
        elif link is not None:
            version, link_status = _link_version(policy, version, link)
        if covered and not blocked and policy.cache_dir is not None and fixed is None:
            # Keep SQLite failure and drift barriers shared across lengths.
            # Raw timing files alone must distinguish repeated prefixes.
            cache_key = version
            if schedule is None and policy.probe_window_steps == 1 and policy.steps <= policy.repeats:
                cache_key = _digest((version, "wrapped-prefix", policy.steps))
            cache = Path(policy.cache_dir) / (cache_key + ".json")
            rows = _read(cache, policy, groups, metadata=cache_metadata)
            if rows is not None:
                cached = _score(policy, rows, pool)
        if not blocked and policy.history_dir is not None:
            from . import _selection_history
            history_key = _digest((version, policy.root_costs_seconds))
            if policy.check_cpu_load:
                history_key = _digest((history_key, "cpu-clear-v1"))
            settings = dict(min_gain=policy.min_gain, max_age_seconds=policy.max_age_seconds,
                            cached_winner=cached["selected_ranks"] if cached else None,
                            reuse_first_batch=policy.reuse_first_batch)
            if policy.require_calibration_agreement:
                settings["strict_cache"] = True
            if policy.local_fallback is not None and fixed is None:
                settings["manual_timings"] = manual_timings
                if policy.local_fallback == "interval":
                    settings["fallback_timings"] = fallback_timings
            if any(policy.root_costs_seconds):
                settings["root_costs"] = _root_charges(policy, pool)
            if cache_metadata:
                settings["cached_at"] = cache_metadata["time"]
            # Compare actual runs of the projected length. The failure and
            # drift barriers still cover all budgets for the workload.
            args = (policy.history_dir, history_key, policy.projected_steps, history_groups)
            guard_start = (policy.guard_probe_budget and policy.probe_budget_seconds
                           and policy.steps > policy.repeats and policy.probe_cost_seconds is None
                           and not plan["skip_reason"])
            # A prior failure can invalidate a cache even after remeasurement
            # elsewhere. Fetch costs from the same snapshot in that case too.
            local_costs = policy.local_budget_history and fixed is None and not plan["skip_reason"]
            if local_costs and policy.selection_target_seconds is not None:
                settings["target_timings"] = target_timings
            if local_costs or (fixed is None and policy.probe_payback != "optimistic" and not plan["skip_reason"]
                               and policy.probe_cost_seconds is None and policy.max_probe_fraction is not None):
                if policy.probe_payback in ("robust", "observed"):
                    settings["errors"] = errors
                if policy.probe_payback == "observed" and not policy._classes:
                    settings["observed"] = True
                history, payback_samples = _selection_history.inspect_calibration_samples(
                    *args, repeats=policy.repeats, probe_window_steps=policy.probe_window_steps, **settings)
                trials = _selection_history._independent_profiles(payback_samples)
                if guard_start:
                    costs = [(length, trial["seconds"]) for length, trial in payback_samples]
            elif fixed is None and (policy.reuse_calibrations or policy.require_calibration_agreement or guard_start):
                # Zero-budget reuse still needs the complete profiles. Keep
                # the vetoes, vote and preview on a single history snapshot.
                history, trials, recent_costs = _selection_history.inspect_with_calibrations(
                    *args, repeats=policy.repeats, age_from_probe=bool(guard_start),
                    probe_window_steps=policy.probe_window_steps, **settings)
                if guard_start:
                    costs = recent_costs
            else:
                history = _selection_history.inspect(*args, **settings)
            if history.get("discard_cache") or (history["invalidate"] and not policy.require_calibration_agreement):
                cached = None
        if policy.local_fallback is not None and fixed is None and not blocked:
            from ._local_budget import choose_fallback
            fallback, plan["local_fallback"] = choose_fallback(
                policy, pool, groups, fallback, history, manual_timings, covered=covered,
                fallback_timings=fallback_timings)
        if fixed is not None:
            mode = b"manual"
        elif blocked:
            mode = b"measured" if policy.max_probe_fraction is None and not plan["skip_reason"] else b"load"
        elif history and history["recommended_ranks"] and not history["invalidate"]:
            mode = b"history"
        elif cached is not None and not policy.require_calibration_agreement:
            mode = b"cache"
        elif not covered:
            mode = b"budget"
        else:
            replayed = _reuse_profiles(policy, pool, groups, history_key, history, plan, trials=trials, cached=cached)
            if replayed is not None:
                mode = b"profiles"
            else:
                # The price of a two-device comparison cannot price a
                # single challenge. Its own guard can use device costs.
                if history and not history["invalidate"] and not challenge:
                    if (preview and trials is None and not plan["skip_reason"]
                            and policy.probe_cost_seconds is None and policy.max_probe_fraction is not None):
                        # Keep the rows backing the normal cost lookup so the
                        # preview can itemize the very same paired estimates.
                        trials = _selection_history.calibration_profiles(
                            policy.history_dir, history_key, policy.projected_steps, groups, repeats=policy.repeats,
                            min_gain=policy.min_gain,
                            max_age_seconds=policy.max_age_seconds, probe_window_steps=policy.probe_window_steps,
                            root_costs=_root_charges(policy, pool))
                    _apply_cost_history(policy, pool, history_key, groups, fallback, plan, snapshot=trials,
                                        payback_samples=payback_samples, errors=errors)
                    # A full historical comparison may cost more than the
                    # single next probe needed to satisfy a local target.
                    if not _price_next_only(policy):
                        _guard_start(plan, costs)
                mode = b"budget" if plan["skip_reason"] else b"measured"
        scope.set("selection/mode", mode)
    wait(["selection/mode"])
    source = scope.get("selection/mode").decode()
    saved = False
    completed = 0
    attempted = False
    if source == "measured":
        rows = [None] * len(groups)
        after = None
        if policy.local_budget_history or policy.local_probe_reserves:
            from ._local_budget import evidence
            samples = payback_samples if policy.local_budget_history else None
            plan["local_budget"] = evidence(policy, pool, groups, samples or (), target_timings)
        if node == 0 and (policy.probe_budget_seconds or policy.selection_target_seconds is not None):
            plan["probe_timing"] = []
            if policy.guard_probe_budget:
                method = "local_candidates" if "local_budget" in plan else "fastest_completed"
                plan["budget_guard"] = dict(method=method, checks=[])
        order = list(range(len(groups)))
        if challenge:
            other, = [i for i in order if groups[i] != fallback]
            order = [other]
            plan["challenge_ranks"] = list(groups[other])
            if "local_budget" in plan:
                items = plan["local_budget"]["candidates"]
                plan["local_budget"]["candidates"] = [items[other]]
        elif policy.local_trial_order == "cpu_first":
            order.sort(key=lambda i: pool.ranks[groups[i][0]].device != "cpu")
        for idx, position in enumerate(order):
            ranks = groups[position]
            report = dict(source="probe", selected_ranks=list(ranks), roster=roster)
            candidate = _subset(pool, ranks, report)
            phase = f"selection/trial/{idx}"
            if policy.probe_budget_seconds is not None or policy.guard_challenge_target:
                # One clock decides for all launchers. Never kill a user
                # callback mid-update or cache an incomplete comparison.
                if node == 0:
                    elapsed = time.perf_counter() - start
                    budget = policy.probe_budget_seconds
                    if policy.guard_challenge_target and (budget is None or elapsed < budget):
                        from ._local_budget import check_challenge
                        plan["skip_reason"] = check_challenge(policy, plan, elapsed)
                    admitted = not plan["skip_reason"] and (
                        budget is None or _admit_trial(plan, elapsed, len(order) - idx))
                    scope.set(phase + "/go", b"1" if admitted else b"0")
                wait([phase + "/go"])
                if scope.get(phase + "/go") != b"1":
                    # A forced probe can exhaust its budget before or during
                    # calibration. Keep the original load-aware fallback.
                    source = "load" if blocked else "budget"
                    plan["skip_reason"] = plan["skip_reason"] or "seconds_budget_exhausted"
                    break
            if preview:
                source = "pending"
                break
            cutoff = None
            if policy.challenge_cutoff != "off":
                from ._challenge_cutoff import context, decode
                cutoff = report["_cutoff"] = context(plan, start)
            clock = time.perf_counter()
            if policy.probe_budget_seconds is None and not policy.guard_challenge_target:
                elapsed = clock - start
            after = None  # Any new work needs its own final load observation.
            attempted = True
            execution = run(candidate, phase)
            scope.set(f"{phase}/host/{node}", str(time.perf_counter() - clock))
            done = [f"{phase}/host/{i}" for i in range(pool.num_nodes)]
            wait(done)
            if node != 0:
                completed += 1
            else:
                # Charge the budget for process startup (if any), teardown and
                # the wait for other launchers, including an idle coordinator.
                end = time.perf_counter()
                trial_wall = end - clock
                workers = [json.loads(scope.get(f"{phase}/workers/elapsed/{i}")) for i in range(len(ranks))]
                if cutoff is None:
                    durations = _trial_durations(policy, workers)
                else:
                    payload, = workers
                    durations, detail = decode(policy, cutoff, payload, clock - start, end - start)
                    plan["probe_cutoff"] = detail
                if policy.inline_single and len(ranks) == pool.num_nodes == 1:
                    # Model work inside the trainer without child process overhead.
                    wall = float(scope.get(f"{phase}/workers/runtime/0"))
                else:
                    wall = max(float(scope.get(done[m.node_rank])) for m in candidate.ranks)
                if "probe_timing" in plan:
                    trial = dict(ranks=list(ranks), elapsed_before_seconds=elapsed,
                                 wall_seconds=trial_wall, modeled_seconds=wall, step_seconds=list(durations))
                    if cutoff is not None:
                        # Admission can precede dispatch by a synchronization.
                        trial["trial_started_seconds"] = clock - start
                        if not sum(durations) - 1e-8 <= wall <= trial_wall + 1e-8:
                            raise ValueError("Inconsistent local challenge runtime")
                    if policy.explain_selection and pool.num_nodes == 1 and execution in ("inline", "spawn"):
                        trial["execution"] = execution
                    if cutoff is not None and detail["reason"]:
                        # Keep this prefix out of all complete-trial paths,
                        # including target checks and the calibration cache.
                        plan["partial_probe"] = trial
                        plan["skip_reason"] = detail["reason"]
                        source = "budget"
                        break
                    plan["probe_timing"].append(trial)
                completed += 1
                # Report actual dispatch order, but retain canonical rank
                # order for scoring, SQLite records and cache validation.
                rows[position] = dict(ranks=list(ranks), step_seconds=durations,
                                      setup_seconds=max(1e-9, wall - sum(durations)))
                if (policy.selection_target_seconds is not None and policy.max_probe_fraction is not None
                        and completed < len(groups)
                        and _target_met(policy, pool, plan, rows[position], time.perf_counter() - start)):
                    # A post-probe sample can consume either remaining
                    # budget. Include it before accepting the device.
                    if load is not None and not blocked:
                        after = observe_load(pool, scope, wait, "after_probe")
                        plan["target"]["checks"].pop()
                        accepted = _target_met(policy, pool, plan, rows[position], time.perf_counter() - start)
                        if after["status"] != "clear":
                            plan["target"]["checks"][-1]["decision"] = "load"
                            source = "load"
                            break
                        if not accepted:
                            continue
                    source = "target"
                    break
        if challenge and source == "measured":
            # The challenger failed its own target. Do not put a partial
            # row through scoring, cache publication or history voting.
            source = "budget"
            plan["skip_reason"] = ("seconds_budget_exhausted"
                                   if plan["target"]["checks"][-1]["decision"] == "over_budget"
                                   else "challenge_target_missed")
        if attempted and load is not None and not blocked:
            if after is None:
                after = observe_load(pool, scope, wait, "after_probe")
            load["after_probe"] = after
            if after["status"] != "clear":
                # Never publish a calibration whose environment changed.
                cache = history = history_key = None
                # A forced but unfinished comparison cannot override the
                # latest load observation when choosing its fallback host.
                if source == "budget" or policy.max_probe_fraction is not None:
                    source = "load"
        if node == 0 and source == "measured":
            _validated(rows, groups, policy.repeats, policy.probe_window_steps)
            if cache is not None:
                saved = _write(cache, rows, cpu_clear=policy.check_cpu_load)
    if node == 0:
        if source == "pending":
            decision = dict(selected_ranks=None, baseline_rank=None, candidates=[], reason="probe_required",
                            steps=policy.steps)
        elif source == "manual":
            decision = dict(selected_ranks=list(fixed), baseline_rank=None, candidates=[],
                            reason="explicit_group", steps=policy.steps)
        elif source == "target":
            decision = dict(selected_ranks=plan["target"]["checks"][-1]["ranks"],
                            baseline_rank=None, candidates=[], reason="selection_target_met", steps=policy.steps)
        elif source == "load":
            observed = load.get("after_probe", load)
            plan.pop("local_fallback", None)
            fallback = _load_fallback(pool, policy, groups, observed)
            decision = dict(selected_ranks=list(fallback),
                            baseline_rank=None, candidates=[], reason="cpu_" + observed["status"], steps=policy.steps)
        elif source == "budget":
            decision = dict(selected_ranks=list(fallback), baseline_rank=None, candidates=[],
                            reason=plan["skip_reason"], steps=policy.steps, probe_steps=plan["probe_steps"])
        elif source == "history":
            decision = dict(selected_ranks=history["recommended_ranks"], baseline_rank=None, candidates=[],
                            reason=history["reason"], steps=policy.steps)
        elif source == "profiles":
            decision = replayed
        else:
            decision = cached if source == "cache" else _score(policy, rows, pool)
        if history is not None:
            decision.update(history=history, history_key=history_key)
            if policy.reuse_first_batch and source != "pending":
                _attach_partition(decision, history)
        if link is not None:
            decision.update(link=link, link_status=link_status)
        if load is not None:
            decision["cpu_load"] = load
        duration = time.perf_counter() - start
        plan.update(completed_candidates=completed, pruned_candidates=pruned, candidate_count=len(groups),
                    overrun_seconds=max(0., duration - policy.probe_budget_seconds)
                    if policy.probe_budget_seconds is not None and attempted else 0.)
        decision.update(roster=roster, source=source, cache_written=saved, plan=plan,
                        action={"cache": "reuse", "history": "reuse", "profiles": "reuse", "measured": "probe", "pending": "probe",
                                "budget": "direct", "manual": "direct", "load": "direct", "target": "direct"}[source],
                        calibration_seconds=duration)
        if preview or policy.explain_selection:
            scores = []
            if history and not history["invalidate"] and covered and fixed is None:
                scores = [_score(policy, t["candidates"], pool) for _, t in (payback_samples or trials or [])]
            if blocked:
                fallback = _load_fallback(pool, policy, groups, load)
            if preview:
                return summarize(policy, decision, groups, fallback, start, scores=scores)
            from ._selection_explanation import explain
            decision["explanation"] = explain(policy, decision, fallback if fixed is None else None, scores)
        scope.set("selection/decision", json.dumps(decision, allow_nan=False))
    wait(["selection/decision"])
    decision = json.loads(scope.get("selection/decision"))
    ranks = decision["selected_ranks"]
    if tuple(ranks) not in groups or any(type(i) is not int for i in ranks):
        raise ValueError("Invalid selected device group")
    return _subset(pool, ranks, decision)


def skipped_history(decision):
    """Explain a coordinator-side veto without touching storage."""
    load = decision.get("cpu_load", {})
    reason = "only_device" if decision["source"] == "only_device" else "no_history_key"
    for phase, sample in (("start", load), ("after_probe", load.get("after_probe", {})),
                          ("after_training", load.get("after_training", {}))):
        if sample.get("status") and sample["status"] != "clear":
            reason = f"cpu_{phase}_{sample['status']}"
            break
    return dict(status="skipped", reason=reason, full_calibration=False)


def record_result(policy, decision, started, error=None, first_batch=None, *, finished=None):
    """Persist timings only after the real group finishes, outside the measured work."""
    if started is None or not decision or "history_key" not in decision:
        return
    from . import _selection_history
    ranks = decision["selected_ranks"]
    prediction = next((p["projected_seconds"] for p in decision["candidates"] if p["ranks"] == ranks), None)
    if decision["source"] == "history":
        prediction = next((p["median_seconds"] for p in decision["history"]["observations"]
                           if p["ranks"] == ranks), None)
    if policy.projected_steps != policy.steps:
        # Reaching the cap instead of stopping early is not evidence of
        # device drift. Only like-for-like forecasts enter that comparison.
        prediction = None
    hint = decision.get("partition_hint")
    if (hint and first_batch and first_batch.get("partition_applied") is True
            and first_batch.get("allocations") == hint["allocations"]):
        first_batch = dict(first_batch, reference=hint["reference"])
    calibration = None
    if decision["source"] == "measured" and error is None:
        rows = [{k: p[k] for k in ("ranks", "setup_seconds", "step_seconds")} for p in decision["candidates"]]
        plan = decision.get("plan", {})
        if (plan.get("candidate_count") == plan.get("completed_candidates") == len(rows)
                and all(len(p["step_seconds"]) == policy.repeats + 1 for p in rows)):
            calibration = _selection_history._calibration(
                dict(seconds=decision["calibration_seconds"], candidates=rows), _selection_history._ranks(ranks),
                probe_window_steps=policy.probe_window_steps)
    elapsed = (time.perf_counter() if finished is None else finished) - started
    timing = {}
    if calibration is not None and policy.explain_selection and not policy._classes:
        detail = decision.get("explanation", {})
        actual = detail.get("actual", {})
        if (detail.get("comparison_status") == "components" and actual.get("steps") == policy.steps
                and actual.get("elapsed_seconds") == elapsed and policy.projected_steps == policy.steps):
            timing["training_seconds"] = actual.get("training_seconds")
    # A fallback may be a consequence of earlier timings, including when
    # it agrees with the default. Never count its success as another vote.
    source = decision["source"]
    if source == "budget" and (policy.local_fallback is not None or policy.local_trial_order == "challenge"):
        source = "fallback"
    saved = _selection_history.record(policy.history_dir, decision["history_key"], policy.steps, ranks,
                                      source=source, elapsed_seconds=elapsed,
                                      predicted_seconds=prediction, error=error, first_batch=first_batch,
                                      calibration=calibration, **timing)
    return dict(status="recorded" if saved else "failed", reason="committed" if saved else "storage_error",
                full_calibration=saved and calibration is not None and policy.steps > policy.repeats)


def _matches_training_job(probe, steps):
    """Recognize only the standard training recipe, not wrappers or subclasses."""
    from .training import TrainingJob
    job = _bound_job(probe)
    return type(job) is TrainingJob and job.steps == steps


def _named_history_groups(pool, policy, groups):
    """Match fixed_ranks controls without expanding the actual manual launch."""
    if pool.num_nodes != 1 or not _matches_training_job(policy.probe, policy.steps):
        return groups
    checkpoints = policy.probe.__self__.checkpoints
    if checkpoints is not None and checkpoints.resume:
        return groups
    # Automatic single-host selection must reserve every singleton. An
    # undersized cap cannot invalidate an otherwise valid explicit device.
    if policy.max_candidates is not None and policy.max_candidates < len(pool.ranks):
        return groups
    candidates, _, _ = _shortlist(pool, policy)
    return candidates if groups[0] in candidates else groups
