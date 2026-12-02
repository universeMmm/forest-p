"""Capture the default learner, then isolate its route choices at identical GPU boundaries."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
from unittest.mock import patch


def digest(value):
    return sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def capture_metadata(metadata):
    """Normalize JSON types and omit the machine-local import location."""
    return json.loads(json.dumps({k: v for k, v in metadata.items() if k != "forest_p_module"}))


def operator_implementation_hash(source):
    """Pin operator math and eligibility while allowing trailing learner metadata."""
    import ast

    module = ast.parse(source)
    module.body = [node for node in module.body if not (isinstance(node, ast.FunctionDef)
                                                        and node.name == "_route")]
    details = {"gelu_mlp": ("up_weight", "down_weight"), "residual_rms_norm": ("residual", "weight")}
    for call in ast.walk(module):
        if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != "_route"
                or len(call.args) != 5 or not isinstance(call.args[0], ast.Constant)):
            continue
        names = tuple(arg.id if isinstance(arg, ast.Name) else None for arg in call.args[3:])
        if names == details.get(call.args[0].value):
            del call.args[3:]
    return sha256(ast.dump(module).encode()).hexdigest()


def checked_steps(capture):
    record = capture["matched"]
    rows = record["steps"]
    if (capture["arm"] != "capture" or len(rows) != capture["steps"]
            or digest([r["calls"] for r in rows]) != record["route_sha256"]
            or digest([r["timing"] for r in rows]) != record["timing_sha256"]):
        raise ValueError("Invalid live capture or trace digest")
    return rows


def validate_policy_builds(timing_capture, route_capture, *, kernel_files=()):
    """Pin paired inputs, runtime and all code outside the experimental factors."""
    for key in ("seed", "steps", "tail_steps", "batch", "sequence_length", "model_source_sha256",
                "initial_weights_sha256", "final_sampler_sha256", "corpus_sha256", "precision",
                "parameter_count", "forest_p_enabled", "compiled", "lr", "optimizer", "fused",
                "external_sync_steps", "validation_path"):
        if route_capture[key] != timing_capture[key]:
            raise ValueError(f"Previous policy capture differs in {key}")
    # Earlier captures used the legacy layout and did not request foreach on MPS.
    for key, default in (("norm_layout", "legacy"), ("foreach", False)):
        if route_capture.get(key, default) != timing_capture.get(key, default):
            raise ValueError(f"Previous policy capture differs in {key}")
    if capture_metadata(route_capture["metadata"]) != capture_metadata(timing_capture["metadata"]):
        raise ValueError("Previous policy capture differs in device or runtime metadata")
    policy = {"_orchestration.py", "_drift.py", "_automatic_training.py"}
    routes_source, timing_source = (r["package_source_sha256"] for r in (route_capture, timing_capture))
    if routes_source.get("_torch_ops.py") != timing_source.get("_torch_ops.py"):
        implementation = timing_capture.get("operator_implementation_sha256")
        if not implementation or implementation != route_capture.get("operator_implementation_sha256"):
            raise ValueError("Previous policy capture differs in operator implementation or eligibility")
        policy.add("_torch_ops.py")
    for key in (set(routes_source) | set(timing_source)) - policy - set(kernel_files):
        if routes_source.get(key) != timing_source.get(key):
            raise ValueError(f"Previous policy capture differs in kernel or package source: {key}")


def previous_choices(timing_capture, route_capture):
    """Use actual older choices on the current capture's GPU event/sync schedule."""
    validate_policy_builds(timing_capture, route_capture)
    merged = []
    for step, (current, old) in enumerate(zip(checked_steps(timing_capture), checked_steps(route_capture)), 1):
        if [name for name, _ in current["calls"]] != [name for name, _ in old["calls"]]:
            raise ValueError(f"Previous policy has different eligible operators at step {step}")
        if current.get("workload") != old.get("workload"):
            raise ValueError(f"Previous policy has a different workload at step {step}")
        merged.append(dict(current, calls=old["calls"]))
    return merged


def variable_decisions(rows, batches, policy, layers, *, norm_layout="legacy"):
    """Translate per-workload decision counters into physical optimizer updates."""
    from collections import defaultdict

    expected = dict(packed_causal_attention=layers, residual_rms_norm=layers, gelu_mlp=layers)
    if norm_layout in ("chain", "combined"):
        expected["residual_rms_norm"] += layers
    if norm_layout in ("standalone", "combined"):
        expected["rms_norm"] = 1 if norm_layout == "combined" else layers + 1
    visits = defaultdict(list)
    by_length = {}
    if len(rows) != len(batches):
        raise ValueError("Mismatch between route and input traces")
    for step, (row, batch) in enumerate(zip(rows, batches), 1):
        size = batch["sequence_length"]
        calls = row["calls"]
        eligible = Counter(name for name, _ in calls)
        if any(n != expected.get(name) for name, n in eligible.items()):
            raise ValueError(f"Unexpected TinyDecoder call count at step {step}")
        counts = by_length.setdefault(size, {name: dict(fused=0, native_eligible=0, native_ineligible=0)
                                             for name in expected})
        for name, total in expected.items():
            counts[name]["native_ineligible"] += total - eligible[name]
        for name, fused in calls:
            counts[name]["fused" if fused else "native_eligible"] += 1
        # The first optimizer update discovers the device; policy counters start
        # on subsequent eligible updates and are local to that workload.
        if step > 1 and row["workload"] is not None:
            visits[row["workload"]].append(step)

    decisions = []
    learned = {}
    awaiting = {}
    profiles = []
    workloads = {w["workload"]: w for w in policy["workloads"]}
    if set(workloads) != set(visits):
        raise ValueError("Capture report and physical workload traces differ")
    for label, occurrences in visits.items():
        workload = workloads[label]
        if len(occurrences) != workload["steps"]:
            raise ValueError(f"Missing or evicted updates for workload {label}")
        # The production report keeps a bounded history. For this measurement
        # every eligible operator must still have its first decision available.
        history = workload["decisions"]
        if len(history) == 64:
            raise ValueError("Workload decision history may be truncated")
        by_visit = defaultdict(list)
        for decision in history:
            by_visit[decision["step"]].append(decision)
        selected = {name: "fused" for name in workload["selected"]}
        decisions_seen = set()
        locally_compared = set()
        size = batches[occurrences[0] - 1]["sequence_length"]
        for local_step, step in enumerate(occurrences, 1):
            calls = rows[step - 1]["calls"]
            tried = set()
            for name, fused in calls:
                actual = "fused" if fused else "native"
                key = (label, name)
                if actual != selected[name]:
                    tried.add(name)
                elif key in awaiting:
                    awaiting.pop(key)["first_used_step"] = step
            for name in tried:
                learned.setdefault(name, []).append(step)
            for decision in by_visit[local_step]:
                name = decision["operator"]
                if decision["previous"] != selected[name]:
                    raise ValueError(f"Discontinuous {name} route history at update {step}")
                changed = decision["selected"] != selected[name]
                inherited = decision["reason"] == "neighbor"
                entry = dict(physical_step=step, workload_step=local_step, sequence_length=size,
                             operator=name, reason=decision["reason"], first=name not in decisions_seen,
                             local_comparison=not inherited,
                             first_local_comparison=not inherited and name not in locally_compared,
                             previous=selected[name], selected=decision["selected"], changed=changed)
                if inherited:
                    if decision["valid_pairs"] != 0:
                        raise ValueError("Borrowed evidence cannot be a local timing pair")
                    entry["source_length"] = decision["source_length"]
                else:
                    locally_compared.add(name)
                if changed:
                    entry["first_used_step"] = None
                    awaiting[label, name] = entry
                decisions.append(entry)
                decisions_seen.add(name)
                selected[name] = decision["selected"]
        if selected != workload["selected"]:
            raise ValueError(f"Final choices differ for {label}")
        profiles.append(dict(sequence_length=size, eligible_steps=len(occurrences),
                             first_observed_step=occurrences[0], final_choices=selected,
                             without_completed_comparison=sorted(selected.keys() - locally_compared)))
    challenger_steps = sorted({step for steps in learned.values() for step in steps})
    return dict(decisions=sorted(decisions, key=lambda d: d["physical_step"]),
                profiles=sorted(profiles, key=lambda p: p["sequence_length"]),
                challenger_steps=challenger_steps,
                challenger_steps_by_operator={k: sorted(v) for k, v in learned.items()},
                calls_by_sequence_length=by_length)


class MatchedRoutes:
    """Eager, single-device benchmark instrumentation, installed only during training."""

    retain_policy_events = False

    def __init__(self, device, optimizer, arm, plan=None, *, variable_lengths=False):
        self.device = device
        self.optimizer = optimizer
        self.arm = arm
        self.plan = plan
        self.steps = []
        self.calls = []
        self.timing = []
        self.boundary = None
        self.events = []
        self.variable_lengths = variable_lengths

    def begin(self, step):
        self.step = step
        self.calls = []
        self.timing = []
        self.boundary = None
        self.workload = None

    def end(self):
        if self.variable_lengths and self.step % 8 == 0:
            # A changing workload can legitimately produce no drift markers:
            # record a separate, common event after the entire training step.
            self.events.append(self.record(self.device))
            self.timing.append(["after_step", "event"])
        row = dict(calls=self.calls, timing=self.timing)
        if self.variable_lengths:
            row["workload"] = self.workload
        if self.plan is not None:
            expected = self.plan[self.step - 1]
            if (self.timing != expected["timing"] or len(self.calls) != len(expected["calls"])
                    or row.get("workload") != expected.get("workload")):
                raise ValueError(f"Timing or dispatch count diverged from capture at step {self.step}")
        self.steps.append(row)

    @contextmanager
    def instrument(self):
        from forest_p import _drift, _orchestration, _torch_ops

        route = _torch_ops._route
        sync = _orchestration._synchronize
        record = _drift._record
        self.record = record

        def barrier(device):
            sync(device)
            self.timing.append([self.boundary, "sync"])

        def marker(device):
            event = record(device)
            self.timing.append([self.boundary, "event"])
            return event

        def replay_timing():
            for phase, action in self.plan[self.step - 1]["timing"]:
                if phase == self.boundary:
                    if action == "sync":
                        barrier(self.device)
                    elif action == "event":
                        self.events.append(marker(self.device))
                    else:
                        raise ValueError(f"Unknown timing action {action}")

        def dispatch(name, tensor, parameter=None, *details):
            index = len(self.calls)
            if self.variable_lengths and index == 0:
                self.workload = f"{name} {tuple(tensor.shape)} {tensor.dtype}"
            self.boundary = index
            if self.plan is None:
                chosen = route(name, tensor, parameter, *details)
            else:
                expected_name, learned = self.plan[self.step - 1]["calls"][index]
                if name != expected_name:
                    raise ValueError(f"Expected {expected_name}, reached {name} in step {self.step}")
                replay_timing()
                chosen = True if self.arm == "static" else learned
            self.calls.append([name, chosen])
            self.boundary = None
            return chosen

        def post_update(optimizer, args, kwargs):
            replay_timing()

        with ExitStack() as stack:
            stack.enter_context(patch.object(_torch_ops, "_route", dispatch))
            if self.plan is None:
                stack.enter_context(patch.object(_orchestration, "_synchronize", barrier))
                stack.enter_context(patch.object(_drift, "_record", marker))
            else:
                # The production eager post-update hook emits markers and closes
                # calibration intervals after optimizer.step has updated all parameters.
                handle = self.optimizer.register_step_post_hook(post_update)
                stack.callback(handle.remove)
            yield

    def report(self):
        timing = [s["timing"] for s in self.steps]
        calls = [s["calls"] for s in self.steps]
        counts = Counter(action for row in timing for _, action in row)
        if not counts["event"] or (not counts["sync"] and not self.variable_lengths):
            raise ValueError("Capture did not exercise both event recording and calibration barriers")
        common_events = sum(phase == "after_step" and action == "event"
                            for row in timing for phase, action in row)
        if self.variable_lengths and common_events != len(self.steps) // 8:
            raise ValueError("Missing common variable-length timing events")
        if self.plan is not None or self.variable_lengths or self.retain_policy_events:
            # Both replays defer timestamp readback to after the same final device
            # barrier. No readiness polling or implicit wait changes the timed region.
            expected = counts["event"] if self.plan is not None or self.retain_policy_events else common_events
            if len(self.events) != expected or not all(e.query() for e in self.events):
                raise ValueError("Replay contains an incomplete GPU timing event")
            if len(self.events) > 1 and self.events[0].elapsed_time(self.events[-1]) < 0:
                raise ValueError("Non-monotonic GPU timestamps")
        routes = Counter((name, chosen) for row in calls for name, chosen in row)
        result = dict(timing_sha256=digest(timing), route_sha256=digest(calls),
                      events=counts["event"], calibration_barriers=counts["sync"],
                      route_calls={name: {k: routes[name, v] for k, v in (("fused", True), ("native", False))}
                                   for name in sorted({key[0] for key in routes})})
        if self.variable_lengths:
            result.update(common_events=common_events, policy_events=counts["event"] - common_events)
        if self.plan is None:
            result["steps"] = self.steps
        return result


class IndexedRoutes(MatchedRoutes):
    """Audit all three arms alike and prepare the controls' lookups before timing."""

    retain_policy_events = True

    def __init__(self, device, optimizer, arm, plan=None, *, variable_lengths=True):
        super().__init__(device, optimizer, arm, plan, variable_lengths=variable_lengths)
        self.frames = []
        for row in plan or ():
            by_phase = {}
            for phase, action in row["timing"]:
                if action not in ("sync", "event"):
                    raise ValueError(f"Unknown timing action {action}")
                if phase != "after_step":
                    by_phase.setdefault(phase, []).append(action)
            choices = tuple(True if arm == "static" else fused for _, fused in row["calls"])
            self.frames.append((choices, by_phase))

    def begin(self, step):
        super().begin(step)
        if self.frames:
            self.choices, self.by_phase = self.frames[step - 1]

    def end(self):
        if self.variable_lengths and self.step % 8 == 0:
            self.events.append(self.record(self.device))
            self.timing.append(["after_step", "event"])
        self.steps.append(dict(calls=self.calls, timing=self.timing, workload=self.workload))

    @contextmanager
    def instrument(self):
        from forest_p import _drift, _orchestration, _torch_ops

        route = _torch_ops._route
        sync = _orchestration._synchronize
        self.record = _drift._record

        def barrier(device):
            sync(device)
            self.timing.append([self.boundary, "sync"])

        def marker(device):
            event = self.record(device)
            self.events.append(event)
            self.timing.append([self.boundary, "event"])
            return event

        def emit(actions):
            for action in actions:
                if action == "sync":
                    barrier(self.device)
                else:
                    marker(self.device)

        def replay(name, tensor, parameter, *details):
            if self.boundary in self.by_phase:
                emit(self.by_phase[self.boundary])
            return self.choices[self.boundary]

        choose = route if self.plan is None else replay

        def dispatch(name, tensor, parameter=None, *details):
            index = len(self.calls)
            if self.variable_lengths and index == 0:
                self.workload = f"{name} {tuple(tensor.shape)} {tensor.dtype}"
            self.boundary = index
            chosen = choose(name, tensor, parameter, *details)
            self.calls.append([name, chosen])
            self.boundary = None
            return chosen

        def post_update(optimizer, args, kwargs):
            if None in self.by_phase:
                emit(self.by_phase[None])

        with ExitStack() as stack:
            stack.enter_context(patch.object(_torch_ops, "_route", dispatch))
            if self.plan is None:
                stack.enter_context(patch.object(_orchestration, "_synchronize", barrier))
                stack.enter_context(patch.object(_drift, "_record", marker))
            else:
                handle = self.optimizer.register_step_post_hook(post_update)
                stack.callback(handle.remove)
            yield

    def report(self):
        if self.plan is not None:
            if len(self.plan) != len(self.steps):
                raise ValueError("Missing replay updates")
            for step, (actual, expected) in enumerate(zip(self.steps, self.plan), 1):
                calls = expected["calls"]
                if self.arm == "static":
                    calls = [[name, True] for name, _ in calls]
                if (actual["calls"] != calls or actual["timing"] != expected["timing"]
                        or actual["workload"] != expected.get("workload")):
                    raise ValueError(f"Replay choices, workload or timing diverged at step {step}")
        return super().report()


class FixedEvents:
    """Fixed dispatch with post-update markers independent of eligible operators."""

    def __init__(self, device, optimizer):
        self.device = device
        self.optimizer = optimizer
        self.completed = 0
        self.events = []
        self.positions = []

    def begin(self, step):
        self.step = step

    def end(self):
        if self.completed != self.step:
            raise ValueError(f"Optimizer post-hook missed update {self.step}")

    @contextmanager
    def instrument(self):
        from forest_p._drift import _record

        def post_update(optimizer, args, kwargs):
            self.completed += 1
            if self.completed % 8 == 0:
                self.events.append(_record(self.device))
                self.positions.append(self.completed)

        handle = self.optimizer.register_step_post_hook(post_update)
        try:
            yield
        finally:
            handle.remove()

    def report(self):
        expected = list(range(8, self.completed + 1, 8))
        if not expected or self.positions != expected or not all(event.query() for event in self.events):
            raise ValueError("Fixed-cadence timestamp audit failed")
        if len(self.events) > 1 and self.events[0].elapsed_time(self.events[-1]) < 0:
            raise ValueError("Non-monotonic fixed-cadence timestamps")
        return dict(timing_sha256=digest([["post_update", step, "event"] for step in self.positions]),
                    events=len(self.positions), post_update_steps=self.positions, calibration_barriers=0)
