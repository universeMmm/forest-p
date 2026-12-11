"""Verify default operator selection on MPS during down-projection fine-tuning."""

import argparse
from contextlib import contextmanager, nullcontext
from functools import partial, wraps
import hashlib
import io
from itertools import permutations
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROWS, WIDTH, HIDDEN = 128, 256, 1024
MICROBATCHES = 4
# Prespecified absolute difference in held-out mean squared error per paired seed.
MAX_PAIRED_LOSS_GAP = 1e-4
# This work is exclusive to the controlled response check. The natural workload
# and TinyDecoder throughput benchmark never install these wrappers.
PRESSURE_WIDTH = 768
PRESSURE_MATMULS = 4


class RoutePressure:
    def __init__(self, torch, device, generator, reverse_at, *, stable_incumbent=False):
        self.torch = torch
        self.reverse_at = reverse_at
        self.step = 0
        self.counts = {phase: {"native": 0, "fused": 0} for phase in ("before", "after")}
        self.penalty = ("native", "fused") if stable_incumbent else ("fused", "native")
        self.route_by_step = {} if stable_incumbent else None
        self.withheld_markers = 0
        self.withheld_queries = 0
        left = torch.randn(PRESSURE_WIDTH, PRESSURE_WIDTH, generator=generator)
        right = torch.randn(PRESSURE_WIDTH, PRESSURE_WIDTH, generator=generator)
        self.expected = (left[0] @ right[:, 0]).item()
        self.left = left.to(device)
        self.right = right.to(device)
        self.out = torch.zeros_like(self.left)

    def wrap(self, function, route):
        @wraps(function)
        def run(*args, **kwargs):
            result = function(*args, **kwargs)
            before = self.step < self.reverse_at
            self.counts["before" if before else "after"][route] += 1
            if self.route_by_step is not None and self.route_by_step.setdefault(self.step, route) != route:
                raise RuntimeError("The MLP changed dispatch within one optimizer update")
            if route == self.penalty[0 if before else 1]:
                for _ in range(PRESSURE_MATMULS):
                    self.torch.mm(self.left, self.right, out=self.out)
            return result
        return run

    def mask_new_markers(self, record):
        control = self

        class UnreadMarker:
            def __init__(self, marker):
                self.marker = marker  # Keep the real, recorded GPU event alive.

            def query(self):
                control.withheld_queries += 1
                return False

        def record_marker(device):
            event = record(device)
            if self.step < self.reverse_at:
                return event
            self.withheld_markers += 1
            return UnreadMarker(event)
        return record_marker

    @contextmanager
    def install(self):
        import torch.nn.functional as F

        fused = self.torch.ops.forest_p.mps_gelu_mlp
        with patch.object(fused, "default", self.wrap(fused.default, "fused")), \
             patch.object(F, "gelu", self.wrap(F.gelu, "native")):
            yield


def tensor_hash(torch, *tensors):
    buffer = io.BytesIO()
    torch.save(tuple(t.detach().cpu() for t in tensors), buffer)
    return hashlib.sha256(buffer.getbuffer()).hexdigest()


def stable_response(workload, decisions, routes, reverse_at, offset):
    """Map controller boundaries to physical updates, then audit the observed route change."""
    prior = [d for d in decisions if d["step"] + offset < reverse_at]
    retained = [d for d in prior if d["previous"] == d["selected"] == "fused"]
    switch = next((d for d in decisions if d["step"] + offset >= reverse_at
                  and d["previous"] == "fused" and d["selected"] == "native"), None)
    switched = switch["step"] + offset if switch else None
    alarm = next((a["step"] + offset for a in (workload.get("drift") or {}).get("alarms", [])
                  if a["step"] + offset >= reverse_at), None)
    # A candidate call is an actual dispatch through the native forward, including warm-up.
    probe = next((step for step, route in routes.items() if step >= reverse_at and route == "native"), None)
    last_challenge = max((step for step, route in routes.items() if step < reverse_at and route == "native"),
                         default=0)
    settled = reverse_at - last_challenge - 1
    # The previous result sets a due boundary; the first scheduled trial executes the following update.
    scheduled = fallback = None
    if prior:
        last = prior[-1]
        boundary = last["step"] + offset + 1
        fallback = boundary + last["revisit_after_steps"]
        scheduled = boundary + (last.get("monitored_revisit_after_steps") or last["revisit_after_steps"])
    reason = switch.get("reason") if switch else None
    early = (probe is not None and switched is not None and scheduled is not None
             and reverse_at <= probe <= switched < scheduled)
    legacy = bool(prior and "monitored_revisit_after_steps" not in prior[-1] and reason is None)
    drift = bool(early and alarm is not None and reverse_at <= alarm < probe and (reason == "drift" or legacy))
    # The confidence-based deferral ends when fresh GPU samples stop arriving.
    # Its ordinary deadline must already be due while the monitored deadline is still ahead.
    stale = bool(early and reason == "monitor_stale" and fallback is not None and fallback <= probe < scheduled)
    mechanism = "drift" if drift else ("monitor_stale" if stale else None)
    comparisons = [ratio for d in retained for ratio in d["challenger_over_incumbent"]]
    details = dict(retained_before_reversal=len(retained), pre_reversal_timed_challenger_losses=sum(
                   ratio > 1 for ratio in comparisons), consecutive_fused_updates_before_reversal=settled,
                   scheduled_first_trial_step=scheduled, fallback_first_trial_step=fallback,
                   first_drift_alarm_step=alarm, switch_reason=reason, recovery_mechanism=mechanism,
                   verified_drift_alarm=drift, verified_stale_monitor_fallback=stale,
                   first_native_probe_after_reversal=probe, native_selection_step=switched,
                   steps_from_reversal=switched - reverse_at + 1 if switched else None)
    checks = dict(incumbent_won_comparisons_before_reversal=bool(prior and prior[-1]["selected"] == "fused"
                  and len(retained) >= 1 and details["pre_reversal_timed_challenger_losses"] >= 2),
                  incumbent_settled_before_reversal=settled >= 64,
                  verified_early_switch=mechanism is not None,
                  final_selection_is_native=workload.get("selected", {}).get("gelu_mlp") == "native")
    return details, checks


def run(seed, scenario, arm, steps, reverse_at, periodic_only, stale_after_reversal=False):
    import torch
    import torch.nn.functional as F
    import forest_p

    device = torch.device("mps")
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randn(MICROBATCHES, ROWS, WIDTH, generator=generator).to(device)
    targets = torch.randn(MICROBATCHES, ROWS, WIDTH, generator=generator).to(device)
    up = (torch.randn(HIDDEN, WIDTH, generator=generator) / math.sqrt(WIDTH)).to(device)
    initial = (torch.randn(WIDTH, HIDDEN, generator=generator) / math.sqrt(HIDDEN)).to(device)
    down = torch.nn.Parameter(initial.clone())
    optimizer = torch.optim.SGD([down], lr=0.1)

    valid_generator = torch.Generator().manual_seed(seed + 70_000)
    valid_x = torch.randn(ROWS, WIDTH, generator=valid_generator).to(device)
    valid_y = torch.randn(ROWS, WIDTH, generator=valid_generator).to(device)
    data_hash = tensor_hash(torch, inputs, targets, valid_x, valid_y)
    weights_hash = tensor_hash(torch, up, initial)

    @torch.no_grad()
    def reference_loss(x, y):
        output = F.linear(F.gelu(F.linear(x, up)), down)
        return F.mse_loss(output, y).item()

    initial_loss = reference_loss(inputs, targets)
    control = (RoutePressure(torch, device, generator, reverse_at, stable_incumbent=scenario == "stable-reversal")
               if scenario in ("controlled", "stable-reversal") else None)
    # This ablation keeps the same selector and pressure, omitting only early
    # drift-triggered reviews. It is restricted to the controlled experiment.
    monitor = patch("forest_p._drift.DriftMonitor.observe", return_value=False) if periodic_only else nullcontext()
    if stale_after_reversal:
        from forest_p import _drift
        monitor = patch.object(_drift, "_record", control.mask_new_markers(_drift._record))
    operator = forest_p.gelu_mlp
    cadence = None
    if scenario in ("routes", "cadence"):
        operator = partial(operator, enabled=arm not in ("native", "native_events"))
    if scenario == "cadence" and arm == "native_events":
        from forest_p._drift import DriftMonitor
        cadence = DriftMonitor()
    with (control.install() if control else nullcontext()), monitor:
        torch.mps.synchronize()
        started = perf_counter()
        for step in range(1, steps + 1):
            if control:
                control.step = step
            optimizer.zero_grad(set_to_none=True)
            for i in range(MICROBATCHES):
                out = operator(inputs[i], up, down)
                (F.mse_loss(out, targets[i]) / MICROBATCHES).backward()
            optimizer.step()
            if cadence is not None:
                cadence.observe(device, step)

        torch.mps.synchronize()
        training_s = perf_counter() - started
    report = forest_p.training_report(optimizer)
    final_loss = reference_loss(inputs, targets)
    validation_loss = reference_loss(valid_x, valid_y)
    max_weight_update = (down.detach() - initial).abs().max().item()
    workloads = report["workloads"]
    workload = workloads[0] if len(workloads) == 1 else {}
    decisions = [d for d in workload.get("decisions", []) if d["operator"] == "gelu_mlp"]
    observed = workload.get("steps", 0)
    checks = {
        "parameter_updated": math.isfinite(max_weight_update) and max_weight_update > 0,
        "reference_loss_decreased": math.isfinite(final_loss) and final_loss < initial_loss,
    }
    if arm == "dynamic":
        checks.update(optimizer_observed=observed in (steps - 1, steps),
                      actual_comparable_pairs=any(d["valid_pairs"] >= 2 for d in decisions))
    else:
        checks["fixed_dispatch"] = not workloads
    checks["finite_validation_loss"] = math.isfinite(validation_loss)
    result = dict(scenario=scenario, arm=arm, seed=seed, steps=steps, microbatches=MICROBATCHES,
                  training_s=training_s, rows_per_s=steps * ROWS * MICROBATCHES / training_s,
                  validation_loss=validation_loss, initial_weights_sha256=weights_hash,
                  data_sha256=data_hash,
                  rows=ROWS, width=WIDTH, hidden=HIDDEN, trainable="down_weight",
                  initial_reference_loss=initial_loss, final_reference_loss=final_loss,
                  max_weight_update=max_weight_update, report=report, checks=checks)
    if scenario == "cadence":
        result["event_monitor"] = cadence.report() if cadence is not None else None
        if cadence is not None:
            checks["event_windows_observed"] = cadence.available and cadence.windows > 0
    if scenario in ("routes", "cadence") and arm != "dynamic":
        # Audit the fixed implementation once, after the end barrier, without
        # wrapping the measured loop or including the probe in training time.
        fused_op = torch.ops.forest_p.mps_gelu_mlp
        with patch.object(fused_op, "default", wraps=fused_op.default) as fused, \
             patch.object(F, "gelu", wraps=F.gelu) as native:
            operator(inputs[0], up, down)
        result["fixed_probe_calls"] = {"fused": fused.call_count, "native": native.call_count}
        expected = {"fused": 1, "native": 0} if arm == "static" else {"fused": 0, "native": 1}
        checks["fixed_route_observed"] = result["fixed_probe_calls"] == expected
    if control:
        # The optimizer's first update may simply establish its first observation window.
        offset = steps - observed
        first_native = next((d["step"] + offset for d in decisions
                             if d["previous"] == "fused" and d["selected"] == "native"), None)
        first_fused = next((d["step"] + offset for d in decisions
                            if d["step"] + offset >= reverse_at and d["previous"] == "native"
                            and d["selected"] == "fused"), None)
        pressure_value = control.out[0, 0].item()
        checks.update(both_paths_executed_in_both_phases=all(all(counts.values()) for counts in control.counts.values()),
                      gpu_pressure_result=math.isclose(pressure_value, control.expected, rel_tol=1e-4, abs_tol=1e-3))
        intervention = dict(periodic_only=periodic_only, first_penalized=control.penalty[0], then_penalized=control.penalty[1],
                                      first_step_after_reversal=reverse_at,
                                      matmul_size=PRESSURE_WIDTH, matmuls_per_penalized_forward=PRESSURE_MATMULS,
                                      route_calls=control.counts, pressure_result=pressure_value,
                                      expected_pressure_result=control.expected)
        if scenario == "stable-reversal":
            evidence, response_checks = stable_response(workload, decisions, control.route_by_step, reverse_at, offset)
            intervention.update(evidence)
            checks.update(response_checks)
            intervention["stale_after_reversal"] = stale_after_reversal
            if stale_after_reversal:
                intervention.update(withheld_gpu_markers=control.withheld_markers,
                                    withheld_readiness_queries=control.withheld_queries)
                checks["readback_fault_exercised"] = control.withheld_markers > 0 and control.withheld_queries > 0
                checks["stale_monitor_recovered"] = evidence["verified_stale_monitor_fallback"]
        else:
            checks.update(native_selected_before_reversal=first_native is not None and first_native < reverse_at,
                          fused_reselected_after_reversal=first_fused is not None,
                          final_selection_is_fused=workload.get("selected", {}).get("gelu_mlp") == "fused")
            intervention.update(first_native_step=first_native, first_fused_after_reversal=first_fused,
                                steps_from_reversal=(first_fused - reverse_at + 1 if first_fused else None))
        result["intervention"] = intervention
    return result


def summarize_natural(pairs, baseline="static", candidate="dynamic"):
    from benchmarks.report import effect

    rows = []
    for pair in pairs:
        static, dynamic = pair[baseline], pair[candidate]
        for key in ("seed", "steps", "rows", "width", "hidden", "microbatches",
                    "initial_weights_sha256", "data_sha256", "metadata"):
            if static[key] != dynamic[key]:
                raise RuntimeError(f"Unmatched {key} in natural experiment at seed {static['seed']}")
        rows.append(dict(seed=static["seed"], order=list(pair),
                         throughput_ratio=dynamic["rows_per_s"] / static["rows_per_s"],
                         validation_loss_difference=dynamic["validation_loss"] - static["validation_loss"]))
    ratios = [row["throughput_ratio"] for row in rows]
    max_gap = max(abs(row["validation_loss_difference"]) for row in rows)
    medians = {arm: {key: median(pair[arm][key] for pair in pairs)
                     for key in ("training_s", "rows_per_s", "validation_loss")}
               for arm in (baseline, candidate)}
    return dict(pairs=rows, medians=medians, throughput_change=effect(ratios),
                time_saved=effect(ratios, fraction_saved=True),
                max_abs_validation_loss_difference=max_gap, validation_loss_tolerance=MAX_PAIRED_LOSS_GAP,
                quality_check_passed=max_gap <= MAX_PAIRED_LOSS_GAP)


def summarize_routes(triplets):
    comparisons = {}
    medians = {}
    for candidate, baseline in (("dynamic", "static"), ("native", "static"), ("dynamic", "native")):
        summary = summarize_natural(triplets, baseline, candidate)
        medians.update(summary.pop("medians"))
        comparisons[f"{candidate}_over_{baseline}"] = summary
    choices = []
    for triplet in triplets:
        dynamic = triplet["dynamic"]
        profiles = dynamic["report"]["workloads"]
        selected = profiles[0]["selected"].get("gelu_mlp") if len(profiles) == 1 else None
        choices.append(dict(seed=dynamic["seed"], order=list(triplet), selected=selected))
    return dict(comparisons=comparisons, medians=medians, choices=choices,
                max_abs_validation_loss_difference=max(s["max_abs_validation_loss_difference"] for s in comparisons.values()),
                quality_check_passed=all(s["quality_check_passed"] for s in comparisons.values()))


def independent_run(args, scenario, seed, arm):
    env = os.environ.copy()
    if arm != "dynamic":
        env["FOREST_P_STATIC_DISPATCH"] = "1"
    else:
        env.pop("FOREST_P_STATIC_DISPATCH", None)
    command = [sys.executable, str(Path(__file__).resolve()), "--arm", arm,
               "--scenario", scenario, "--steps", str(args.steps), "--reverse-at", str(args.reverse_at),
               "--seeds", str(seed), "--output", str(args.output)]
    if args.periodic_only:
        command.append("--periodic-only")
    if args.stale_after_reversal:
        command.append("--stale-after-reversal")
    print(f"{scenario} seed={seed} arm={arm}", flush=True)
    return json.loads(subprocess.check_output(command, text=True, env=env))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("natural", "controlled", "stable-reversal", "routes", "cadence", "both"), default="both")
    parser.add_argument("--steps", type=int, help="default: 1408 for stable reversal, otherwise 192")
    parser.add_argument("--reverse-at", type=int, help="first update with reversed GPU pressure (stable: 1153; otherwise 33)")
    parser.add_argument("--periodic-only", action="store_true", help="controlled reversal with scheduled reviews only")
    parser.add_argument("--stale-after-reversal", action="store_true",
                        help="withhold readiness of real, newly recorded GPU events after the stable-path reversal")
    parser.add_argument("--seeds", type=int, nargs="+", help="default: six natural pairs or three controlled runs")
    parser.add_argument("--arm", choices=("static", "dynamic", "native", "native_events"), help=argparse.SUPPRESS)
    parser.add_argument("--output", required=True, type=Path, help="new JSON file")
    args = parser.parse_args()
    if args.steps is None:
        args.steps = 1408 if args.scenario == "stable-reversal" else 192
    if args.reverse_at is None:
        args.reverse_at = 1153 if args.scenario == "stable-reversal" else 33
    if args.periodic_only and args.scenario != "controlled":
        parser.error("--periodic-only applies only to the controlled experiment")
    if args.stale_after_reversal and args.scenario != "stable-reversal":
        parser.error("--stale-after-reversal requires --scenario stable-reversal")
    if args.steps < 2 or (args.scenario in ("controlled", "stable-reversal", "both") and not 1 < args.reverse_at < args.steps):
        parser.error("require at least two steps and a reversal inside the controlled run")
    if args.output.exists():
        parser.error("the output file already exists")

    if args.arm:
        import torch
        from benchmarks.devices import metadata

        if not torch.backends.mps.is_available():
            parser.error("this verification requires an available MPS GPU")
        result = run(args.seeds[0], args.scenario, args.arm, args.steps, args.reverse_at,
                     args.periodic_only, args.stale_after_reversal)
        result["metadata"] = metadata(torch.device("mps"))
        print(json.dumps(result, allow_nan=False))
        return

    results = []
    pairs = []
    routes = None
    cadence = None
    if args.scenario == "routes":
        orders = list(permutations(("static", "native", "dynamic")))
        triplets = []
        for index, seed in enumerate(args.seeds or range(201, 207)):
            order = orders[index % len(orders)]
            triplet = {arm: independent_run(args, "routes", seed, arm) for arm in order}
            triplets.append(triplet)
            results.extend(triplet.values())
        routes = summarize_routes(triplets)
    if args.scenario in ("natural", "both", "cadence"):
        experiment = "cadence" if args.scenario == "cadence" else "natural"
        arms = ("native", "native_events") if experiment == "cadence" else ("static", "dynamic")
        for index, seed in enumerate(args.seeds or range(201, 207)):
            order = arms if index % 2 == 0 else arms[::-1]
            pair = {arm: independent_run(args, experiment, seed, arm) for arm in order}
            pairs.append(pair)
            results.extend(pair.values())
    if args.scenario in ("controlled", "stable-reversal", "both"):
        scenario = "controlled" if args.scenario == "both" else args.scenario
        for seed in args.seeds or range(201, 204):
            results.append(independent_run(args, scenario, seed, "dynamic"))
    natural = summarize_natural(pairs) if pairs and args.scenario != "cadence" else None
    if args.scenario == "cadence":
        cadence = summarize_natural(pairs, "native", "native_events")
        cadence["event_windows"] = [
            dict(seed=pair["native_events"]["seed"], **pair["native_events"]["event_monitor"])
            for pair in pairs
        ]
    passed = all(all(r["checks"].values()) for r in results) and (natural is None or natural["quality_check_passed"])
    if routes is not None:
        passed = passed and routes["quality_check_passed"]
    if cadence is not None:
        passed = passed and cadence["quality_check_passed"]
    payload = dict(metadata=results[0]["metadata"], passed=passed, results=results, natural_summary=natural)
    if routes is not None:
        payload["routes_summary"] = routes
    if cadence is not None:
        payload["cadence_summary"] = cadence
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(payload, output, indent=2, allow_nan=False)
        output.write("\n")
    print(f"passed={passed}, results={args.output}")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
