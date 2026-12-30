"""Measure direct, conservative and interval fallback choices, with a paid repeat.

Run --output on a Mac with forest-p[hf]. Recompute --check with stdlib only.
Natural controls and stress runs with declared worker delays are reported separately.
"""
import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_local_budget import _check_explanation, _totals
from benchmarks.compare_probe_cutoff import DEVICES, MANUAL, STEPS, _schedule, _validate
from benchmarks.compare_qwen_cluster import _require
from benchmarks.compare_single_launch import CLOCKS, TOLERANCE, _gap, _key, _phases, _positive
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load

PROTOCOL = "manual-history-v1"
ARMS = ("cpu", "mps", "auto", "interval", "repeat")
CYCLES = {"copy": (4, 12, 4, 12), "gpt2": (32, 128, 32, 128)}
GROUPS = ("copy", "gpt2", "copy_delayed", "gpt2_delayed")

# A real sleep inside the worker, outside the optimizer loop. Only stress
# cases use this shim. Never edit clocks, SQLite rows or completed metrics.
_DELAYED = """
import sys
import time
from pathlib import Path
delay = float(sys.argv[1])
sys.argv = sys.argv[2:]
sys.path.insert(0, str(Path(sys.argv[0]).parent))
import train_transformer as train
run = train.TrainingJob.run
def delayed(self, *args, **kwargs):
    start = time.perf_counter()
    time.sleep(delay)
    elapsed = time.perf_counter() - start
    result = run(self, *args, **kwargs)
    result.report["test_delay_s"] = elapsed
    return result
train.TrainingJob.run = delayed
metrics = train._metrics
def capture(result):
    return dict(metrics(result), test_delay_s=result.report["test_delay_s"])
train._metrics = capture
train.main()
"""


def _blocks():
    # Per stream: four manual jobs, a paid repeat on the noisier device,
    # then disjoint holdout seeds. No holdout can influence the repeat.
    for j in range(2):
        for i, label in enumerate(GROUPS):
            yield label, "control", 60400+4*j+i, MANUAL if (i+j) % 2 else MANUAL[::-1]
    for i, label in enumerate(GROUPS):
        yield label, "extra", 60410+i, ("extra",)
    for j in range(3):
        for i, label in enumerate(GROUPS):
            if j == 2 and i >= 2:
                continue
            start = (i + (3 if j == 2 else 0)) % len(ARMS)
            order = ARMS[start:] + ARMS[:start]
            yield label, "holdout", 60420+4*j+i, order[::-1] if j == 1 else order
    # This separate directory starts with natural manual controls only.
    for i in range(3):
        yield "copy", "drift", 60440+i, ("interval",)


def _delay(label, stage, seed, arm):
    if stage == "drift" and seed in (60440, 60441):
        return 4.
    if stage == "control" and (seed, label, arm) in (
            (60402, "copy_delayed", "fixed_mps"), (60403, "gpt2_delayed", "fixed_cpu")):
        return 6.
    return 0.


def _run(env, folder, model, seed, arm, count, pause):
    from benchmarks.run_calibration_agreement import _stored

    script = Path(__file__).resolve().parents[1] / "examples" / "train_transformer.py"
    command = [sys.executable, "-B"]
    if pause:
        command.extend(("-c", _DELAYED, str(pause)))
    command.extend((str(script), "--trace-startup", "--model", model, "--steps", str(STEPS), "--seed", str(seed),
                    "--timing-window-steps", "512", "--sequence-cycle", ",".join(map(str, CYCLES[model]))))
    if arm in DEVICES:
        command.extend(("--device", arm))
    else:
        command.extend(("--cluster", "--local-single-trials", "--history-dir", str(folder),
                        "--probe-budget-seconds", "0", "--probe-repeats", "5"))
        if arm in MANUAL:
            command.extend(("--fixed-device", arm.removeprefix("fixed_")))
        else:
            command.extend(("--local-fallback", "interval" if arm == "interval" else "auto"))
    start = perf_counter()
    raw = subprocess.check_output(command, env=env)
    wall = perf_counter()-start
    m = json.loads(raw)
    for field in CLOCKS:
        m["startup"][field] -= start
    saved = None if arm in DEVICES else _stored(folder, count+1, m["startup"]["history_key"])
    print(model, seed, arm, m["devices"][0], m.get("local_fallback", {}).get("reason", m["selection"]),
          round(wall, 3), file=sys.stderr, flush=True)
    return dict(model=model, arm=arm, seed=seed, wall_s=wall, metrics=m, stored=saved,
                phases_s=_phases(wall, m), prior=count, requested_delay_s=pause)


def _samples(controls, rank):
    return [r["stored"]["elapsed_s"] for r in controls if r["stored"]["ranks"] == [rank]]


def _extra(controls):
    _require(len(controls) == 4, "Repeat must follow two observations per device")
    values = [_samples(controls, k) for k in range(2)]
    _require(all(len(times) == 2 for times in values), "Incomplete controls")
    rank = max(range(2), key=lambda i: abs(values[i][1]-values[i][0]))
    return "fixed_"+DEVICES[rank]


def _decision(arm, controls, earlier):
    """Independent reconstruction from earlier manual and same-path worker receipts."""
    interval = arm == "interval"
    info = dict(requested="interval" if interval else "auto", controls=[], default_ranks=[0],
                selected_ranks=[0], root_cost_seconds=0., reason="uncertain_controls")
    for rank in range(2):
        samples = _samples(controls, rank)
        _require(2 <= len(samples) <= 3, "Incomplete control window")
        mid = median(samples)
        item = dict(ranks=[rank], runs=len(samples), last_seconds=samples[-2:], median_seconds=mid,
                    mad_seconds=median(abs(t-mid) for t in samples))
        if interval:
            item.update(min_seconds=min(samples), max_seconds=max(samples))
        info["controls"].append(item)
    winner, rival = sorted(info["controls"], key=lambda k: k["median_seconds"])
    if interval:
        bound = rival["min_seconds"]
        saving = bound-winner["max_seconds"]
        required = .05*bound
        recent = _samples(earlier, winner["ranks"][0])[-2:]
        info.update(candidate_ranks=winner["ranks"], competing_ranks=rival["ranks"],
                    saving_seconds=saving, required_seconds=required, recent_fallback_seconds=recent)
        if saving > required:
            if len(recent) == 2 and all(bound-t <= required for t in recent):
                info.update(reason="fallback_slowdown")
            else:
                info.update(reason="separated_controls", selected_ranks=winner["ranks"])
    else:
        saving = min(rival["median_seconds"]-winner["median_seconds"],
                     min(rival["last_seconds"])-max(winner["last_seconds"]))
        margin = max(.05*rival["median_seconds"], winner["mad_seconds"]+rival["mad_seconds"])
        if saving > margin:
            info.update(reason="manual_controls", selected_ranks=winner["ranks"])
        else:
            info.update(competing_ranks=rival["ranks"], saving_seconds=saving, required_seconds=margin)
    return info


def _check_row(row, model, seed, arm, pause, controls, earlier):
    m = row["metrics"]
    count = 0 if arm in DEVICES else len(controls)+len(earlier)
    measured = m.get("test_delay_s", 0.)
    _require(row["requested_delay_s"] == pause and (measured >= pause if pause else "test_delay_s" not in m)
             and measured+m["startup"]["validation_s"] <= row["phases_s"]["callback_other"],
             "Delay must be explicit and outside the training and validation clocks")
    lengths = CYCLES[model]
    if arm in MANUAL or arm in DEVICES:
        _validate(row, model, lengths, seed, arm, count, controls)
        return
    # Repeating one control adds a third observation for just one rank.
    # Two independent eligible ranks are needed for a normal history vote.
    saved, d, t = row["stored"], m["selection_explanation"], m["startup"]
    expected = _decision(arm, controls, earlier)
    rank, = expected["selected_ranks"]
    _require(row["seed"] == t["seed"] == seed and row["model"] == model and row["arm"] == arm
             and row["prior"] == count and _positive(row["wall_s"]) and row["phases_s"] == _phases(row["wall_s"], m)
             and _positive(t["validation_s"]) and t["threads"] == 4 and t["worker_import_s"] == 0.
             and t["execution"] == "inline" and m["resumed_from_step"] is None
             and m["sequence_cycle"] == list(lengths) and m["step_cycle"] == _schedule(lengths)
             and _positive(m["loss"]) and _positive(m["validation"]), "Changed input, launch or validation")
    window, = m["timing_windows"]
    _require(window["first_step"] == 1 and window["last_step"] == window["optimizer_steps"] == m["steps"] == STEPS
             and window["samples_by_rank"] == [STEPS*(7 if model == "copy" else 16)]
             and _positive(window["training_seconds"]), "Wrong training workload")
    if model == "gpt2":
        targets = 16*sum(lengths[i % 4]-1 for i in range(STEPS))
        _require(m["valid_tokens"] == window["valid_tokens"] == targets and m["trainable"] == 2435328
                 and _positive(m["initial_loss"]) and m["validation"] < m["initial_loss"], "Changed GPT-2 quality")
    else:
        _require("valid_tokens" not in m, "Unexpected token objective")
    counts = dict(candidate_count=2, pruned_candidates=1, local_single_trials=True,
                  completed_candidates=0, probe_steps=12)
    _require(m["trial_plan"] == dict(**counts, budget_seconds=0., local_trial_order="registered", overrun_seconds=0.)
             and all(m[k] == v for k, v in counts.items())
             and all(k not in m for k in ("probe_timing", "probe_cutoff", "challenge_ranks", "partial_probe",
                                          "selection_target", "local_budget")), "Unexpected calibration")
    _check_explanation(d, [])
    _require(m["local_fallback"] == expected and m["devices"] == [DEVICES[rank]]
             and m["selection"] == d["source"] == "budget" and not d["candidates"]
             and m["skip_reason"] == m["selection_reason"] == d["reason"] == "seconds_budget_exceeded"
             and d["fallback_ranks"] == d["selected_ranks"] == [rank] and d["projected_steps"] == STEPS,
             "Device choice or hand-timed controls disagree with replay")
    actual, execution = d["actual"], d["execution"]
    _require(m["history_write"] == dict(status="recorded", reason="committed", full_calibration=False)
             and saved["source"] == "fallback" and saved["ranks"] == [rank]
             and all(saved[k] is None for k in ("first_batch", "predicted_s", "calibration_sha256"))
             and saved["steps"] == actual["steps"] == STEPS and _positive(d["selection_seconds"])
             and saved["elapsed_s"] == actual["elapsed_seconds"] >= actual["training_seconds"]
             and window["training_seconds"] == actual["training_seconds"]
             and actual["other_seconds"] == saved["elapsed_s"]-actual["training_seconds"]
             and saved["elapsed_s"]+d["selection_seconds"] <= t["launcher_end"]-t["launch_start"]
             and execution["mode"] == "inline"
             and math.isclose(sum(execution[k+"_seconds"] for k in ("dispatch", "callback", "return")),
                              saved["elapsed_s"], abs_tol=1e-7), "Invalid feedback, vote or time")


def _validate_case(case, label, stage, seed, order):
    rows = case["runs"]
    model = label.split("_")[0]
    _require(case["stream"] == label and case["stage"] == stage and case["seed"] == seed
             and case["model"] == model and case["steps"] == STEPS and case["cycle"] == list(CYCLES[model])
             and case["order"] == list(order) and set(rows) == set(order), "Missing or reordered run")
    _require(_gap(rows.values()) == case["validation_gap"] <= TOLERANCE, "Unequal validation quality")
    if model == "gpt2":
        losses = [r["metrics"]["initial_loss"] for r in rows.values()]
        _require(max(losses)-min(losses) <= TOLERANCE, "Different initial losses")


class _Stream:
    """Shared manual inputs, followed by isolated histories for each strategy."""

    def __init__(self):
        self.controls = []
        self.extra = []
        self.past = {k: [] for k in ("auto", "interval", "repeat", "drift")}
        self.holdouts = []

    def inputs(self, stage, arm):
        if stage == "control" or arm in DEVICES:
            return "base", self.controls, []
        if stage == "extra":
            return "repeat", self.controls, []
        if stage == "drift":
            return "drift", self.controls, self.past["drift"]
        return arm, self.controls + (self.extra if arm == "repeat" else []), self.past[arm]

    def append(self, stage, arm, row):
        if stage == "control":
            self.controls.append(row)
        elif stage == "extra":
            self.extra.append(row)
        elif arm not in DEVICES:
            self.past["drift" if stage == "drift" else arm].append(row)

    def totals(self):
        controls = sum(r["wall_s"] for r in self.controls)
        extra, = self.extra
        result = _totals(self.holdouts, ARMS)
        for arm in ("auto", "interval", "repeat"):
            s = result[arm]
            fee = extra["wall_s"] if arm == "repeat" else 0.
            reasons = [g[arm]["metrics"]["local_fallback"]["reason"] for g in self.holdouts]
            costs = [g[arm]["wall_s"] for g in self.holdouts]
            baseline = sum(g["auto"]["wall_s"] for g in self.holdouts)
            s.update(reasons=reasons, cost_with_repeat_s=sum(costs)+fee,
                     cost_from_scratch_s=sum(costs)+fee+controls, savings_vs_auto_s=baseline-sum(costs)-fee)
        return dict(controls_s=controls, repeat_s=extra["wall_s"], repeated_device=extra["metrics"]["devices"][0],
                    arms=result)



def _summary(data):
    _require(data["protocol"] == PROTOCOL and data["trainer_version"] and data["torch"] and data["transformers"]
             and _positive(data["preparation"]["wall_s"]) and data["preparation"]["receipt"]["files"] > 0,
             "Unknown build or incomplete preparation")
    streams = {label: _Stream() for label in GROUPS}
    keys = {model: set() for model in CYCLES}
    for case, (label, stage, seed, order) in zip(data["cases"], _blocks(), strict=True):
        state = streams[label]
        model = label.split("_")[0]
        if stage == "extra":
            order = (_extra(state.controls),)
        _validate_case(case, label, stage, seed, order)
        for arm in order:
            row = case["runs"][arm]
            _, controls, past = state.inputs(stage, arm)
            _check_row(row, model, seed, arm, _delay(label, stage, seed, arm), controls, past)
            if arm not in DEVICES:
                keys[model].add(_key(row))
            state.append(stage, arm, row)
        if stage == "holdout":
            state.holdouts.append(case["runs"])
    _require(all(len(group) == 1 for group in keys.values()) and len(set.union(*keys.values())) == 2,
             "Unexpected history identity or cross-model reuse")
    stats = {key: state.totals() for key, state in streams.items()}
    drift = streams["copy"].past["drift"]
    stats["drift"] = dict(devices=[row["metrics"]["devices"][0] for row in drift],
                          reasons=[row["metrics"]["local_fallback"]["reason"] for row in drift],
                          worker_s=[row["stored"]["elapsed_s"] for row in drift])
    return stats


def check(data):
    _require(data["passed"] is True and data["summary"] == _summary(data), "Changed hand-timed comparison")
    return data


def measure(work):
    from benchmarks.run_probe_payback import _prepare_imports

    env, prep = _prepare_imports(work / "prepared")
    env.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    data = dict(protocol=PROTOCOL, trainer_version=version("forest-p"), torch=version("torch"),
                transformers=version("transformers"), preparation=prep, cases=[])
    streams = {label: _Stream() for label in GROUPS}
    for label, stage, seed, order in _blocks():
        state = streams[label]
        model = label.split("_")[0]
        if stage == "extra":
            order = (_extra(state.controls),)
        rows = {}
        for arm in order:
            name, controls, past = state.inputs(stage, arm)
            folder = work / label / name
            if name != "base" and not folder.exists():
                # All writers exited. Give each strategy a byte-identical
                # copy of its four controls, before any paid repeat.
                shutil.copytree(work / label / "base", folder)
            pause = _delay(label, stage, seed, arm)
            count = 0 if arm in DEVICES else len(controls)+len(past)
            row = _run(env, folder, model, seed, arm, count, pause)
            _check_row(row, model, seed, arm, pause, controls, past)
            state.append(stage, arm, row)
            rows[arm] = row
        case = dict(stream=label, stage=stage, model=model, cycle=list(CYCLES[model]), steps=STEPS, seed=seed,
                    order=list(order), runs=rows, validation_gap=_gap(rows.values()))
        _validate_case(case, label, stage, seed, order)
        data["cases"].append(case)
    data.update(summary=_summary(data), passed=True)
    return check(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    option = parser.add_mutually_exclusive_group(required=True)
    option.add_argument("--output", type=Path)
    option.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check:
        result = check(_load(args.check))
    else:
        if args.output.exists() or args.output.is_symlink():
            parser.error("Use a new output path")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory() as folder:
            result = measure(Path(folder))
        write_json_atomic(args.output, result, overwrite=False, indent=2, trailing_newline=True)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
