"""Compare observed and robust estimates on a real Transformer and run two holdouts.

Use an installed forest-p[torch,load] wheel. Each long job sees its own copy of
the same two independent short calibrations. A launch includes selection,
training, validation, metrics and feedback, excluding imports, store creation,
previews and history copies. Only the same-length previews assume future runs.
Use --check FILE for a standard-library-only audit of the report.
"""
import argparse
from contextlib import closing
import json
from math import isclose
from pathlib import Path
from shutil import copytree
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_qwen_cluster import _hash, _integer, _number, _require
from benchmarks.qwen_cluster import _digest
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load
from benchmarks.validate_robust_probe import _verify_errors


PROTOCOL = "transformer-observed-payback-v1"
CALIBRATION_SEED = 55701
HOLDOUTS = ((55711, ["observed", "zero"]), (55712, ["zero", "observed"]))


def _gap(records):
    a, b = records
    return abs(a["metrics"]["validation"] - b["metrics"]["validation"])


def _projection(profile, steps):
    cold, *warm = profile["step_seconds"]
    typical = median(warm)
    noise = (steps - 1) * median(abs(t - typical) for t in warm)
    return profile["setup_seconds"] + cold + (steps - 1) * typical, noise


def _saving(record, steps):
    single, pair = record["profiles"]
    a, da = _projection(single, steps)
    b, db = _projection(pair, steps)
    return a - b, a - b > max(.05 * a, da + db)


def _check_record(record, accelerator, seed, steps):
    metrics, ranks = record["metrics"], record["ranks"]
    _require(record["seed"] == seed and record["steps"] == metrics["steps"] == steps
             and ranks in ([0], [0, 1]) and metrics["devices"] == [[accelerator, "cpu"][r] for r in ranks],
             "Different training input, device or step count")
    _number(metrics["validation"], "validation loss")
    _require(0 < record["training_s"] <= record["elapsed_s"] and 0 < record["calibration_s"]
             and record["elapsed_s"] + record["calibration_s"] <= record["launch_s"], "Invalid launch clocks")
    if record["source"] == "measured":
        profiles = record["profiles"]
        _require(record["plan"]["completed_candidates"] == 2 and [p["ranks"] for p in profiles] == [[0], [0, 1]]
                 and _digest(dict(seconds=record["calibration_s"], candidates=profiles)) == record["calibration_sha256"],
                 "Incomplete calibration or changed stored profile")
        for profile in profiles:
            _require(len(profile["step_seconds"]) == 4 and min(profile["step_seconds"]) > 0
                     and profile["setup_seconds"] > 0, "Invalid cold or warm timings")
        selected = profiles[int(_saving(record, steps)[1])]
        cold, *warm = selected["step_seconds"]
        _require(selected["ranks"] == ranks and record["predicted_s"] == _projection(selected, steps)[0]
                 and record["forecast_training_s"] == cold + (steps - 1) * median(warm),
                 "Training forecast or selected group does not match the profiles")
    else:
        _require(record["source"] == "budget" and ranks == [0] and record["calibration_sha256"] is None
                 and record["plan"]["completed_candidates"] == 0, "Unexpected fallback or paid trial")


def _check_estimates(previews, records, steps):
    robust, observed = previews["robust"], previews["observed"]
    _verify_errors(robust, records)
    estimate = observed["estimate"]
    prior = observed["plan"]["cost_prior"]
    _require(estimate["source"] == "history" and estimate["profile_count"] == 2
             and estimate["robust_savings"] == robust["estimate"]["robust_savings"] == prior["robust_savings"]
             and estimate["probe_cost_seconds"] == robust["estimate"]["probe_cost_seconds"]
             and estimate["observed_savings"] == prior["observed_savings"],
             "The two policies must price identical history")
    base, = estimate["robust_savings"]
    row, = estimate["observed_savings"]
    _require(row["ranks"] == [0, 1] and observed["fallback_ranks"] == [0]
             and row["paired_support"] is False, "Unexpected comparison or overstated evidence")
    # With two calibrations there cannot be two independent loops on both
    # sides. Short records only earn credit up to their own horizons.
    capped = []
    for record in records:
        gain, won = _saving(record, steps)
        short, _ = _saving(record, record["steps"])
        capped.append(max(0., min(gain, short)) if won else 0.)
    _require(isclose(row["capped_seconds"], median(capped), abs_tol=1e-12), "Unexpected horizon cap")
    remaining = median(capped) - base["saving_mad_seconds"]
    for side, ranks, sign in (("candidate", [0, 1], 1), ("fallback", [0], -1)):
        values = [(r["training_s"] - r["forecast_training_s"]) * (steps - 1) / (r["steps"] - 1)
                  for r in records if r["steps"] != steps and r["ranks"] == ranks]
        error = median(values) if values else None
        penalty = max(0., sign * error) if len(values) >= 2 else 0.
        loop = row[side + "_loop"]
        actual = loop["median_error_seconds"]
        _require(loop["runs"] == len(values) and (actual is None if error is None else
                 isclose(actual, error, abs_tol=1e-12)) and isclose(loop["penalty_seconds"], penalty, abs_tol=1e-12),
                 f"Incorrect {side} loop accounting")
        remaining -= max(penalty, base[side + "_error"]["penalty_seconds"])
    expected = min(base["saving_seconds"], max(0., remaining))
    reason = base["reason"]
    if expected < base["saving_seconds"]:
        reason = "limited_horizon" if median(capped) < base["median_saving_seconds"] else "loop_error"
    _require(row["reason"] == reason and isclose(row["saving_seconds"], expected, abs_tol=1e-12)
             and row["saving_seconds"] == estimate["saving_per_run_seconds"] <= base["saving_seconds"]
             and not (estimate["would_probe"] and not robust["estimate"]["would_probe"]),
             "Observed accounting gave unearned credit")


def _accounting(records, pairs):
    collection = sum(r["launch_s"] for r in records)
    costs = {mode: sum(pair["runs"][mode]["launch_s"] for pair in pairs) for mode in ("observed", "zero")}
    saved = costs["zero"] - costs["observed"]
    return dict(collection_s=collection, collection_selection_s=sum(r["calibration_s"] for r in records),
                holdout_s=costs, saving_vs_zero_s=saved, saving_including_collection_s=saved - collection)


def check(report):
    steps, target = report["steps"], report["target_steps"]
    records, accelerator = report["records"], report["accelerator"]
    _integer(steps, "calibration steps", 4)
    _hash(report["history_key"], "history key")
    _require(report["protocol"] == PROTOCOL and accelerator in ("mps", "cuda:0")
             and target == max(192, 3 * steps) and len(records) == 2, "Invalid experiment settings")
    for record in records:
        _check_record(record, accelerator, CALIBRATION_SEED, steps)
        _require(record["source"] == "measured", "A short calibration did not finish")
    _require(report["validation_difference"] == _gap(records) <= 2e-4, "Short validation mismatch")
    ratios = [r["elapsed_s"] / r["predicted_s"] for r in records]
    drift = records[0]["ranks"] == records[1]["ranks"] and (min(ratios) >= 1.5 or max(ratios) <= .5)
    cached, zero = report["cached"], report["zero"]
    for name, length in (("same", steps), ("different", target)):
        previews = report[name]
        for mode in ("observed", "robust"):
            p = previews[mode]
            _require(p["steps"] == p["estimate"]["steps"] == length and p["plan"]["probe_payback"] == mode
                     and p["estimate"]["effective_runs"] == 160 // length + 1, "Unexpected preview budget")
        if not drift:
            _check_estimates(previews, records, length)
    for p in (*report["same"].values(), *report["different"].values(), cached, zero):
        _require(p["preview"] is True and not p["cache_written"] and p["plan"]["completed_candidates"] == 0
                 and p["history_key"] == report["history_key"] and p["groups"] == [[0], [0, 1]]
                 and [r["device"] for r in p["roster"]] == [accelerator, "cpu"], "Invalid preview")
        if drift:
            _require(p["history"]["invalidate"] and p["history"]["reason"] == "prediction_drift"
                     and "observed_savings" not in p["estimate"] and p["source"] != "cache",
                     "Repeated prediction errors were not invalidated")
    _require(zero["source"] == "budget" and zero["selected_ranks"] == [0]
             and zero["estimate"]["steps"] == target and zero["plan"]["budget_seconds"] == 0.,
             "Zero budget did not select the fallback")
    if drift:
        _require(not report["pairs"] and report["accounting"] is None, "Drift should stop the comparison")
        return "prediction_drift"
    _require(cached["source"] == "cache" and cached["selected_ranks"] == records[-1]["ranks"]
             and cached["estimate"]["steps"] == steps and "observed_savings" not in cached["estimate"],
             "A compatible cache should bypass pricing")
    for pair, (seed, order) in zip(report["pairs"], HOLDOUTS, strict=True):
        runs = pair["runs"]
        _require(pair["seed"] == seed and pair["order"] == order and set(order) == set(runs), "Invalid holdout order")
        for mode in order:
            run = runs[mode]
            _check_record(run, accelerator, seed, target)
            expected = zero if mode == "zero" else report["different"]["observed"]
            _require(run["source"] == ("measured" if expected["source"] == "pending" else expected["source"])
                     and all(run["plan"].get(k) == expected["plan"].get(k)
                             for k in ("cost_prior", "probe_payback", "budget_seconds", "skip_reason")),
                     "Launch disagrees with preview or reused holdout evidence")
        _require(pair["validation_difference"] == _gap(runs.values()) <= 2e-4, "Holdout validation mismatch")
    _require(report["accounting"] == _accounting(records, report["pairs"]), "Wrong charge for calibration collection")
    return "verified"


def _exercise(work, accelerator, steps):
    import sqlite3
    import torch
    from benchmarks.run_calibration_agreement import _stored
    from benchmarks.run_cpu_switch import _profiles
    from benchmarks.validate_preview import _state
    from examples.train_transformer import BATCH_SIZE, batch, build_model, build_optimizer, loss, validate, worker
    from forest_p import _selection_history
    from forest_p.cluster import AutoDevices, launch, preview_devices
    from forest_p.training import TrainingJob

    target = max(192, 3 * steps)
    history = work / "history"
    store = torch.distributed.FileStore(str(work / "store"), -1)

    def setup(seed, length, mode, cache, directory, *, force=False):
        job = TrainingJob(build_model, build_optimizer, batch, loss, validate=validate, seed=seed,
                          steps=length, batch_size=BATCH_SIZE, microbatch_size=2, dynamic=True)
        policy = AutoDevices(job.probe, length, "copy-observed-v1", root_node=0, accelerator_primary=True,
                             inline_single=True, history_dir=directory, cache_dir=work / cache, repeats=3,
                             max_probe_fraction=None if force else .25, probe_budget_seconds=0. if mode == "zero" else 60.,
                             probe_payback="robust" if mode == "robust" else "observed",
                             expected_runs=160 // length + 1, explain_selection=True)
        return job, policy

    def preview(length, mode, cache="empty"):
        _, policy = setup(CALIBRATION_SEED, length, mode, cache, history)
        return preview_devices(policy, store_kind="file", host="local")

    def train(seed, length, mode, label, directory, count, *, force=False):
        job, policy = setup(seed, length, mode, label, directory, force=force)
        path = work / (label + ".json")
        start = perf_counter()
        decision = launch(worker, args=(job, path), device_selection=policy,
                          store=store, host="local", prefix=label).selection
        elapsed = perf_counter() - start
        stored = _stored(directory, count, key)
        actual = decision["explanation"]["actual"]
        _require(decision["history_key"] == key and stored["ranks"] == decision["selected_ranks"]
                 and stored["source"] == decision["source"] and stored["elapsed_s"] == actual["elapsed_seconds"]
                 and actual["steps"] == length, "Stored result differs from formal training")
        with closing(_selection_history._connect(sqlite3, directory, write=False)) as db:
            training, = db.execute("SELECT training FROM launches ORDER BY rowid DESC LIMIT 1").fetchone()
        record = dict(stored, seed=seed, metrics=_load(path), launch_s=elapsed, training_s=actual["training_seconds"],
                      calibration_s=decision["calibration_seconds"], plan=decision["plan"])
        if decision["source"] == "measured":
            _require(decision["cache_written"] and decision["history_write"]["full_calibration"]
                     and training == record["training_s"], "Missing calibration or formal loop timing")
            chosen = next(c for c in decision["explanation"]["candidates"] if c["ranks"] == stored["ranks"])
            record.update(profiles=_profiles(decision), forecast_training_s=chosen["training_seconds"])
        else:
            _require(training is None, "Fallback must not create independent calibration evidence")
        return record

    initial = preview(steps, "observed")
    _require([r["device"] for r in initial["roster"]] == [accelerator, "cpu"] and initial["source"] == "pending",
             "Expected one requested accelerator and CPU with a cold probe pending")
    key = initial["history_key"]
    records = [train(CALIBRATION_SEED, steps, "observed", label, history, i, force=True)
               for i, label in enumerate(("first", "second"), 1)]
    before = _state(work)
    comparisons = {name: {mode: preview(length, mode) for mode in ("observed", "robust")}
                   for name, length in (("same", steps), ("different", target))}
    cached, zero = preview(steps, "observed", "second"), preview(target, "zero")
    _require(before == _state(work), "Previews changed the source history or cache")
    pairs = []
    if not cached["history"]["invalidate"]:
        for seed, order in HOLDOUTS:
            runs = {}
            for mode in order:
                label = f"{seed}-{mode}"
                private = copytree(history, work / (label + "-history"))
                runs[mode] = train(seed, target, mode, label, private, 3)
            pairs.append(dict(seed=seed, order=order, runs=runs, validation_difference=_gap(runs.values())))
    report = dict(protocol=PROTOCOL, accelerator=accelerator, history_key=key, steps=steps, target_steps=target,
                  time_scope="launch() including selection and feedback, excluding imports, store, previews and copies",
                  accounting=_accounting(records, pairs) if pairs else None,
                  records=records, validation_difference=_gap(records), **comparisons, cached=cached, zero=zero, pairs=pairs)
    status = check(report)
    return dict(report, status=status, passed=status == "verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"))
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check:
        if args.output or args.accelerator:
            parser.error("--check only replays an existing report")
        report = _load(args.check)
        status = check(report)
        _require(report["status"] == status and report["passed"] is (status == "verified"), "Incorrect verdict")
        print(json.dumps(report, allow_nan=False))
    else:
        if not args.accelerator or args.steps < 4 or not args.output or args.output.exists():
            parser.error("Choose --accelerator, at least 4 steps and a new --output file")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory() as temporary:
            report = _exercise(Path(temporary), args.accelerator, args.steps)
        write_json_atomic(args.output, report, overwrite=False, indent=2, trailing_newline=True)
        print(report["status"])
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
