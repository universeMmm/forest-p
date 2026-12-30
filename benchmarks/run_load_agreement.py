"""Measure guarded calibration agreement at natural CPU load with a fixed four-launch cap.

Only summary.json is for sharing. Keep the private history, inputs and raw
outputs local. Timers include each complete training subprocess and exclude
fixture creation, SQLite checks and copying each arm's frozen evidence.
"""
import argparse
from contextlib import closing
from pathlib import Path
from shutil import copytree
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.compare_device_selection import run, verify
from benchmarks.qwen_cluster import _digest
from benchmarks.report import write_json_atomic
from benchmarks.run_calibration_agreement import GROUPS, _options, _policy_digest, _stored
from benchmarks.run_cpu_load import TOLERANCE, _digest as _file_hash, _methods
from benchmarks.run_cpu_switch import _profiles
from benchmarks.run_profile_reuse import _summary
from benchmarks.summarize_qwen_trials import _load
from forest_p import _selection_history as history
from forest_p._device_selection import AutoDevices, _rescore_profiles


PROTOCOL = "tiny-load-agreement-v1"
COLLECT = (54001, 54002, 54003, 54004)
BUDGETS = (320, 512, 768)
ARMS = ("single", "joint", "cache", "strict")
CASES = ((54010, ARMS), (54011, ARMS[::-1]))


def _policy(method, steps):
    collect = method == "collect"
    return AutoDevices(lambda: None, steps, "tiny", history_dir="H", cache_dir="C", check_cpu_load=True,
                       repeats=5, root_node=0, inline_single=True, require_calibration_agreement=method == "strict",
                       max_probe_fraction=None if collect else .25, probe_budget_seconds=None if collect else 0.)


def _choice(trials):
    scores = []
    for steps in BUDGETS:
        selection, evidence = _rescore_profiles(_policy("strict", steps), None, trials, [])
        scores.append(dict(steps=steps, selected_ranks=selection and selection["selected_ranks"], **evidence))
    joint = next((s["steps"] for s in scores if s["selected_ranks"] == [0, 1]), None)
    return dict(steps=joint or 320, joint_accepted=joint is not None, scores=scores)


def _count(directory):
    import sqlite3

    if not (directory / history._FILE).exists():
        return 0
    with closing(history._connect(sqlite3, directory, write=False)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='launches'").fetchone():
            return 0
        return db.execute("SELECT count(*) FROM launches").fetchone()[0]


def _cache(directory, decision):
    paths = list(directory.glob("*.json"))
    if not decision or not decision["cache_written"]:
        if paths:
            raise ValueError("Unexpected cache after guarded selection")
        return None
    path, = paths
    entry = _load(path)
    key = _policy_digest((_policy_digest((path.stem, ())), "cpu-clear-v1"))
    if (key != decision["history_key"] or entry.get("cpu_load") != "clear-v1"
            or not 0 <= time.time() - entry["time"] <= 3600
            or _digest(entry["profiles"]) != _digest(_profiles(decision))):
        raise ValueError("Changed or expired guarded cache")
    return dict(cache_key=path.stem, cache_sha256=_file_hash(path), profiles_sha256=_digest(entry["profiles"]))


def _snapshot(directory, cache, records):
    if _count(directory) != len(records):
        raise ValueError("Changed calibration history")
    trials, latest, digest = [], None, None
    if records:
        latest = records[-1][1]["device_selection"]
        digest = _file_hash(directory / history._FILE)
        trials = history.calibration_profiles(directory, latest["history_key"], 320, GROUPS, repeats=5)
        expected = [(128, dict(seconds=r["selection_s"], candidates=_profiles(r["device_selection"])))
                    for _, r in records]
        # The selector can discard both committed trials on prediction drift.
        if trials and _digest(trials) != _digest(expected):
            raise ValueError("Changed calibration window")
    snapshot = dict(seeds=[seed for seed, _ in records], history_sha256=digest, eligible=len(trials),
                    trials_sha256=_digest(trials), cache=_cache(cache, latest))
    return snapshot, trials


def _feedback(row, directory, previous, collect):
    decision = row["device_selection"]
    receipt = row["history_write"]
    recorded = receipt["status"] == "recorded"
    count = _count(directory)
    if (count != previous + int(recorded) or receipt["full_calibration"] is not (recorded and collect)
            or ("after_training" in decision["cpu_load"]) != ("history_key" in decision)):
        raise ValueError("History receipt does not match the database or load checks")
    row["history_count"] = count
    row["stored"] = _stored(directory, count, decision["history_key"]) if recorded else None
    if recorded and collect:
        trial = dict(seconds=row["selection_s"], candidates=_profiles(decision))
        if row["stored"]["calibration_sha256"] != _digest(trial) or not decision["cache_written"]:
            raise ValueError("Recorded calibration is missing its matching guarded cache or timings")


def measure(folder, accelerator):
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    directory, latest = folder / "history", folder / "empty"
    directory.mkdir()
    latest.mkdir()
    records = []
    keys = set()
    data = dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
                tolerance=TOLERANCE, complete=False, cases=[])

    def save():
        write_json_atomic(folder / "summary.json", data, trailing_newline=True)

    def launch(seed, steps, order):
        work = folder / str(seed)
        work.mkdir()
        args = ["--workload", "tiny", "--batch", 64, "--steps", steps, "--seed", seed,
                "--cpu-threads", 4, "--fixture", work / "input.pt"]
        run([*args, "--make-fixture"])
        case = dict(seed=seed, steps=steps, order=list(order), runs={})
        data["cases"].append(case)
        reference = None
        for method in order:
            dest = work / (method + ".json")
            fixed = method in ("single", "joint")
            collect = method == "collect"
            if fixed:
                flags = _methods(work, accelerator)[method]
            else:
                if collect:
                    current, cache = directory, work / "cache"
                    cache.mkdir()
                else:
                    current = copytree(directory, work / method / "history")
                    cache = copytree(latest, work / method / "cache")
                    evidence, _ = _snapshot(current, cache, records)
                    if evidence != data["baseline"]:
                        raise ValueError("Changed calibration baseline")
                flags = [*_options(method, current, cache), "--check-cpu-load"]
            wall = run([*args, *flags, "--output", dest])
            result = _load(dest)
            if reference is None:
                reference = result
                case.update(fixture=result["fixture_identity"], source_sha256=_digest(result["source_sha256"]),
                            workload_config=result["workload_config"], optimizer=result["optimizer"])
            delta = verify(reference, result, TOLERANCE)
            # A guarded cache arm can also be a load fallback or a cache miss.
            label = "checked" if method == "cache" else method
            row = _summary(result, wall, label, accelerator, seed, steps, delta)
            case["runs"][method] = row
            if not fixed:
                row["history_write"] = result["history_write"]
            save()
            if any(abs(r["loss"] - row["loss"]) > TOLERANCE for r in case["runs"].values()):
                raise ValueError("Pairwise validation failed")
            if not fixed:
                decision = row["device_selection"]
                if "history_key" in decision:
                    keys.add(decision["history_key"])
                if len(keys) > 1:
                    raise ValueError("Changed workload history key")
                _feedback(row, current, len(records), collect)
                if collect:
                    row["cache"] = _cache(cache, decision)
                else:
                    row["baseline"] = evidence
                    plan = decision["plan"]
                    committed = records[-1][1]["device_selection"] if records else None
                    if (plan["completed_candidates"] or plan["budget_seconds"] != 0 or decision["cache_written"]
                            or _cache(cache, committed) != evidence["cache"]
                            or _snapshot(directory, latest, records)[0] != evidence):
                        raise ValueError("Unexpected probe or change to frozen evidence")
                save()
            print(seed, steps, method, row["source"], row["devices"], row.get("history_write", {}).get("reason"),
                  f'wall={wall:.3f}', f'select={row["selection_s"]:.3f}', f'loss={row["loss"]:.8f}', flush=True)
        return case

    for seed in COLLECT:
        row = launch(seed, 128, ("collect",))["runs"]["collect"]
        if row["stored"]:
            records.append((seed, row))
            latest = folder / str(seed) / "cache"
        if len(records) == 2:
            break
    data["baseline"], trials = _snapshot(directory, latest, records)
    data["choice"] = _choice(trials)
    save()
    print("retained", data["baseline"]["seeds"], "eligible", len(trials), "steps", data["choice"]["steps"], flush=True)
    for seed, order in CASES:
        launch(seed, data["choice"]["steps"], order)
    data["complete"] = True
    save()
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), required=True)
    args = parser.parse_args(argv)
    measure(args.output, args.accelerator)


if __name__ == "__main__":
    main()
