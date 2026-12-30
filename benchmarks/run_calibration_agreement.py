"""Compare ordinary cache, repeated calibration agreement and direct fallback.

Run once into a new private directory. Only summary.json is for sharing.
Each held-out automatic launch gets a fresh copy of the same two-row history.
External CPU observations, copies and fixture preparation are outside run().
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
from benchmarks.run_cpu_load import TOLERANCE, _digest as _file_hash, _methods
from benchmarks.run_cpu_switch import _profiles
from benchmarks.run_profile_reuse import _summary
from benchmarks.summarize_qwen_trials import _load
from forest_p import _cpu_load, _selection_history as history
from forest_p._device_selection import _digest as _policy_digest

PROTOCOL = "tiny-calibration-agreement-v1"
ARMS = ("single", "joint", "cache", "strict", "budget")
CASES = ((53901, 128, ("collect",)), (53902, 128, ("collect",)),
         (53910, 320, ARMS), (53911, 512, ARMS[::-1]))
EARLIER_CASES = ((53920, 320, ARMS[::-1]), (53921, 512, ARMS))
EXTENDED = "tiny-calibration-agreement-earlier-v1"
GROUPS = ((0,), (1,), (0, 1))


def _cache(cache, key, profiles):
    path, = cache.glob("*.json")
    entry = _load(path)
    if (set(entry) != {"time", "profiles"} or _policy_digest((path.stem, ())) != key
            or _digest(entry["profiles"]) != _digest(profiles)
            or not 0 <= time.time() - entry["time"] <= 3600):
        raise ValueError("Unexpected raw cache, workload or age")
    return dict(cache_sha256=_file_hash(path), cache_key=path.stem, profiles_sha256=_digest(profiles))


def _stored(folder, count, key):
    """Keep only numeric feedback and content hashes, never the SQLite file or wall-clock dates."""
    import json
    import sqlite3

    with closing(history._connect(sqlite3, folder, write=False)) as db:
        rows = db.execute("""SELECT digest, steps, ranks, source, elapsed, predicted, failure, calibration,
                             first_batch, timestamp FROM launches ORDER BY rowid""").fetchall()
    if len(rows) != count:
        raise ValueError("Missing or unexpected history entry")
    digest, steps, ranks, source, elapsed, predicted, failure, calibration, first, stamp = rows[-1]
    if digest != key or failure is not None or not 0 <= time.time() - stamp <= 3600:
        raise ValueError("Unexpected history key, failure or age")
    return dict(steps=steps, ranks=list(map(int, ranks.split(","))), source=source, elapsed_s=elapsed,
                predicted_s=predicted, first_batch=json.loads(first) if first else None,
                calibration_sha256=_digest(json.loads(calibration)) if calibration else None)


def _baseline(directory, cache, key, trials, steps, cache_index=1):
    matches = history.calibration_profiles(directory, key, steps, GROUPS, repeats=5)
    if len(matches) != 2 or _digest(matches) != _digest(trials):
        raise ValueError("Two eligible full calibrations were not retained in launch order")
    return dict(history_sha256=_file_hash(directory / history._FILE), trials_sha256=_digest(matches),
                **_cache(cache, key, matches[cache_index][1]["candidates"]))


def _automatic(method, work, directory, cache, trials, key, baseline, steps, cache_index):
    if method == "collect":
        return directory, cache, None
    private = work / method
    copied = copytree(directory, private / "history")
    raw = copytree(cache, private / "cache") if method != "budget" else None
    evidence = _baseline(copied, raw or cache, key, trials, steps, cache_index)
    if evidence != baseline:
        raise ValueError("Frozen baseline changed before a launch")
    if raw is None:
        for field in ("cache_sha256", "cache_key", "profiles_sha256"):
            del evidence[field]
    return copied, raw, evidence


def _options(method, directory, cache):
    options = ["--mode", "cluster", "--device-policy", "auto", "--history-dir", directory]
    if cache is not None:
        options += ["--selection-cache", cache]
    if method == "collect":
        return [*options, "--calibrate"]
    if method == "strict":
        options.append("--require-calibration-agreement")
    return [*options, "--probe-budget-seconds", 0]


def _check_launch(row, method, key):
    decision = row["device_selection"]
    expected = {"collect": ("measured",), "cache": ("cache",), "strict": ("profiles", "budget"),
                "budget": ("budget",)}
    collect = method == "collect"
    plan = decision["plan"]
    if (decision["history_key"] != key or row["source"] not in expected[method]
            or decision["cache_written"] is not collect or "cpu_load" in decision
            or plan["completed_candidates"] != (3 if collect else 0)
            or not collect and plan["budget_seconds"] != 0):
        raise ValueError(f"Unexpected {method} selection or probes")
    if method == "strict" and plan["profile_reuse"]["cache_status"] != "matched":
        raise ValueError("Strict path did not verify the supplied calibration")


def _earlier(source, accelerator):
    """Re-use only the original calibration snapshots. Never train in the primary directory."""
    from benchmarks.check_calibration_agreement import replay

    data = _load(source / "summary.json")
    if data["protocol"] != PROTOCOL or data["accelerator"] != accelerator:
        raise ValueError("Use the completed primary study on this accelerator")
    replay(data)
    first, second = (c["runs"]["collect"] for c in data["cases"][:2])
    key = first["device_selection"]["history_key"]
    trials = [(128, dict(seconds=r["selection_s"], candidates=_profiles(r["device_selection"])))
              for r in (first, second)]
    folder = source / "history"
    if _baseline(folder, source / "C2", key, trials, 320) != data["baseline"]:
        raise ValueError("Changed primary calibration snapshot")
    earlier = _baseline(folder, source / "C1", key, trials, 320, 0)
    if earlier != dict(data["baseline"], **first["cache"]):
        raise ValueError("Changed first calibration snapshot")
    data.update(protocol=EXTENDED, primary_sha256=_digest(data), earlier_baseline=earlier, complete=False)
    return data, key, trials, earlier


def measure(folder, accelerator, *, earlier_cache_from=None):
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    directory = folder / "history"
    data = dict(protocol=PROTOCOL, accelerator=accelerator, batch=64, precision="float32", cpu_threads=4,
                tolerance=TOLERANCE, complete=False, cases=[])
    key, baseline, trials = None, None, []
    cases, cache_index = CASES, 1
    if earlier_cache_from is not None:
        directory = earlier_cache_from / "history"
        data, key, trials, baseline = _earlier(earlier_cache_from, accelerator)
        cases, cache_index = EARLIER_CASES, 0

    def save():
        write_json_atomic(folder / "summary.json", data, trailing_newline=True)

    for index, (seed, steps, order) in enumerate(cases):
        work = folder / str(seed)
        work.mkdir()
        cache = (earlier_cache_from / "C1" if earlier_cache_from is not None
                 else folder / ("C1" if index == 0 else "C2"))
        args = ["--workload", "tiny", "--batch", 64, "--steps", steps, "--seed", seed,
                "--cpu-threads", 4, "--fixture", work / "input.pt"]
        run([*args, "--make-fixture"])
        case = dict(seed=seed, steps=steps, order=list(order), runs={})
        data["cases"].append(case)
        reference = None
        for method in order:
            dest = work / (method + ".json")
            fixed = method in ("single", "joint")
            if fixed:
                flags = _methods(work, accelerator)[method]
            else:
                current, raw, evidence = _automatic(method, work, directory, cache, trials, key, baseline, steps,
                                                    cache_index)
                flags = _options(method, current, raw)
            before = _cpu_load.observe()
            wall = run([*args, *flags, "--output", dest])
            after = _cpu_load.observe()
            result = _load(dest)
            if reference is None:
                reference = result
                case.update(fixture=result["fixture_identity"], source_sha256=_digest(result["source_sha256"]),
                            workload_config=result["workload_config"], optimizer=result["optimizer"])
            delta = verify(reference, result, TOLERANCE)
            row = _summary(result, wall, method, accelerator, seed, steps, delta)
            row.update(before=before, after=after)
            case["runs"][method] = row
            save()
            if any(abs(r["loss"] - row["loss"]) > TOLERANCE for r in case["runs"].values()):
                raise ValueError("Pairwise validation failed")
            if not fixed:
                decision = row["device_selection"]
                key = key or decision["history_key"]
                _check_launch(row, method, key)
                row["stored"] = _stored(current, index + 1 if method == "collect" else 3, key)
                if method == "collect":
                    profiles = _profiles(decision)
                    trial = dict(seconds=row["selection_s"], candidates=profiles)
                    if row["stored"]["calibration_sha256"] != _digest(trial):
                        raise ValueError("Incomplete calibration history")
                    row["cache"] = _cache(raw, key, profiles)
                    trials.append((steps, trial))
                    if len(trials) == 2:
                        data["baseline"] = baseline = _baseline(directory, cache, key, trials, CASES[2][1])
                else:
                    row["baseline"] = evidence
                    frozen = data["cases"][cache_index]["runs"]["collect"]["cache"]
                    if raw and _cache(raw, key, trials[cache_index][1]["candidates"]) != frozen:
                        raise ValueError("A held-out launch modified its cache")
                    if _baseline(directory, cache, key, trials, steps, cache_index) != baseline:
                        raise ValueError("A held-out launch modified the original calibration")
                save()
            print(seed, steps, method, row["source"], row["devices"], before["status"], after["status"],
                  f'wall={wall:.3f}', f'select={row["selection_s"]:.3f}', f'loss={row["loss"]:.8f}', flush=True)
    data["complete"] = True
    save()
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), required=True)
    parser.add_argument("--earlier-cache-from", type=Path,
                        help="Compare the original first cache on new seeds after the primary study.")
    args = parser.parse_args(argv)
    measure(args.output, args.accelerator, earlier_cache_from=args.earlier_cache_from)


if __name__ == "__main__":
    main()
