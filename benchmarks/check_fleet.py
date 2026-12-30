"""Check the three-host forecast archive and replay its choices without PyTorch."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median

DEFAULT = Path(__file__).with_name("fleet-dev50.json")
COMMANDS = DEFAULT.with_name("fleet-commands-dev50.json")
SOURCES = ("benchmarks/fleet_forecast.py", "examples/forecast.py",
           "benchmarks/measure_fleet.py", "benchmarks/run_mac_forecast.py")
DEVICES = {"m5mps": (0, "mps"), "m5cpu": (0, "cpu"), "m4mps": (1, "mps"),
           "m4cpu": (1, "cpu"), "linux": (2, "cpu")}
GROUPS = {"pair": [0, 2], "mixed": [0, 4], "trio": [0, 2, 4], "parallel": [1, 3, 4]}
CANDIDATES = [[0], [1], [2], [3], [4], [0, 1], [2, 3], [0, 2], [0, 1, 2, 3, 4], [0, 3], [0, 4]]
AUTO = {"zero": "budget", "probe": "measured", "reuse": "cache"}
ERRORS = ("max_loss_difference", "validation_difference", "max_state_difference",
          "max_optimizer_difference")
TOL = 2e-5


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _winner(rows, steps):
    require([r["ranks"] for r in rows] == CANDIDATES, "candidate list differs")
    for row in rows:
        setup, times = row["setup_seconds"], row["step_seconds"]
        require(number(setup) and setup >= 0 and len(times) == 4 and
                all(number(t) and t > 0 for t in times), "invalid probe times")
        warm = median(times[1:])
        deviation = median(abs(t - warm) for t in times[1:])
        require(row["projected_seconds"] == setup + times[0] + (steps - 1) * warm and
                row["uncertainty_seconds"] == (steps - 1) * deviation, "forecast differs")
    single = best = min(rows[:5], key=lambda r: r["projected_seconds"])
    cost = single["projected_seconds"]
    for row in rows[5:]:
        margin = max(.05 * cost, single["uncertainty_seconds"] + row["uncertainty_seconds"])
        if cost - row["projected_seconds"] > margin and row["projected_seconds"] < best["projected_seconds"]:
            best = row
    return best["ranks"]


def _placement(row):
    mode, decision = row["chosen"], row["selection"]
    if mode in DEVICES or mode == "parallel":
        require(decision is None, "unexpected device selection")
        return GROUPS[mode] if mode == "parallel" else [list(DEVICES).index(mode)]
    require(decision["source"] == AUTO.get(mode, "manual") and
            decision["completed"] == (len(CANDIDATES) if mode == "probe" else 0) and
            decision["wrote"] is (mode == "probe") and number(decision["seconds"]) and
            0 <= decision["seconds"] < row["elapsed_s"], "invalid selection")
    forecasts = decision["forecasts"]
    if mode in ("probe", "reuse"):
        ranks = _winner(forecasts, row["steps"])
    else:
        require(forecasts == [], "unexpected probe")
        ranks = [0] if mode == "zero" else GROUPS[mode]
    # In the two-host mixed control only M5 and Linux register devices.
    require(decision["ranks"] == ([0, 2] if mode == "mixed" else ranks), "wrong device choice")
    return ranks


def _quality(job, steps):
    quality = job["quality"]
    require(quality["quality_ok"] is True and quality["steps"] == quality["optimizer_steps"] == steps
            and quality["normalization"] == "samples" and quality["max_scheduler_difference"] is None,
            "wrong update count or failed quality check")
    require(number(job["validation"]) and job["validation"] >= 0 and
            all(number(quality[k]) and 0 <= quality[k] <= TOL for k in ERRORS), "invalid quality metrics")


def _job(job, steps, ranks):
    _quality(job, steps)
    workers = job["workers"]
    require(len(workers) == len(job["samples"]) == len(ranks), "missing worker")
    for w, samples, rank in zip(workers, job["samples"], ranks):
        require((w["node"], w["device"]) == list(DEVICES.values())[rank], "worker placement differs")
        require(w["digest"] == workers[0]["digest"] and re.fullmatch("[0-9a-f]{64}", w["digest"]),
                "invalid replica digest")
        require(len(w["indices"]) == steps and sum(map(len, w["indices"])) == samples > 0,
                "sample totals differ")
    for step in range(steps):
        indices = [i for w in workers for i in w["indices"][step]]
        require(indices == list(range(7)) and all(type(i) is int for i in indices), "sample coverage differs")
        # Static dispatch gives the remainder to consecutive ranks, rotating each step.
        width = len(ranks)
        expected = [7 // width + int((i - step) % width < 7 % width) for i in range(width)]
        require([len(w["indices"][step]) for w in workers] == expected, "wrong allocation")


def _check_row(row):
    elapsed, wall = row["elapsed_s"], row["wall_s"]
    require(number(elapsed) and number(wall) and 0 < elapsed <= wall, "invalid request duration")
    if row["action"] != "history":
        require(row["action"] == row["chosen"] and row["plan"] is None, "unexpected route")
    jobs = row["jobs"]
    require([j["seed"] for j in jobs] == row["seeds"], "seed order differs")
    ranks = _placement(row)
    parallel = row["chosen"] == "parallel"
    for i, job in enumerate(jobs):
        require(number(job["train_s"]) and 0 < job["train_s"] <= elapsed, "invalid training time")
        _job(job, row["steps"], [ranks[i]] if parallel else ranks)
    if parallel:
        spans = row["spans"]
        require(len(spans) == 3 and all(number(a) and number(b) and 0 <= a < b <= elapsed
                and b - a >= j["train_s"] for (a, b), j in zip(spans, jobs)), "invalid parallel times")
        require(max(a for a, b in spans) < min(b for a, b in spans), "parallel requests did not overlap")
    else:
        require("spans" not in row and sum(j["train_s"] for j in jobs) <= elapsed, "invalid serial timing")


def _history(blocks, controls):
    prices = {}
    for name in controls:
        first, second = (block[name]["elapsed_s"] for block in blocks[:2])
        # A change strictly above 15% retires the earlier measurement.
        diff, limit = abs(second - first), .15 * first
        changed = diff > limit and not math.isclose(diff, limit, rel_tol=1e-12)
        prices[name] = second if changed else median([first, second])
    single = min(DEVICES, key=lambda name: (prices[name], name))
    joint = min((k for k in GROUPS if k in prices),
                key=lambda k: (prices[k], sorted(list(DEVICES)[i] for i in GROUPS[k])))
    use_joint = prices[joint] < .95 * prices[single]
    chosen = joint if use_joint else single
    reason = "insufficient_gain" if not use_joint and prices[joint] < prices[single] else "fastest"
    expected = dict(source="joint" if use_joint else "single", reason=reason,
                    seconds=prices, predicted_s=prices[chosen])
    for group in blocks[2:]:
        held = group["history"]
        require(held["chosen"] == chosen and held["plan"] == expected, "history decision differs")
    return chosen


def _workload(blocks, count):
    controls = [*DEVICES, "pair", "mixed", "trio"]
    if count == 3:
        controls.append("parallel")
    first = blocks[0]["m5cpu"]["seeds"][0]
    spread = 0.
    for block, group in enumerate(blocks):
        actions = set(controls)
        if block >= 2:
            actions.add("history")
            if count == 1:
                actions.update(AUTO)
        require(group.keys() == actions, "incomplete action matrix")
        start = first + block * 10
        for row in group.values():
            require(row["seeds"] == list(range(start, start + count)), "different seeds in block")
            _check_row(row)
        for jobs in zip(*(row["jobs"] for row in group.values())):
            scores = [job["validation"] for job in jobs]
            spread = max(spread, max(scores) - min(scores))
        if "probe" in group:
            require(group["probe"]["selection"]["forecasts"] == group["reuse"]["selection"]["forecasts"],
                    "cached profiles differ")
    require(spread <= TOL, "same seed diverged")
    choice = _history(blocks, controls)
    cases = []
    for block, group in enumerate(blocks[2:], 2):
        times = {k: row["wall_s"] for k, row in group.items()}
        best = min(controls, key=times.get)
        gaps = {k: 100 * (t / times[best] - 1) for k, t in times.items()}
        cases.append(dict(block=block, seeds=group["history"]["seeds"], wall_s=times,
                          best_manual=best, best_single=min(DEVICES, key=times.get), gap_pct=gaps))
    gaps = [case["gap_pct"]["history"] for case in cases]
    return dict(acquisition_s=sum(row["wall_s"] for group in blocks[:2] for row in group.values()),
                max_validation_spread=spread, history_choice=choice,
                history_median_gap_pct=median(gaps), history_worst_gap_pct=max(gaps),
                median_wall_s={k: median(case["wall_s"][k] for case in cases) for k in blocks[2]},
                cases=cases)


def verify(data):
    try:
        require(data["schema"] == 1 and type(data["schema"]) is int, "wrong schema")
        root = Path(__file__).resolve().parents[1]
        require(data["files"] == {name: sha256((root / name).read_bytes()).hexdigest() for name in SOURCES},
                "benchmark sources differ")
        matrix = {count: [{} for _ in range(4)] for count in (1, 3)}
        for row in data["rows"]:
            count, block = len(row["seeds"]), row["block"]
            require(type(block) is int and 0 <= block < 4 and all(type(s) is int for s in row["seeds"])
                    and row["steps"] == {1: 12, 3: 48}[count], "unexpected workload")
            group = matrix[count][block]
            require(row["action"] not in group, "duplicate action")
            group[row["action"]] = row
        single, sweep = (_workload(groups, n) for n, groups in matrix.items())
        jobs = [job for row in data["rows"] for job in row["jobs"]]
        return dict(trials=len(data["rows"]), jobs=len(jobs), single=single, sweep=sweep,
                    errors={k: max(j["quality"][k] for j in jobs) for k in ERRORS})
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError(f"malformed fleet report: {exc}") from exc


def _receipt(row, steps, seeds):
    require(row["steps"] == steps and row["seeds"] == seeds and row["recorded"] == "recorded"
            and row["plan_only"] is False and number(row["wall_s"]) and row["wall_s"] > 0,
            "not a completed request")
    require([j["seed"] for j in row["results"]] == seeds, "unexpected job order")
    for j in row["results"]:
        _quality(j, steps)
        require(j["samples"] == [steps * 7], "incomplete job")


def verify_commands(main, commands):
    """Cross-check the supplementary CLI receipts against the frozen price observations."""
    root = Path(__file__).resolve().parents[1]
    scripts = (*SOURCES[:3], "examples/fleet_request.py", "benchmarks/recheck_fleet.py")
    require(commands["files"] == {p: sha256((root / p).read_bytes()).hexdigest() for p in scripts},
            "command sources differ")
    plans = {len(r["seeds"]): r for r in main["rows"] if r["action"] == "history"}
    prior = {n: r["plan"]["seconds"] for n, r in plans.items()}
    single = min(DEVICES, key=prior[3].get)
    group = plans[3]["chosen"]

    def observations(mode):
        values = [r["elapsed_s"] for r in main["rows"] if len(r["seeds"]) == 3
                  and r["block"] < 2 and r["action"] == mode]
        if abs(values[1] - values[0]) > .15 * values[0]:
            return values[1:]
        return values

    base, challenger = observations(single), observations(group)
    guard = (group in GROUPS and
             (min(len(base), len(challenger)) < 2 or max(challenger) >= .95 * min(base)))
    outcomes = {}
    first = commands["rows"][0]["seeds"][0]
    require(len(commands["rows"]) == 24, "invalid command count")
    for n, variants in ((1, ("auto", "linux")), (3, ("auto", "safe", "parallel", "m4cpu"))):
        rows = [r for r in commands["rows"] if len(r["seeds"]) == n]
        require(len(rows) == 4 * len(variants), "incomplete cold-start matrix")
        times = {k: [] for k in variants}
        for i in range(4):
            seed = first + i * 10 + (100 if n == 3 else 0)
            block = rows[i * len(variants):(i+1) * len(variants)]
            for row, k in zip(block, variants[i % len(variants):] + variants[:i % len(variants)]):
                _receipt(row, 12 if n == 1 else 48, list(range(seed, seed + n)))
                auto = k in ("auto", "safe")
                winner = plans[n]["chosen"] if auto else k
                reason = plans[n]["plan"]["reason"] if auto else "manual"
                if k == "safe" and guard:
                    winner, reason = single, "uncertain_gain"
                require(row["variant"] == k and row["requested"] == ("auto" if auto else k)
                        and row["chosen"] == winner and row["conservative"] is (k == "safe")
                        and row["reason"] == reason
                        and row["unavailable"] == [] and row["prices_s"] == (prior[n] if auto else {}),
                        "wrong command route or prior")
                require(number(row["command_s"]) and row["command_s"] >= row["wall_s"], "invalid command duration")
                times[k].append(row["command_s"])
            for group in zip(*(r["results"] for r in block)):
                values = [j["validation"] for j in group]
                require(max(values) - min(values) <= TOL, "command validation diverged")
        best = [min(times[k][i] for k in variants if k not in ("auto", "safe")) for i in range(4)]
        gaps = {k: [100 * (x / y - 1) for x, y in zip(times[k], best)] for k in ("auto", "safe") if k in times}
        outcomes["single" if n == 1 else "sweep"] = dict(
            median_s={k: median(v) for k, v in times.items()},
            gap_pct={k: dict(median=median(v), worst=max(v)) for k, v in gaps.items()})
    # These four follow-up executions used respectively one, zero, zero and zero helpers.
    require(len(commands["absence"]) == 4, "missing fallback")
    for row, seed, count, chosen, absent, reason in zip(
            commands["absence"], (95401, 95411, 95421, 95422), (1, 3, 1, 1),
            ("m4cpu", "m5cpu", "m5cpu", "m5cpu"), ({2}, {1, 2}, {1, 2}, {1, 2}),
            ("fastest", "fastest", "no_eligible_history", "fastest")):
        _receipt(row, 12 if count == 1 else 48, list(range(seed, seed+count)))
        excluded = {name for name, (node, _) in DEVICES.items() if node in absent}
        excluded.update(k for k, ranks in GROUPS.items() if (count == 3 or k != "parallel")
                        and any(list(DEVICES.values())[r][0] in absent for r in ranks))
        require(row["requested"] == "auto" and row["chosen"] == chosen and row["reason"] == reason
                and row["unavailable"] == sorted(excluded) and not excluded.intersection(row["prices_s"])
                and (not row["prices_s"] if reason == "no_eligible_history"
                     else min(row["prices_s"], key=row["prices_s"].get) == chosen), "wrong fallback")
    return outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT)
    args = parser.parse_args()
    main = json.loads(args.report.read_bytes())
    result = verify(main)
    if args.report == DEFAULT:
        result["commands"] = verify_commands(main, json.loads(COMMANDS.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
