"""Recompute two-Mac placement and quality summaries without training or PyTorch."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

if __package__:
    from .measure_mac_routes import FIXED, schedule
else:
    from measure_mac_routes import FIXED, schedule


HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "mac-routes-dev50.json"
NAMES = ("local-mps", "local-cpu", "remote-mps", "remote-cpu")
CANDIDATES = [[0], [1], [2], [3], [0, 1], [2, 3], [0, 2], [0, 1, 2, 3], [0, 3]]
ERRORS = ("max_loss_difference", "validation_difference", "max_state_difference",
          "max_optimizer_difference")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _decision(action, selected, wall):
    expected = dict(probe="measured", reuse="cache", zero="budget", pair="manual")
    require(selected["source"] == expected[action] and number(selected["selection_s"]) and
            0 <= selected["selection_s"] < wall, "invalid selection")
    require(selected["completed"] == (9 if action == "probe" else 0) and
            selected["cached"] is (action == "probe"), "invalid calibration counts")
    rows = selected["forecasts"]
    ranks = selected["selected"]
    if action in ("pair", "zero"):
        require(not rows and ranks == ([0, 2] if action == "pair" else [0]), "invalid placement")
    else:
        require([r["ranks"] for r in rows] == CANDIDATES, "candidate list changed")
        for r in rows:
            times = r["step_seconds"]
            setup = r["setup_seconds"]
            require(number(setup) and setup >= 0 and len(times) == 4 and
                    all(number(t) and t > 0 for t in times), "missing trial timing")
            warm = median(times[1:])
            dispersion = median(abs(t-warm) for t in times[1:])
            require(r["projected_seconds"] == setup + times[0] + 11 * warm and
                    r["uncertainty_seconds"] == 11 * dispersion, "forecast differs")
        single = min(rows[:4], key=lambda r: r["projected_seconds"])
        cost = single["projected_seconds"]
        winner = single
        for r in rows[4:]:
            floor = max(.05 * cost, single["uncertainty_seconds"] + r["uncertainty_seconds"])
            if cost - r["projected_seconds"] > floor and r["projected_seconds"] < winner["projected_seconds"]:
                winner = r
        require(winner["ranks"] == ranks, "unexpected winner")
    return [NAMES[i] for i in ranks]


def _check_row(row, identity, revision):
    seed, action, variant = identity
    receipt = row["receipt"]
    wall = row["wall_s"]
    require((row["seed"], row["action"], row["variant"]) == identity and
            number(wall) and wall > 0, "wrong trial order or timing")
    require(receipt["revision"] == revision and receipt["seed"] == seed and receipt["steps"] == 12,
            "inconsistent worker inputs")
    if variant == "direct":
        node, device = action.split("-")
        require(receipt["protocol"] == "mac-forecast-v1" and receipt["mode"] == device and
                receipt["node"] == int(node == "remote"), "direct control differs")
        placement = [action]
    else:
        require(receipt["protocol"] == "mac-route-v1" and receipt["action"] == action, "unexpected action")
        mode = receipt["mode"]
        if action != "history":
            require(mode == action and receipt["plan"] is None, "conflicting route")
        else:
            require(mode in FIXED and receipt["plan"]["selected"], "no history decision")
        if mode in NAMES:
            require(receipt["selection"] is None, "single worker unexpectedly coordinated")
            placement = [mode]
        else:
            placement = _decision(mode, receipt["selection"], wall)
    result = receipt["result"]
    quality = result["quality"]
    require(quality["quality_ok"] is True and quality["steps"] == quality["optimizer_steps"] == 12 and
            quality["normalization"] == "samples" and quality["max_scheduler_difference"] is None,
            "failed quality check")
    require(all(number(quality[k]) and 0 <= quality[k] <= 2e-5 for k in ERRORS), "reference discrepancy")
    require(number(result["validation"]) and len(result["losses"]) == 12 and
            all(number(s) and s >= 0 for s in result["losses"]), "bad metrics")
    require(all(0 < result[k] < wall for k in ("update_and_validation_s", "reference_check_s")),
            "training duration out of range")
    workers = result["workers"]
    require(len(workers) == len(placement) == len(result["samples"]), "missing worker")
    for rank, (name, worker) in enumerate(zip(placement, workers)):
        node, device = name.split("-")
        require((worker["node"], worker["device"], worker["rank"]) == (int(node == "remote"), device, rank),
                "participant differs from placement")
        require(worker["state"] == workers[0]["state"] and len(worker["state"]) == 64, "replicas differ")
        require(len(worker["indices"]) == 12 and
                sum(map(len, worker["indices"])) == result["samples"][rank] > 0, "sample counts differ")
    for step in range(12):
        require(sum((w["indices"][step] for w in workers), []) == list(range(7)), "sample coverage differs")


def _history(prior, held):
    observations = held["plan"]["observations"]
    prices = {}
    for o in observations:
        group = o["assignments"]["forecast"]
        mode = "pair" if group == ["local-mps","remote-mps"] else group[0]
        require(mode in FIXED and mode not in prices and group == ([mode] if mode != "pair" else
                ["local-mps", "remote-mps"]), "incorrect history source")
        require(o["samples"] == 1 and o["rejection"] is None and o["retries"] == 0 and
                0 < o["seconds"] <= prior[mode]["wall_s"], "bad prior timing")
        prices[mode] = o["seconds"]
    require(set(prices) == set(FIXED), "missing fixed history")
    best = min(NAMES, key=prices.get)
    if prices["pair"] < .95 * prices[best]:
        best = "pair"
    require(best == held["mode"] and prices[best] == held["plan"]["predicted_s"], "incorrect prediction")
    return prices


def _hash(source):
    return hashlib.sha256(source).hexdigest()


def _seal(data):
    return _hash(json.dumps(data, sort_keys=True, allow_nan=False,
                            separators=(",", ":")).encode())


def _spread(values):
    return dict(min=min(values), median=median(values), max=max(values))


def summary(rows, first):
    order = list(schedule(first))
    require(len(rows) == len(order) == 54, "incomplete matrix")
    revision = _hash((HERE / "mac_forecast.py").read_bytes() +
                     (HERE.parent / "examples/forecast.py").read_bytes())
    index = {}
    errors = {key: [] for key in ERRORS}
    versions = set()
    for key, row in zip(order, rows):
        _check_row(row, key, revision)
        seed, action, variant = key
        index.setdefault(seed, {}).setdefault(variant, {})[action] = row
        r = row["receipt"]
        versions.add((r["trainer"], r["torch"]))
        for label in ERRORS:
            errors[label].append(r["result"]["quality"][label])
    require(len(versions) == 1, "training versions differ")
    trainer, torch = versions.pop()
    comparison = dict(trainer=trainer, torch=torch, first_seed=first, trials=len(rows),
                      errors={key: max(values) for key, values in errors.items()},
                      controls={}, cases=[], routes={})
    for group in index.values():
        all_results = [row["receipt"]["result"] for arm in group.values() for row in arm.values()]
        for vector in ([r["validation"], *r["losses"]] for r in all_results):
            reference = all_results[0]
            baseline = [reference["validation"], *reference["losses"]]
            require(max(abs(a-b) for a, b in zip(vector, baseline)) <= 2e-5, "same seed diverged")
    savings = []
    for variant in ("base", "full"):
        prior = index[first][variant]
        cost = sum(p["wall_s"] for p in prior.values())
        comparison["controls"][variant] = dict(acquisition_s=cost)
        observed = None
        differences = {k: [] for k in ("history", "zero", "probe", "reuse", "pair")}
        for seed in (first+1, first+2):
            controls = index[seed]["direct"]
            best = min(controls, key=lambda k: controls[k]["wall_s"])
            best_s = controls[best]["wall_s"]
            arm = index[seed][variant]
            timings = {k: row["wall_s"] for k, row in arm.items()}
            held = arm["history"]["receipt"]
            prices = _history(prior, held)
            require(observed is None or prices == observed, "prior changed between holdouts")
            observed = prices
            probe, hit = [arm[k]["receipt"]["selection"] for k in ("probe", "reuse")]
            require(probe["forecasts"] == hit["forecasts"] and probe["selected"] == hit["selected"],
                    "cached profiles differ")
            comparison["cases"].append(dict(
                variant=variant, seed=seed, direct={k: r["wall_s"] for k, r in controls.items()},
                best_direct=best, best_direct_s=best_s, timings=timings,
                prior_choice=held["mode"], probe_choice=[NAMES[r] for r in probe["selected"]],
                calibration_s=probe["selection_s"], cache_selection_s=hit["selection_s"]))
            for mode in differences:
                differences[mode].append(100*(timings[mode]/best_s-1))
            if variant == "base":
                for k in FIXED:
                    savings.append(index[seed]["full"][k]["wall_s"] - timings[k])
        comparison["routes"][variant] = {name: _spread(values) for name, values in differences.items()}
    comparison["paired_control_savings_s"] = _spread(savings)
    return comparison


def _scripts():
    return {name: _hash((HERE / name).read_bytes()) for name in
            ("mac_forecast.py", "run_mac_forecast.py", "measure_mac_routes.py")}


def collect(directory, first):
    files = [f"{seed}-{mode}-{var}.json" for seed, mode, var in schedule(first)]
    require({p.name for p in directory.glob("*.json")} == set(files), "unexpected trial files")
    rows = [json.loads((directory / f).read_bytes()) for f in files]
    data = dict(protocol="two-mac-forecast-v1", first_seed=first, sources=_scripts(),
                summary=summary(rows, first), rows=rows)
    return dict(data, sha256=_seal(data))


def verify(data):
    content = {k:v for k,v in data.items() if k != "sha256"}
    require(_seal(content) == data["sha256"], "checksum mismatch")
    require(data["protocol"] == "two-mac-forecast-v1" and data["sources"] == _scripts(),
            "wrong benchmark files")
    result = summary(data["rows"], data["first_seed"])
    require(result == data["summary"], "summary differs")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", type=Path)
    p.add_argument("--first-seed", type=int, default=84521)
    p.add_argument("--report", type=Path, default=DEFAULT)
    args = p.parse_args()
    if args.collect:
        data = collect(args.collect, args.first_seed)
        verify(data)
        with args.report.open("x", encoding="utf-8") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
    print(json.dumps(verify(json.loads(args.report.read_bytes())), allow_nan=False))


if __name__ == "__main__":
    main()
