"""Verify archived three-host recovery receipts without PyTorch or a live cluster."""
import argparse
import json
import math
from pathlib import Path
import re


DEFAULT = Path(__file__).with_name("cluster-recovery-dev50.json")
PHASES = ("reference", "fault", "same", "strict", "shrink", "repeat")
CURSORS = {"reference": 0, "same": 2, "shrink": 2, "repeat": 4}
DEVICES = ("mps", "mps", "cpu")
# Seven samples per step, with the extra sample rotating by absolute step.
FULL = [[3, 2, 2], [2, 3, 2], [2, 2, 3], [3, 2, 2]]
REDUCED = FULL[:2] + [[4, 3], [3, 4]]
ERRORS = ("max_loss_difference", "validation_difference", "max_state_difference",
          "max_optimizer_difference")
TOLERANCE = 2e-5


def require(ok, message):
    if not ok:
        raise ValueError(message)


def exact(value, expected):
    # Python equality alone accepts True for index 1 and 0.0 for a cursor.
    if isinstance(expected, list):
        return (isinstance(value, list) and len(value) == len(expected)
                and all(exact(x, y) for x, y in zip(value, expected)))
    return type(value) is type(expected) and value == expected


def metric(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def digest(x):
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x)


def indices(history, rank, cursor):
    seen = [[] for _ in history]
    for step in range(cursor, len(history)):
        counts = history[step]
        start = sum(counts[:rank])
        seen[step] = list(range(start, start + counts[rank]))
    return seen


def _completed(name, workers, versions, errors):
    size = len(workers)
    history = FULL if size == 3 else REDUCED
    totals = [0, 0, 0]
    for counts in history:
        for rank, count in enumerate(counts):
            totals[rank] += count
    root = workers[0]
    require(digest(root["digest"]) and metric(root["validation"]), "invalid root result")
    check = root["check"]
    require(check["quality_ok"] is True and exact(check["steps"], 4)
            and exact(check["optimizer_steps"], 4) and check["normalization"] == "samples"
            and check["max_scheduler_difference"] is None, "invalid independent comparison")
    for key in ERRORS:
        require(metric(check[key]) and check[key] <= TOLERANCE, f"invalid {key}")
        errors[key] = max(errors[key], check[key])

    for rank, row in enumerate(workers):
        version = (row["python"], row["torch"])
        require(row["device"] == DEVICES[rank] and row["package"] == "0.5.0.dev50"
                and all(isinstance(v, str) and v.strip() for v in version)
                and versions.setdefault(rank, version) == version, "device or version changed")
        require(exact(row["cursor"], CURSORS[name]) and exact(row["updates"], 4), "wrong progress")
        require(exact(row["allocations"], history)
                and exact(row["indices"], indices(history, rank, row["cursor"])), "wrong sample ranges")
        require(exact(row["samples"], totals[:size]) and exact(row["retired"], totals[size:]),
                "wrong cumulative or retired counts")
        require(row["digest"] == root["digest"], "replica weights differ")
        losses = row["losses"]
        require(isinstance(losses, list) and len(losses) == 4 and all(map(metric, losses))
                and all(abs(a-b) <= TOLERANCE for a, b in zip(losses, root["losses"])),
                "invalid loss history")
        if rank:
            require(row["check"] is None and row["validation"] is None, "unexpected worker validation")
    return root


def _run(phases, versions, errors):
    require(isinstance(phases, list) and [p["phase"] for p in phases] == list(PHASES),
            "missing or unordered phases")
    results = {}
    snapshots = {}
    for p in phases:
        name = p["phase"]
        rows = p["workers"]
        size = 3 if name in ("reference", "fault", "same") else 2
        require(isinstance(rows, list) and len(rows) == size, f"{name}: wrong worker count")
        require(metric(p["wall_s"]) and p["wall_s"] > 0, f"{name}: invalid duration")
        files = snapshots[name] = p["snapshots"]
        steps = {"2", "4"} if name in CURSORS else {"2"}
        require(isinstance(files, dict) and files.keys() == steps and all(map(digest, files.values())),
                f"{name}: invalid snapshots")
        if name == "fault":
            require(all(exact(r["failed_node"], 2) for r in rows)
                    and exact(rows[2]["before_step"], 3)
                    and exact(rows[2]["indices"], indices(FULL, 2, 0)[:2] + [[], []]),
                    "wrong failure or fault boundary")
        elif name == "strict":
            require(all(r["rejected"] is True and exact(r["indices"], [[], [], [], []]) for r in rows),
                    "strict resume did not reject before training")
        else:
            results[name] = _completed(name, rows, versions, errors)
    require(len({snapshots[name]["2"] for name in PHASES[1:]}) == 1, "resume snapshot changed")
    require(snapshots["repeat"] == snapshots["shrink"], "repeat changed snapshots")
    for name, row in results.items():
        base = results["shrink" if name == "repeat" else "reference"]
        if name in ("same", "repeat"):
            require(row["digest"] == base["digest"], f"{name}: final weights changed")
        require(abs(row["validation"] - base["validation"]) <= TOLERANCE
                and all(abs(a-b) <= TOLERANCE for a, b in zip(row["losses"], base["losses"])),
                f"{name}: metrics diverged")


def verify(data):
    versions = {}
    errors = dict.fromkeys(ERRORS, 0)
    try:
        require(exact(data["schema"], 1), "wrong schema")
        runs = data["runs"]
        require(isinstance(runs, list) and runs, "empty archive")
        for run in runs:
            _run(run["phases"], versions, errors)
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError(f"invalid receipt: {exc}") from exc
    return dict(runs=len(runs), phases=len(runs) * len(PHASES), max_errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.report.read_bytes())), allow_nan=False))


if __name__ == "__main__":
    main()
