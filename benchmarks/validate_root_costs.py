"""Check root pricing with two logical CPU hosts and real SGD updates.

Only device discovery, past durations and transfer prices are controlled. No
physical transfer occurs and this is not a performance benchmark.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import json
from math import isclose
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.report import write_json_atomic


STEPS = 4
CASES = (
    ((0., 8.), (14., 10.), 0),
    ((0., 1.), (14., 10.), 1),
    ((7., 0.), (10., 14.), 1),
)


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _no_probe(*args):
    raise AssertionError("A zero budget cannot start a probe")


def _worker(ctx, dest):
    import torch
    _require(ctx.device.type == "cpu" and ctx.world_size == 1 and ctx.rank == 0, "Expected a single CPU")
    torch.set_num_threads(1)
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.)
    trainer = ctx.trainer(model, torch.optim.SGD(model.parameters(), lr=.25))
    try:
        start = perf_counter()
        for _ in range(STEPS):
            row = trainer.step(4, lambda first, last: model.weight.square().mean())
            _require(row["allocations"] == [4], "Unexpected sample allocation")
        ctx.report_training_time(perf_counter() - start, steps=STEPS)
    finally:
        trainer.close()
    write_json_atomic(dest, dict(node=ctx.node_rank, weight=model.weight.item(), steps=STEPS), overwrite=False)


def _launch(work, prefix, fees, directory):
    import torch
    from forest_p.cluster import AutoDevices, launch

    store = torch.distributed.FileStore(str(work / (prefix + ".store")), -1)
    dest = work / (prefix + ".json")

    def host(index):
        policy = AutoDevices(_no_probe, STEPS, "root-price-sgd-v1", root_costs_seconds=fees,
                             probe_budget_seconds=0., history_dir=directory if index == 0 else None,
                             explain_selection=True)
        return launch(_worker, args=(dest,), node_rank=index, num_nodes=2, host=f"cpu-{index}",
                      store=store, prefix=prefix, device_selection=policy, timeout_seconds=60).selection

    with ThreadPoolExecutor(2) as pool:
        owner, peer = pool.map(host, (0, 1))
    worker = json.loads(dest.read_bytes())
    _require(owner["selected_ranks"] == peer["selected_ranks"] == [worker["node"]]
             and owner["source"] == peer["source"], "Worker and coordinator disagree")
    _require(owner["history_write"]["status"] == "recorded" and owner["plan"]["completed_candidates"] == 0,
             "Missing feedback or unexpected probe")
    _require(worker["weight"] == .5**STEPS and owner["explanation"]["actual"]["steps"] == STEPS,
             "Wrong optimizer result or step count")
    return owner, worker


def run():
    import torch
    from forest_p import _selection_history as history

    _require(torch.distributed.is_available(), "Requires torch.distributed FileStore")
    results = []
    with TemporaryDirectory() as tmp, patch("forest_p._cluster_membership.discover_local_devices",
                                            return_value=("cpu",)):
        root = Path(tmp)
        for index, (fees, seconds, winner) in enumerate(CASES):
            # Obtain the exact host, software and workload key from an empty-history launch.
            cold, first = _launch(root, f"cold-{index}", fees, root / f"empty-{index}")
            _require(cold["source"] == "budget" and first["node"] == fees.index(min(fees)),
                     "Wrong no-history device")
            directory = root / f"history-{index}"
            for node, duration in enumerate(seconds):
                for _ in range(3):
                    _require(history.record(directory, cold["history_key"], STEPS, (node,),
                                            source="manual", elapsed_seconds=duration),
                             "Could not prepare isolated history")
            priced, worker = _launch(root, f"priced-{index}", fees, directory)
            _require(cold["history_key"] == priced["history_key"] and priced["source"] == "history"
                     and worker["node"] == winner, "History selected the wrong root after transfer costs")
            detail = priced["explanation"]
            totals = [cost + elapsed for cost, elapsed in zip(fees, seconds, strict=True)]
            _require([row["projected_seconds"] for row in detail["candidates"]] == totals
                     and [row["median_seconds"] for row in priced["history"]["observations"]] == list(seconds),
                     "Incorrect charge or altered worker median")
            _require(detail["comparison_status"] == "total_only" and isclose(
                detail["error"]["elapsed_seconds"], detail["actual"]["elapsed_seconds"] - seconds[winner],
                abs_tol=1e-9), "External cost affected worker prediction error")
            results.append(dict(root_costs_seconds=list(fees), worker_medians_seconds=list(seconds),
                                projected_seconds=totals, cold=first, selected=worker, explanation=detail))
    return dict(passed=True, protocol="root-costs-v1", trainer_version=version("forest-p"), logical_hosts=2,
                physical_hosts=1, jobs=2 * len(results), steps_per_job=STEPS, cases=results,
                synthetic_history=True, synthetic_transfers=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    opt = parser.parse_args()
    if opt.output.exists():
        parser.error("Use a new output file")
    result = run()
    write_json_atomic(opt.output, result, trailing_newline=True, overwrite=False)
    print("Verified", result["jobs"], "CPU launches, selected roots",
          [r["selected"]["node"] for r in result["cases"]])
