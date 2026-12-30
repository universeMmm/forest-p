"""Compare seven cold-process paths, counting independent checks and timing collection."""
import argparse
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.compare_qwen_cluster import _number, _require
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load
from examples import finite_decoder as recipe

ARMS = ("torch-cpu", "cpu", "zero", "interval", "probe", "mps", "torch-mps")
DIFFS = ("max_loss_difference", "max_state_difference", "max_optimizer_difference", "validation_difference")
TOLERANCE = 2.e-4


def _blocks():
    for index, seed in enumerate(range(54101, 54107)):
        offset = index // 2 * 2
        order = ARMS[offset:] + ARMS[:offset]
        yield seed, list(order[::-1] if index % 2 else order)


def _sources():
    return {p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(Path, (__file__, recipe.__file__, recipe.variable_decoder.__file__))}


def _raw(job, device):
    """Full-batch PyTorch baseline. The same reference check runs for all arms."""
    import torch
    from forest_p.training import TrainingResult

    torch.default_generator.manual_seed(job.seed)
    net = job.model_factory().to(device).train()
    optimizer = job.optimizer_factory(net)
    history = []
    for index in range(job.steps):
        batch = job.batch(index, 0, job.batch_size, device)
        optimizer.zero_grad(set_to_none=True)
        total, count = job.loss(net, batch)
        mean = total / count
        mean.backward()
        optimizer.step()
        history.append(dict(step=index+1, loss=mean.item(), valid_tokens=count))
    with torch.no_grad():
        score = job.validate(net.eval())
    report = dict(history=history, steps=job.steps, optimizer_steps=job.steps, devices=[device],
                  normalization="tokens", valid_tokens=sum(row["valid_tokens"] for row in history))
    return TrainingResult(net, optimizer, report, score)


def _worker(arm, seed, history):
    import forest_p
    import torch

    _require(Path(forest_p.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),
             "Install the wheel in this environment")
    _require(torch.backends.mps.is_available(), "This comparison requires a Mac with MPS")
    torch.set_num_threads(4)
    job = replace(recipe.make_job(), seed=seed)
    if arm.startswith("torch-"):
        result = _raw(job, arm.split("-")[1])
        check = recipe.compare(result, job)
        decision = dict(source="torch", selection_seconds=0., candidates=0)
    else:
        options = dict(probe_budget_seconds=0.)
        if arm in ("cpu", "mps"):
            options["device"] = arm
        if arm == "probe":
            options = dict(max_probe_fraction=None)
        if history is not None:
            options["history_dir"] = history
        if arm == "interval":
            options["local_fallback"] = "interval"
        plan = job.local("finite-padded-v1-checked", **options)
        result = plan.run(check=lambda current, row: recipe.compare(row, current))
        check = result.report["check"]
        info = result.selection
        _require([d["device"] for d in info["roster"]] == ["mps", "cpu"], "Unexpected device roster")
        plan = info["plan"]
        decision = dict(source=info["source"], selection_seconds=info["calibration_seconds"],
                        candidates=plan["completed_candidates"], schedule=plan["step_cycle"],
                        fallback=plan.get("local_fallback"), history=info.get("history_write"))
    return dict(seed=seed, arm=arm, device=result.report["devices"][0], check=check, decision=decision,
                validation=result.validation, losses=[r["loss"] for r in result.report["history"]],
                counts=[r["valid_tokens"] for r in result.report["history"]],
                versions=dict(engine=version("forest-p"), torch=str(torch.__version__)))


def _run(arm, seed, history=None):
    cmd = [sys.executable, "-IB", str(Path(__file__).resolve()), "--worker", arm, "--seed", str(seed)]
    if history:
        cmd.extend(["--history", str(history)])
    start = perf_counter()
    run = subprocess.run(cmd, capture_output=True, timeout=180,
                         env=dict(os.environ, OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1"))
    seconds = perf_counter() - start
    if run.returncode:
        raise RuntimeError(f"{seed}/{arm}: {run.stderr.decode(errors='replace')[-1400:]}")
    return dict(json.loads(run.stdout), seconds=seconds)


def _check(row, seed, arm, versions, *, recorded=False):
    _require((row["seed"], row["arm"], row["versions"]) == (seed, arm, versions), "Different worker or job")
    _number(row["seconds"], "elapsed", positive=True)
    check = row["check"]
    counts = recipe.variable_decoder.token_counts(steps=12, lengths=recipe.LENGTHS, batch_size=5)
    _require(check["quality_ok"] is True and check["steps"] == check["optimizer_steps"] == 12
             and check["normalization"] == "tokens" and row["counts"] == counts and len(row["losses"]) == 12,
             "Wrong result or token counts")
    for k in DIFFS:
        _number(check[k], k)
        _require(check[k] <= TOLERANCE, "Exceeded quality tolerance")
    for loss in [row["validation"], *row["losses"]]:
        _number(loss, "loss", positive=True)
    decision = row["decision"]
    _number(decision["selection_seconds"], "selection time")
    _require(decision["selection_seconds"] <= row["seconds"] and decision["candidates"] == (2 if arm == "probe" else 0),
             "Wrong selection cost or trial count")
    expected = dict(zero="budget", interval="budget", probe="measured")
    source = "torch" if arm.startswith("torch-") else expected.get(arm, "manual")
    device = row["device"]
    _require(decision["source"] == source and device in ("cpu", "mps"), "Incorrect training route")
    if source in ("manual", "torch"):
        _require(device == arm.split("-")[-1], "Fixed route changed")
    if arm == "zero":
        _require(device == "mps", "Unexpected zero-budget fallback")
    if source != "torch":
        _require(decision["schedule"] == dict(indices=[0, 1, 5, 6], classes=[0, 0, 1, 2],
                                               counts=[6, 3, 3], covered=True, distinct=3), "Wrong finite schedule")
        receipt = decision["history"]
        _require((receipt and receipt["status"] == "recorded") if recorded else receipt is None,
                 "Unexpected history admission")
    if arm == "interval":
        detail = decision["fallback"]
        _require(detail["requested"] == "interval" and detail["selected_ranks"] == [["mps", "cpu"].index(device)]
                 and [c["runs"] for c in detail["controls"]] == [2, 2], "Wrong control window")


def verify(data):
    _require(data["protocol"] == "finite-v1" and data["sources"] == _sources(), "Wrong inputs")
    controls = data["controls"]
    versions = controls[0]["versions"]
    _require(len(controls) == 4 and len(data["blocks"]) == 6 and all(versions.values()), "Incomplete comparison")
    for row, seed, device in zip(controls, (54001, 54001, 54002, 54002), ("cpu", "mps", "mps", "cpu"), strict=True):
        _check(row, seed, device, versions, recorded=True)
    acquisition = sum(row["seconds"] for row in controls)
    gaps = {arm: [] for arm in ("zero", "interval", "probe")}
    best_total = observed = 0.
    for block, (seed, order) in zip(data["blocks"], _blocks(), strict=True):
        _require(block["seed"] == seed and block["order"] == order
                 and set(block["runs"]) == set(order), "Wrong trial set or order")
        rows = block["runs"]
        for arm in order:
            row = rows[arm]
            _check(row, seed, arm, versions, recorded=arm == "interval")
            _require(abs(row["validation"] - rows["torch-cpu"]["validation"]) <= TOLERANCE
                     and all(abs(a-b) <= TOLERANCE for a, b in zip(row["losses"], rows["torch-cpu"]["losses"], strict=True)),
                     "Mismatch against full CPU control")
        best = min(rows[k]["seconds"] for k in ("cpu", "mps", "torch-cpu", "torch-mps"))
        best_total += best
        observed += rows["interval"]["seconds"]
        for arm in gaps:
            gaps[arm].append(100 * (rows[arm]["seconds"] / best - 1))
    return dict(versions=versions, runs=46, acquisition_seconds=acquisition, best_fixed_total=best_total,
                interval_total=observed, interval_with_acquisition=observed + acquisition,
                overhead_percent={k: dict(median=median(v), worst=max(v)) for k, v in gaps.items()},
                max_validation_gap=max(row["check"]["validation_difference"]
                                       for b in data["blocks"] for row in b["runs"].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", type=Path)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--worker", choices=ARMS, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--history", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(_worker(args.worker, args.seed, args.history), allow_nan=False))
        return
    if args.check:
        data = _load(args.check)
        _require(verify(data) == data["summary"], "Incorrect summary")
    else:
        if args.output.exists():
            raise FileExistsError(args.output)
        data = dict(protocol="finite-v1", sources=_sources(), controls=[], blocks=[])
        try:
            with TemporaryDirectory() as tmp:
                history = Path(tmp)
                for seed, devices in ((54001, ("cpu", "mps")), (54002, ("mps", "cpu"))):
                    for device in devices:
                        data["controls"].append(_run(device, seed, history))
                for seed, order in _blocks():
                    runs = {}
                    data["blocks"].append(dict(seed=seed, order=order, runs=runs))
                    for arm in order:
                        runs[arm] = _run(arm, seed, history if arm == "interval" else None)
                    print(seed, {k: round(r["seconds"], 3) for k, r in runs.items()}, file=sys.stderr, flush=True)
            data["summary"] = verify(data)
        except Exception as exc:
            data["failed"] = type(exc).__name__
            write_json_atomic(args.output, data, indent=2, overwrite=False)
            raise
        write_json_atomic(args.output, data, indent=2, overwrite=False)
    print(json.dumps(data["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
