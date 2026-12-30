"""Compare two ways to start a real Qwen pair queue and four fixed assignments.

Only --output needs the installed lora wheel, a local base and MPS. Use --check
with the source and receipt for a standard-library-only replay. One launch
per pair also measures the cost of rechecking the previous committed prefix.
"""
import argparse
from hashlib import sha256
from importlib import metadata
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "examples/pair_queue.py"
RECIPE = ROOT / "examples/qwen_job.py"
RELOAD = ROOT / "examples/verify_qwen_experiments.py"
BASE = "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342"
VERSION = "0.5.0.dev54"
GATE = .0002
SEEDS = list(range(55601, 55617))
COUNT = len(SEEDS) // 2
FIXED = ("cpu", "accelerator", "parallel", "joint")
ARMS = (*FIXED, "learn", "prefix")
PREFIX = ("cpu", "parallel", "parallel", "cpu")
ROUTES = dict(cpu=[["cpu"], ["cpu"]], accelerator=[["mps"], ["mps"]],
              parallel=[["mps"], ["cpu"]], joint=[["mps","cpu"], ["mps","cpu"]])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_hash(path):
    h = sha256()
    with path.open("rb") as stream:
        while part := stream.read(4*1024**2):
            h.update(part)
    return h.hexdigest()


def checksum(obj):
    fields = {k: v for k, v in obj.items() if k != "sha256"}
    return sha256(json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def loads(raw):
    def object_pairs(pairs):
        data = dict(pairs)
        require(len(pairs) == len(data), "Duplicate JSON key")
        return data
    return json.loads(raw, object_pairs_hook=object_pairs)


def inputs():
    return dict(protocol="qwen-pair-queue-v1", version=VERSION, base_sha256=BASE, threads=4, seeds=SEEDS,
                sources={p.name: file_hash(p) for p in (QUEUE, RECIPE, RELOAD, Path(__file__))})


def first(arm):
    if arm == "prefix":
        return list(PREFIX)
    return [] if arm == "learn" else [arm] * COUNT


def order(index):
    # In the first six blocks each arm occupies each ordinal once.
    rotation = (0, 1, 5, 2, 4, 3)
    row = [ARMS[(n+index) % len(ARMS)] for n in rotation]
    return row if index < len(ARMS) else row[::-1]


def preflight(wheel):
    import forest_p
    import torch

    for key, val in dict(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4").items():
        require(os.environ[key] == val, "Unexpected thread configuration")
    require(torch.backends.mps.is_available() and torch.get_num_threads() == 4, "MPS and four CPU threads required")
    folder = Path(os.environ["FOREST_P_QWEN_DIR"]).resolve(strict=True)
    require(file_hash(folder / "model.safetensors") == BASE, "Unexpected pretrained model")
    os.environ["FOREST_P_QWEN_DIR"] = str(folder)
    origin = Path(forest_p.__file__).resolve().parent
    require(metadata.version("forest-p") == VERSION and origin.is_relative_to(Path(sys.prefix).resolve()),
            "Install the matching wheel in this environment")
    with ZipFile(wheel) as package:
        names = [p for p in package.namelist()
                 if p == "forest_p_prepare.py" or (p.startswith("forest_p/") and p.endswith(".py"))]
        require(len(names) == 118 and all(len(Path(p).parts) <= 2 and ".." not in Path(p).parts
                                          and package.read(p) == (origin.parent / p).read_bytes() for p in names),
                "Unexpected installed package")
    return {name: metadata.version(name) for name in ("torch","peft","transformers","safetensors")}


def call(root, *args):
    result = subprocess.run([sys.executable, "-IB", *args], cwd=root, stdin=subprocess.DEVNULL,
                            capture_output=True, timeout=600)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-1000:])
    return loads(result.stdout)


def command(root, arm, index):
    args = [QUEUE, RECIPE, "--steps", "4", "--queue", root / arm, "--seeds", *map(str, SEEDS),
            "--workload", "qwen-8-texts-v1", "--accelerator", "mps", "--interchangeable", "--export", "adapter",
            "--run", "--max-pairs", "1"]
    if initial := first(arm):
        args.extend(["--first", *initial])
    if index:
        args.append("--resume")
    return args


def trial(root, arm, index, previous):
    args = command(root, arm, index)
    begin = perf_counter()
    done = call(root, *args)
    mid = perf_counter()
    result = done["pairs"][-1]
    name = result["folder"]
    require(re.fullmatch(f"pair-{index+1:04d}-[a-f0-9]{{32}}", name), "Unexpected output name")
    folder = root / arm / name
    target = folder / "receipt.json"
    reload = call(root, RELOAD, target, folder / "models", "--device", "cpu")
    end = perf_counter()

    require(done["total"] == COUNT and done["submitted"] == 1 and done["verified_existing"] == index
            and done["completed"] == index+1 and done["pending"] is None and done["finished"] == (index+1 == COUNT)
            and done["trainer_version"] == VERSION and done["recipe_sha256"] == file_hash(RECIPE)
            and done["pairs"][:-1] == previous and not done["preview"], "Resubmitted or changed prefix")
    source = loads(target.read_bytes())
    require(reload["passed"] is True and reload["device"] == "cpu" and source["steps"] == 4
            and checksum(source) == reload["receipt_sha256"] == source["sha256"] == result["receipt_sha256"]
            and source["recipe_sha256"] == done["recipe_sha256"] and source["workload"] == result["workload"]
            and source["report"]["quality_ok"] is True and source["interchangeable"] is True
            and source["report"]["history"]["status"] == "recorded", "Incomplete run or reload")
    by_task = {t["task"]: t["attempts"][0]["result"] for t in source["report"]["tasks"]}
    tasks = []
    for label, item, devices in zip(("a","b"), reload["tasks"], result["devices"], strict=True):
        r = by_task[label]
        metrics = r["metrics"]
        check = metrics["check"]
        require(r["seed"] == item["seed"] and r["devices"] == devices and check["quality_ok"] is True
                and metrics["export"]["tensor_count"] == 96 and check["rank"] == 8 and check["alpha"] == 16
                and all(check[k] == item[k] for k in ("adapter_sha256", "adapter_parameters", "frozen_sha256",
                                                     "validation_tokens")), "Model or seed mismatch")
        tasks.append(dict(item, devices=devices, updates=r["optimizer_steps"], valid_tokens=r["valid_tokens"],
                          training_validation=metrics["validation"], revision=check["workload_revision"]))
    plan = source["plan"]
    evidence = None
    if plan is not None:
        evidence = dict(remaining=source["advice"]["remaining"], selected=plan["selected"],
                        prices={k: v["makespan_seconds"] for k,v in plan["plans"].items() if v},
                        status=plan["history"]["status"])
    previous.append(result)
    return dict(seconds=end-begin, train_seconds=mid-begin, queue_seconds=done["elapsed_seconds"],
                queue_sha256=done["queue_sha256"], verified=index, receipt_sha256=result["receipt_sha256"],
                workload=result["workload"], history_sha256=result["history_sha256"],
                mode=result["mode"], action=result["action"], selected=result["selected"], tasks=tasks, evidence=evidence)


def evaluate(data, wheel=None):
    require(all(data.get(k) == v for k,v in inputs().items()), "Unexpected source, model or seeds")
    if wheel is not None:
        require(file_hash(wheel) == data["wheel_sha256"], "Different wheel")
    require(re.fullmatch("[a-f0-9]{64}", data["wheel_sha256"]) and set(data["dependencies"]) ==
            {"torch","transformers","peft","safetensors"} and all(data["dependencies"].values()), "Missing versions")
    require(len(data["blocks"]) == COUNT and set(data["rechecks"]) == set(ARMS), "Missing blocks or final recheck")
    totals = dict.fromkeys(ARMS, 0.)
    workloads, bases, receipts = set(), set(), set()
    reload_gaps, spreads, train_spreads, fastest = [], [], [], []
    by_policy = {k: [] for k in ("learn","prefix")}
    for index, block in enumerate(data["blocks"]):
        runs = block["runs"]
        require(block["order"] == list(runs) == order(index), "Missing or reordered arms")
        for arm, row in runs.items():
            seed_pair = SEEDS[2*index:2*index+2]
            require(row["verified"] == index and 0 < row["queue_seconds"] <= row["train_seconds"] < row["seconds"] < 1200,
                    "Incorrect restart or timing")
            for key in ("queue_sha256","receipt_sha256","history_sha256","workload"):
                require(re.fullmatch("[a-f0-9]{64}", row[key]), "Missing receipt hash")
            receipts.add(row["receipt_sha256"])
            workloads.add(row["workload"])
            totals[arm] += row["seconds"]
            mode = first(arm)[index] if index < len(first(arm)) else "learn"
            devices = [t["devices"] for t in row["tasks"]]
            require(row["mode"] == mode, "Wrong requested mode")
            if mode in FIXED:
                require(devices == ROUTES[mode] and row["action"] == "fixed" and row["evidence"] is None
                        and row["selected"] == ("series" if mode in ("cpu","accelerator") else "assigned"),
                        "Fixed assignment changed")
            else:
                ev = row["evidence"]
                require(ev["remaining"] == COUNT-index and ev["status"] in ("miss","hit","expired")
                        and row["action"] in ("first","compare","confirm","execute")
                        and all(math.isfinite(n) and n>0 for n in ev["prices"].values()), "Missing learning evidence")
                if row["action"] == "execute":
                    require(row["selected"] == ev["selected"] and ev["selected"] in ev["prices"], "Wrong decision")
                else:
                    require(row["selected"] == "series", "Not a learning action")
                if row["selected"] == "series":
                    require(devices in (ROUTES["cpu"],ROUTES["accelerator"]), "Not a single device")
                else:
                    require(arm == "prefix" and row["selected"] in ("independent","mixed")
                            and devices == ROUTES["parallel"], "Unmeasured placement")
            require(len({t["adapter_sha256"] for t in row["tasks"]}) == 2, "Identical adapters")
            for seed,t in zip(seed_pair,row["tasks"],strict=True):
                require(t["seed"] == seed and t["valid_tokens"] == 63 and t["validation_tokens"] == 14
                        and t["updates"] == 4 and t["adapter_parameters"] == 540672, "Not the same work")
                for key in ("revision","frozen_sha256","adapter_sha256"):
                    require(re.fullmatch("[a-f0-9]{64}", t[key]), "Missing model hash")
                bases.add(t["frozen_sha256"])
                gap = abs(t["training_validation"] - t["validation"])
                require(gap == t["validation_difference"] <= GATE and t["validation"] > 0
                        and t["training_validation"] > 0, "Invalid reloaded loss")
                reload_gaps.append(gap)
        for pos in (0,1):
            items = [r["tasks"][pos] for r in runs.values()]
            require(len({t["revision"] for t in items}) == 1, "Different recipe revision")
            for key, target in (("validation",spreads), ("training_validation",train_spreads)):
                vals = [t[key] for t in items]
                target.append(max(vals)-min(vals))
        best = min(FIXED, key=lambda name: runs[name]["seconds"])
        fastest.append(best)
        for arm in by_policy:
            r = runs[arm]
            penalty = 100*(r["seconds"]/runs[best]["seconds"]-1)
            by_policy[arm].append(dict(action=r["action"], selected=r["selected"],
                                       devices=[t["devices"] for t in r["tasks"]], penalty_pct=penalty))
    require(len(workloads) == len(bases) == 1 and len(receipts) == len(ARMS)*COUNT, "Repeated or mismatched work")
    for arm, row in data["rechecks"].items():
        require(row["submitted"] == 0 and row["verified"] == COUNT and row["completed"] == COUNT
                and row["queue_sha256"] == data["blocks"][-1]["runs"][arm]["queue_sha256"]
                and row["finished"] is True, "Completed queue was not idempotent")
    summary = {}
    for arm, records in by_policy.items():
        gaps = [r["penalty_pct"] for r in records]
        reuse = gaps[len(PREFIX):]
        summary[arm] = dict(median_pct=median(gaps), worst_pct=max(gaps), later_median_pct=median(reuse),
                            later_worst_pct=max(reuse), decisions=records)
    return dict(submissions=COUNT*len(ARMS), trainings=2*COUNT*len(ARMS), gate=GATE,
                quality_ok=max(spreads+train_spreads+reload_gaps) <= GATE,
                max_spread=max(spreads), max_train_spread=max(train_spreads), max_reload_gap=max(reload_gaps),
                fastest=fastest, totals=totals, policies=summary,
                prefix_vs_learn_pct=100*(totals["prefix"]/totals["learn"]-1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path)
    group.add_argument("--check", type=Path)
    p.add_argument("--wheel", type=Path)
    p.add_argument("--work-dir", type=Path, help="new local directory for all training artifacts")
    args = p.parse_args()
    if args.check:
        data = loads(args.check.read_bytes())
        require(checksum(data) == data["sha256"] and evaluate(data,args.wheel) == data["summary"],
                "Changed queue study")
    else:
        if not args.wheel or not args.work_dir or args.output.exists() or args.work_dir.exists():
            p.error("Supply --wheel plus new --work-dir and --output paths")
        os.environ.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", HF_HUB_OFFLINE="1",
                          HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
        data = dict(inputs(), dependencies=preflight(args.wheel), wheel_sha256=file_hash(args.wheel),
                    blocks=[], rechecks={})
        root = args.work_dir.absolute()
        root.mkdir(mode=0o700)
        prefix = {key: [] for key in ARMS}
        try:
            for i in range(COUNT):
                runs = {}
                data["blocks"].append(dict(order=order(i), runs=runs))
                for arm in order(i):
                    item = trial(root, arm, i, prefix[arm])
                    runs[arm] = item
                    print(i, arm, round(item["seconds"],3), item["action"],item["selected"],
                          file=sys.stderr,flush=True)
            for arm in ARMS:
                done = call(root, *command(root,arm,COUNT))
                require(prefix[arm] == done["pairs"], "Prefix changed in recheck")
                data["rechecks"][arm] = dict(submitted=done["submitted"], verified=done["verified_existing"],
                                             completed=done["completed"], queue_sha256=done["queue_sha256"],
                                             finished=done["finished"])
            data["summary"] = evaluate(data,args.wheel)
            data["sha256"] = checksum(data)
        finally:
            with args.output.open("x",encoding="utf-8") as stream:
                json.dump(data,stream,indent=2,allow_nan=False)
    print(json.dumps(data["summary"],indent=2,allow_nan=False))
    return 0 if data["summary"]["quality_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
