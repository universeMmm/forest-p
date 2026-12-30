"""Crash the test's own CPU subprocess between export and queue commit, then recover.

No existing job or models required. With --check, uses only the standard library.
"""
import argparse
from hashlib import sha256
from importlib import metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "examples/pair_queue.py"
RECIPE = ROOT / "examples/forecast.py"
SEEDS = [66101, 66102, 66103, 66104]
STAGES = dict(start=0, fault=73, inspect=0, refuse=1, retry=0, repeat=0, damaged=1)
FAULT = """
import os
import sys
sys.path.insert(0, sys.argv[1])
del sys.argv[1]
import pair_queue
launch = pair_queue._launch
def stop_after_exports(*args):
    launch(*args)
    os._exit(73)
pair_queue._launch = stop_after_exports
raise SystemExit(pair_queue.main())
"""


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(data):
    def distinct(pairs):
        value = dict(pairs)
        require(len(value) == len(pairs), "Duplicate JSON key")
        return value
    return json.loads(data, object_pairs_hook=distinct)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",",":"), allow_nan=False).encode()).hexdigest()


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    return {path.name:fingerprint(path) for path in (QUEUE,RECIPE,Path(__file__))}


def files(root):
    return digest({p.relative_to(root).as_posix():fingerprint(p) for p in root.rglob("*") if p.is_file()})


def validate(data, wheel=None):
    require(data["passed"] is True and data["protocol"] == "queue-abort-after-export-v1"
            and data["sha256"] == digest({k:v for k,v in data.items() if k != "sha256"})
            and data["sources"] == sources() and data["seeds"] == SEEDS and data["device"] == "cpu"
            and data["trainer_version"] == "0.5.0.dev54", "Different sources or receipt")
    require(re.fullmatch("[a-f0-9]{64}",data["wheel_sha256"]) and
            (wheel is None or fingerprint(wheel) == data["wheel_sha256"]), "Different wheel")
    times = data["commands"]
    require(set(times) == set(STAGES), "Incomplete command list")
    for name,exit_code in STAGES.items():
        wall = times[name]["seconds"]
        require(times[name]["exit"] == exit_code and type(wall) in (int,float) and math.isfinite(wall)
                and 0 < wall < 180, "Exit code or time mismatch")
    expected = {"start":[0,1,1], "inspect":[1,0,1], "retry":[1,1,2], "repeat":[2,0,2]}
    require(data["progress"] == expected and data["actions"] == ["first","confirm","confirm"],
            "Prefix or isolated timing evidence changed")
    for name in ("prior","refusal","abandoned","repeat","damaged"):
        before, after = data["unchanged"][name]
        require(before == after and re.fullmatch("[a-f0-9]{64}",before), "Immutable files changed")
    require(len(set(data["attempts"])) == 3 and all(re.fullmatch("[a-f0-9]{64}",x)
            for x in data["attempts"]), "Overwritten attempt")
    require(data["different_directories"] is True and data["same_retrained_tensors"] is True,
            "Retry exports do not match")
    gaps = []
    for expected_seeds, task in zip((SEEDS[:2],SEEDS[2:],SEEDS[2:]),data["tasks"],strict=True):
        for seed, item in zip(expected_seeds,task,strict=True):
            require(item["quality_ok"] is True and item["export_verified"] is True and item["seed"] == seed
                    and item["updates"] == 4 and re.fullmatch("[a-f0-9]{64}",item["export_sha256"]),
                    "Missing quality or work")
            require(math.isfinite(item["validation"]) and item["validation"] > 0 and
                    math.isfinite(item["reload"]) and item["reload"] > 0, "Invalid loss")
            gaps.append(abs(item["validation"]-item["reload"]))
    require(max(gaps) <= .0002 and [t["reload"] for t in data["tasks"][1]] ==
            [t["reload"] for t in data["tasks"][2]], "Different reload quality")
    return dict(pairs=2, attempts=3, submitted_on_repeat=0, reloaded=6,
                max_reload_gap=max(gaps), retry_seconds=times["retry"]["seconds"])


def examine(folder):
    import torch
    from examples import forecast
    from forest_p._cli_experiments import summarize

    receipt = load((folder/"receipt.json").read_bytes())
    summary = summarize(receipt, verify_export=folder/"models")
    tasks, states = [], []
    for item in summary["tasks"]:
        require(item["devices"] == ["cpu"], "Unexpected training device")
        path = folder / "models" / f"seed-{item['seed']}.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = forecast.make_job().model_factory()
        model.load_state_dict(state, strict=True)
        with torch.no_grad():
            value = forecast.validate(model.eval())
        tasks.append(dict(quality_ok=summary["quality_ok"], export_verified=item["export_verified"],
                          export_sha256=item["export"]["sha256"], seed=item["seed"],
                          updates=item["optimizer_steps"], validation=item["validation"], reload=value))
        states.append(state)
    return tasks, states, receipt["advice"]["action"], receipt["sha256"]


def measure(root, wheel):
    import torch
    import forest_p

    origin = Path(forest_p.__file__).resolve().parent
    require(metadata.version("forest-p") == "0.5.0.dev54" and origin.is_relative_to(Path(sys.prefix).resolve()),
            "Use a fresh dev54 wheel installation")
    with ZipFile(wheel) as package:
        files_in_wheel = [p for p in package.namelist() if re.fullmatch(r"forest_p/[^/]+\.py|forest_p_prepare\.py",p)]
        require(len(files_in_wheel)==118 and all((origin.parent/p).read_bytes()==package.read(p) for p in files_in_wheel),
                "Wrong installation")
    torch.set_num_threads(2)
    folder = root / "queue"
    times, progress, unchanged = {}, {}, {}

    def call(name, *options, where=folder, expected_error=None):
        binary = ["-c", FAULT, str(QUEUE.parent)] if name=="fault" else [QUEUE]
        args = [sys.executable,"-IB",*binary,RECIPE,"--workload","forecast-recovery-v1","--queue",where,
                "--interchangeable","--seeds",*map(str,SEEDS),*options]
        start = perf_counter()
        p = subprocess.run(args,cwd=root,env=dict(os.environ,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2"),
                           stdin=subprocess.DEVNULL,capture_output=True,timeout=180)
        times[name] = dict(seconds=perf_counter()-start,exit=p.returncode)
        require(p.returncode == STAGES[name], name+" "+p.stderr.decode(errors="replace")[-700:])
        if expected_error:
            require(expected_error in p.stderr and not p.stdout, "Unexpected rejection")
        if not p.returncode:
            receipt = load(p.stdout)
            progress[name] = [receipt[k] for k in ("verified_existing","submitted","completed")]
            return receipt

    started = call("start","--run","--max-pairs","1")
    prior = folder / started["pairs"][0]["folder"]
    original = files(prior)
    resume = ("--run","--resume")
    call("fault",*resume)
    prefix = call("inspect")
    require(started["pairs"] == prefix["pairs"] and prefix["pending"], "Missing the crashed pair")
    orphan = folder / prefix["pending"]
    failed = files(orphan)
    before = files(folder)
    call("refuse",*resume,expected_error=b"Uncommitted pair")
    unchanged["refusal"] = [before,files(folder)]
    result = call("retry",*resume,"--retry-uncommitted")
    retry = folder / result["pairs"][1]["folder"]
    require(result["pairs"][0] == started["pairs"][0] and not result["pending"] and result["finished"],
            "Wrong retry boundary")
    before = files(folder)
    repeat = call("repeat",*resume)
    require(repeat["queue_sha256"] == result["queue_sha256"], "Changed after completion")
    unchanged["repeat"] = [before,files(folder)]
    unchanged["prior"] = [original,files(prior)]
    unchanged["abandoned"] = [failed,files(orphan)]

    # Only truncate a copy of our own synthetic example export.
    damaged = root / "damaged"
    shutil.copytree(folder,damaged)
    (damaged / prior.name / "models" / f"seed-{SEEDS[0]}.pt").write_bytes(b"")
    before = files(damaged)
    call("damaged",*resume,where=damaged,expected_error=b"Exported bytes")
    unchanged["damaged"] = [before,files(damaged)]

    rows, tensors, actions, attempts = zip(*(examine(d) for d in (prior,orphan,retry)))
    equal = all(a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
                for a,b in zip(tensors[1],tensors[2],strict=True))
    data = dict(protocol="queue-abort-after-export-v1", passed=True, seeds=SEEDS, device="cpu",
                trainer_version=metadata.version("forest-p"), wheel_sha256=fingerprint(wheel),
                sources=sources(), commands=times, progress=progress, unchanged=unchanged,
                tasks=list(rows), actions=list(actions), attempts=list(attempts),
                different_directories=orphan!=retry, same_retrained_tensors=equal)
    data["sha256"] = digest(data)
    validate(data,wheel)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--check", type=Path)
    parser.add_argument("--wheel", type=Path)
    args = parser.parse_args()
    if args.check:
        data = load(args.check.read_bytes())
    else:
        if not args.wheel or args.output.exists():
            parser.error("Supply --wheel and a new output")
        sys.path.insert(0,str(ROOT))
        with TemporaryDirectory() as tmp:
            data = measure(Path(tmp),args.wheel)
        with args.output.open("x",encoding="utf-8") as f:
            json.dump(data,f,allow_nan=False,indent=2)
    print(json.dumps(validate(data,args.wheel),indent=2))


if __name__ == "__main__":
    main()
