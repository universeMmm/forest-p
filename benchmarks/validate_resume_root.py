"""Test the installed resume-root command, including a stopped helper and repeated recovery.

Use a trusted local wheel, input directory and checkpoint copies. --check replays
only public receipts and needs no PyTorch, remote machine or training data.
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

from benchmarks.report import write_json_atomic
from benchmarks.check_wheel import _release
from benchmarks.validate_cli import _digest, _loads, _require


VERSION = _release()
SCRIPTS = ("benchmarks/validate_resume_root.py", "examples/resume_root.py")
QWEN = ("benchmarks/resume_root_qwen.py", "examples/qwen_resume_root.py",
        "benchmarks/qwen-isolated-dev52.json", "benchmarks/qwen_cluster.py",
        "examples/finetune_qwen.py", "benchmarks/qwen_queue_quality.py")


def _sources(qwen):
    return {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in SCRIPTS + (QWEN if qwen else ())}


def _installed(wheel):
    import forest_p

    folder = Path(forest_p.__file__).resolve().parent
    _require(folder.is_relative_to(Path(sys.prefix).resolve()) and version("forest-p") == VERSION,
             "Install the matching forest-p wheel first")
    with ZipFile(wheel) as z:
        _require(wheel.name == f"forest_p-{VERSION}-py3-none-any.whl", "Expected the matching universal wheel")
        names = {n[9:] for n in z.namelist() if n.startswith("forest_p/") and n.endswith(".py")}
        _require(names == {p.name for p in folder.glob("*.py")} and names
                 and all(z.read("forest_p/" + n) == (folder / n).read_bytes() for n in names),
                 "Different installed Python modules")
    return sha256(wheel.read_bytes()).hexdigest()


def _duration(value):
    _require(type(value) in (int, float) and math.isfinite(value) and value > 0, "Invalid command timing")


def _trial(row):
    _require(set(row) == {"device", "fault", "exit_codes", "resume", "repeat", "export_verified",
                          "reference", "unchanged", "seconds", "weights_sha256"}, "Unexpected trial fields")
    device = row["device"]
    _require(device in ("cpu", "mps") and row["unchanged"] is row["export_verified"] is True
             and _digest(row["fault"]) == _digest(dict(initial_ranks=2, committed_step=2,
                                                        helper_interrupted=True, device=device))
             and _digest(row["exit_codes"]) == _digest(dict(wrong_host=1, supervised=1))
             and re.fullmatch("[a-f0-9]{64}", row["weights_sha256"]), "Invalid helper or export evidence")
    costs = row["seconds"]
    _require(set(costs) == {"fault", "wrong_host", "supervised", "resume", "repeat", "report"}, "Missing commands")
    for value in costs.values():
        _duration(value)
    compare = row["reference"]
    gaps = ("step_loss_gap", "validation_gap", "parameter_gap", "momentum_gap")
    _require(set(compare) == {"quality_ok", "scheduler_epoch", *gaps} and compare["quality_ok"] is True
             and type(compare["scheduler_epoch"]) is int and compare["scheduler_epoch"] == 4
             and all(type(compare[k]) in (int, float) and 0 <= compare[k] <= 2e-5 for k in gaps),
             "Reference comparison failed")
    for phase, cursor in (("resume", 2), ("repeat", 5)):
        result = row[phase]
        expected = dict(source="manual", quality_ok=True, resumed_from_step=cursor, steps=5,
                        optimizer_steps=4, valid_tokens=26, validation=result["validation"],
                        recovery=dict(initial_ranks=2, executed_steps=5-cursor, batch_size=8, checkpoint_interval=2,
                                      samples_by_rank=[32], retired_samples_by_rank=[8]))
        _require(_digest(result) == _digest(expected) and type(result["validation"]) in (int, float)
                 and 0 < result["validation"] < 1.1 and result["validation"] == row["resume"]["validation"],
                 "Invalid cursor, sample count, validation or device selection")
    return dict(device=device, resume_seconds=costs["resume"], repeat_seconds=costs["repeat"],
                max_reference_gap=max(compare[k] for k in gaps))


def verify(data):
    _require(data["sha256"] == _digest({k: v for k, v in data.items() if k != "sha256"}),
             "Receipt checksum mismatch")
    _require(set(data) == {"kind", "package", "wheel_sha256", "scripts", "trials", "qwen", "passed", "sha256"}
             and data["kind"] == "resume-root-v1" and data["passed"] is True and data["package"] == VERSION
             and re.fullmatch("[a-f0-9]{64}", data["wheel_sha256"])
             and isinstance(data["qwen"], list) and data["scripts"] == _sources(bool(data["qwen"])),
             "Wrong study, wheel or scripts")
    summaries = [_trial(t) for t in data["trials"]]
    _require(summaries and len(summaries) == len({r["device"] for r in summaries}), "Missing or repeated device")
    result = dict(trials=summaries)
    if data["qwen"]:
        from benchmarks import resume_root_qwen
        result["qwen"] = resume_root_qwen.verify(data["qwen"])
    return result


def _measure(cli, device, folder):
    folder.mkdir()
    recipe = folder / "resume_root.py"
    shutil.copyfile(ROOT / SCRIPTS[1], recipe)
    state = folder / "state"
    output, weights = folder / "result.json", folder / "weights.pt"
    costs = {}
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1")

    def call(label, cmd, reject=None):
        start = perf_counter()
        proc = subprocess.run(cmd, cwd=folder, stdin=subprocess.DEVNULL, capture_output=True, env=env, timeout=150)
        costs[label] = perf_counter() - start
        if reject:
            _require(proc.returncode == 1 and not proc.stdout and reject in proc.stderr.decode()
                     and not output.exists() and not weights.exists(), "Unexpected outcome for " + label)
            return proc.returncode
        if proc.returncode:
            raise RuntimeError(label + " failed: " + proc.stderr.decode(errors="replace")[-1000:])
        return _loads(proc.stdout)

    def files():
        return {p.name: sha256(p.read_bytes()).hexdigest() for p in state.glob("forest-p-v1-*/*.pt")}

    shared = ["--checkpoint-dir", state, "--device", device]
    fault = call("fault", [sys.executable, "-IB", recipe, *shared, "--interrupt"])
    before = files()
    _require(len(before) == 1, "Missing helper failure snapshot")
    resume = [cli, "resume-root", recipe, *shared, "--checkpoint-interval", "2", "--require-check"]
    publish = [*resume, "--workload", "demo-root-v1", "--output", output, "--export-weights", weights]
    wrong = call("wrong_host", [*publish, "--host", "wrong-rank-zero"], "topology")
    journal = state / ".forest-p-ssh.json"
    with journal.open("x") as temp:
        temp.write("{}")
    supervised = call("supervised", publish, "SSH")
    journal.unlink()  # Only the synthetic refusal fixture owned by this test.
    _require(before == files(), "Rejected launch changed the committed prefix")
    first = call("resume", publish)
    final = files()
    _require(len(final) == 3 and before.items() <= final.items()
             and first == _loads(output.read_bytes()), "Missing commits or incorrect saved receipt")
    repeated = call("repeat", resume)
    _require(files() == final and first["check"] == repeated["check"], "Completed restart changed state")
    report = call("report", [cli, "report", output, "--verify-export", weights])
    _require(report["export"] == first["export"] and report["device"] == device, "Wrong verified export")

    def compact(result):
        _require(result["trainer_version"] == VERSION and result["devices"] == [device]
                 and result["command"] == "resume-root" and result["selection"]["action"] == "direct"
                 and result["recipe_sha256"] == sha256(recipe.read_bytes()).hexdigest()
                 and result["workload"] == sha256(b"demo-root-v1").hexdigest(), "Unexpected recipe or device")
        fields = ("quality_ok", "resumed_from_step", "steps", "optimizer_steps", "valid_tokens", "validation", "recovery")
        return dict(source=result["selection"]["source"], **{k: result[k] for k in fields})

    return dict(device=device, fault=fault, exit_codes=dict(wrong_host=wrong, supervised=supervised),
                resume=compact(first), repeat=compact(repeated), export_verified=report["export_verified"],
                reference=first["check"], unchanged=True, seconds=costs, weights_sha256=first["export"]["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", type=Path)
    mode.add_argument("--wheel", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--devices", nargs="+", choices=("cpu", "mps"))
    for name in ("qwen-series", "model-dir", "fixture"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    qwen = (args.qwen_series, args.model_dir, args.fixture)
    if args.check:
        if args.output or args.devices or any(qwen):
            parser.error("Use --check by itself")
        result = verify(_loads(args.check.read_bytes()))
    else:
        if not args.output or os.path.lexists(args.output) or (any(qwen) and not all(qwen)):
            parser.error("Use a new --output and supply either all three Qwen paths or none")
        devices = args.devices or ["cpu"]
        if len(set(devices)) != len(devices):
            parser.error("Choose each device once")
        cli = Path(sysconfig.get_path("scripts")) / ("forest-p.exe" if os.name == "nt" else "forest-p")
        wheel_hash = _installed(args.wheel)
        data = dict(kind="resume-root-v1", package=VERSION, wheel_sha256=wheel_hash, passed=True,
                    scripts=_sources(all(qwen)), qwen=[], trials=[])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            data["trials"] = [_measure(cli, d, folder / d) for d in devices]
            if all(qwen):
                from benchmarks import resume_root_qwen
                data["qwen"] = resume_root_qwen.run(*(path.resolve() for path in qwen), cli, folder)
        data["sha256"] = _digest(data)
        result = verify(data)
        write_json_atomic(args.output, data, overwrite=False, trailing_newline=True, indent=2)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
