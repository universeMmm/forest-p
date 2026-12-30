"""Train with the installed CLI and reload each weights-only export in a fresh CPU process.

python benchmarks/validate_export.py --device cpu --hf --output exports.json
python -B -S benchmarks/validate_export.py --check exports.json

Each wall time includes process startup and exit, excluding installation, file
copies and offline checks. Offline replay checks receipts, not the deleted tensors.
"""

import argparse
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.report import write_json_atomic
from benchmarks.validate_cli import ROOT, SEEDS, _digest, _loads, _number, _quality, _require


PROTOCOL = "installed-export-v1"
ATOL = 2.e-4


def _schedule(device, hf):
    _require(type(hf) is bool and isinstance(device, str)
             and re.fullmatch(r"cpu|mps|cuda:(?:0|[1-9][0-9]{0,2})", device)
             and (not device.startswith("cuda:") or int(device[5:]) <= 127), "Invalid device or hf flag")
    names = ("forecast", "masked_gpt") if hf else ("forecast",)
    return {name: sha256((ROOT / "examples" / (name + ".py")).read_bytes()).hexdigest() for name in names}


def _reload(name):
    # Executed only in a temporary directory with a recipe and two .pt files.
    # There is no optimizer checkpoint here and no retraining in this process.
    from importlib import import_module
    import torch

    sys.path.insert(0, str(Path.cwd()))
    recipe = import_module(name)
    _require(Path(recipe.__file__).resolve() == Path.cwd() / (name + ".py"), "Wrong inference recipe")
    job = recipe.make_job()
    data = job.batch(-1, 0, job.batch_size, "cpu")
    rows, states, outputs = {}, [], []
    for role in ("full", "resume"):
        path = Path(role + ".pt")
        state = torch.load(path, weights_only=True, map_location="cpu")
        model = job.model_factory().cpu().eval()
        model.load_state_dict(state, strict=True)
        loaded = model.state_dict()
        _require(loaded.keys() == state.keys(), "State dictionary keys changed")
        for key, value in loaded.items():
            torch.testing.assert_close(value, state[key], atol=0., rtol=0.)
            _require(torch.isfinite(value).all().item(), "Non-finite weight")
        with torch.no_grad():
            score = job.validate(model)
            output = (model(input_ids=data["input_ids"], attention_mask=data["attention_mask"]).logits
                      if name == "masked_gpt" else model(data[0]))
        _require(torch.isfinite(output).all().item(), "Non-finite prediction")
        states.append(loaded)
        outputs.append(output)
        rows[role] = dict(sha256=sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size,
                          tensors=len(state), validation=score, output_shape=list(output.shape))
    rows["max_state_difference"] = max((v - states[1][k]).abs().max().item() for k, v in states[0].items())
    rows["max_output_difference"] = (outputs[0] - outputs[1]).abs().max().item()
    return rows


def _recipe_summary(data, name, digest):
    commands = {k: data["calls"][name + "_" + k] for k in ("full", "prefix", "resume", "reload")}
    for item in commands.values():
        _require(_number(item["wall_s"]) and item["wall_s"] > 0, "Invalid duration")
    reload = commands["reload"]["result"]
    tokens = name == "masked_gpt"
    workload = commands["full"]["result"]["workload"]
    validation = []
    for key in ("full", "prefix", "resume"):
        row = commands[key]["result"]
        steps = 2 if key == "prefix" else 4
        resumed = key == "resume"
        _require(row["sha256"] == _digest({k: v for k, v in row.items() if k != "sha256"})
                 and row["protocol"] == "forest-p-local-v1" and row["trainer_version"] == data["trainer_version"],
                 "Invalid training receipt")
        choice = row["selection"]
        ranks = choice["selected_ranks"]
        _require(row["command"] == ("resume" if resumed else "train") and row["recipe_sha256"] == digest
                 and row["seed"] == SEEDS[name] and row["workload"] == workload and re.fullmatch("[a-f0-9]{64}", workload)
                 and row["devices"] == [data["device"]] and len(ranks) == 1
                 and [p["device"] for p in choice["roster"] if p["rank"] in ranks] == row["devices"]
                 and choice["source"] == ("checkpoint" if resumed else "manual"), "Wrong recipe or routing")
        _require(row["steps"] == row["optimizer_steps"] == steps and row["resumed_from_step"] == (2 if resumed else 0)
                 and row["valid_tokens"] == ({2: 63, 4: 122}[steps] if tokens else None)
                 and row["has_check"] is row["quality_ok"] is True and _number(row["validation"])
                 and 0 <= row["check_seconds"] <= row["elapsed_seconds"] <= commands[key]["wall_s"], "Invalid training")
        _quality(row["check"], steps, tokens)
        if key == "prefix":
            _require("export" not in row and "export_seconds" not in row, "Unexpected prefix export")
            continue
        saved, loaded = row["export"], reload[key]
        _require(set(saved) == {"format", "sha256", "bytes", "tensors"} and saved["format"] == "state_dict"
                 and re.fullmatch("[a-f0-9]{64}", saved["sha256"]) and _number(row["export_seconds"])
                 and 0 <= row["export_seconds"] <= row["elapsed_seconds"] - row["check_seconds"]
                 and all(type(saved[k]) is int and saved[k] > 0 for k in ("bytes", "tensors"))
                 and all(saved[k] == loaded[k] for k in ("bytes", "sha256", "tensors"))
                 and loaded["output_shape"] == ([5, 12, 64] if tokens else [7, 2])
                 and _number(loaded["validation"]), "Export does not match reload")
        validation.append(abs(loaded["validation"] - row["validation"]))
    _require(reload["full"]["tensors"] == reload["resume"]["tensors"], "Different state sizes")
    gaps = dict(max_validation_difference=max(validation), max_state_difference=reload["max_state_difference"],
                max_output_difference=reload["max_output_difference"])
    _require(all(_number(v) and 0 <= v <= ATOL for v in gaps.values()), "Reload outside tolerance")
    return dict(total_wall_s=sum(c["wall_s"] for c in commands.values()),
                export_s=sum(commands[k]["result"]["export_seconds"] for k in ("full", "resume")), **gaps)


def _summary(data):
    sources = _schedule(data["device"], data["hf"])
    expected = {name + "_" + k for name in sources for k in ("full", "prefix", "resume", "reload")}
    _require(data["protocol"] == PROTOCOL and data["passed"] is True and set(data["calls"]) == expected
             and re.fullmatch(r"[0-9]+(?:\.[0-9]+)+(?:\.dev[0-9]+)?(?:\+[a-z0-9.]+)?", data["trainer_version"]),
             "Incomplete export trial")
    recipes = {name: _recipe_summary(data, name, digest) for name, digest in sources.items()}
    return dict(commands=len(expected), recipes=recipes, total_wall_s=sum(v["total_wall_s"] for v in recipes.values()))


def check(data):
    _require(data["sha256"] == _digest({k: v for k, v in data.items() if k != "sha256"}), "Trial checksum mismatch")
    _require(data["summary"] == _summary(data), "Incorrect trial summary")
    return data


def measure(device, hf):
    binary = Path(sysconfig.get_path("scripts")) / ("forest-p.exe" if os.name == "nt" else "forest-p")
    _require(binary.is_absolute() and binary.is_file(), "Install the wheel in this environment first")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env.update(PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1", PYTHONUTF8="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    calls = {}
    data = dict(protocol=PROTOCOL, trainer_version=metadata.version("forest-p"), device=device, hf=hf,
                calls=calls, passed=True)

    def invoke(label, cwd, command):
        start = perf_counter()
        p = subprocess.run(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=300)
        seconds = perf_counter() - start
        _require(p.returncode == 0, f"{label} failed with exit code {p.returncode}")
        calls[label] = dict(wall_s=seconds, result=_loads(p.stdout))

    for name in _schedule(device, hf):
        with TemporaryDirectory(prefix="forest-export-") as tmp:
            client = Path(tmp).resolve()
            _require(not client.is_relative_to(ROOT), "Choose a temporary directory outside the source tree")
            recipe = name + ".py"
            shutil.copyfile(ROOT / "examples" / recipe, client / recipe)
            fixed = ["--device", device]
            checkpoint = ["--checkpoint-dir", "run"]
            invoke(name + "_full", client, [str(binary), "train", recipe, *fixed, "--steps", "4",
                                            "--require-check", "--export-weights", "full.pt"])
            invoke(name + "_prefix", client, [str(binary), "train", recipe, *fixed, "--steps", "2",
                                              "--require-check", *checkpoint])
            invoke(name + "_resume", client, [str(binary), "resume", recipe, *checkpoint, "--steps", "4",
                                              "--require-check", "--export-weights", "resume.pt"])
            inference = client / "inference"
            inference.mkdir()
            for file in (recipe, "full.pt", "resume.pt"):
                shutil.copyfile(client / file, inference / file)
            invoke(name + "_reload", inference, [sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                                                 "--reload", name])
    data["summary"] = _summary(data)
    data["sha256"] = _digest(data)
    return check(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", help="cpu (default), mps or cuda:N")
    parser.add_argument("--hf", action="store_true", help="include masked GPT-2")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--check", type=Path)
    mode.add_argument("--reload", choices=("forecast", "masked_gpt"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.output:
        if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
            parser.error("Choose a new output file in an existing directory")
        result = measure("cpu" if args.device is None else args.device, args.hf)
        write_json_atomic(args.output, result, overwrite=False, indent=2, trailing_newline=True)
    else:
        if args.hf or args.device is not None:
            parser.error("Use --check alone")
        result = check(_loads(args.check.read_bytes())) if args.check else _reload(args.reload)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
