"""Compare complete command times with fresh controller processes and held-out seeds."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/fleet_request.py"


def cases():
    for i in range(4):
        for size, variants in ((1, ("auto", "linux")), (3, ("auto", "safe", "parallel", "m4cpu"))):
            for k in range(len(variants)):
                yield size, i, variants[(k + i) % len(variants)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("single-prior", "sweep-prior", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--first-seed", type=int, default=95201)
    p.add_argument("options", nargs=argparse.REMAINDER, help="-- then connection arguments for fleet_request.py")
    args = p.parse_args()
    if not args.options or args.options[0] != "--":
        p.error("pass connection arguments after --")
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for size, i, variant in cases():
        tag = f"{size}-{i}-{variant}"
        history = args.output / tag
        shutil.copytree(args.single_prior if size == 1 else args.sweep_prior, history)
        seed = args.first_seed + 10 * i + (100 if size == 3 else 0)
        mode = "auto" if variant == "safe" else variant
        cmd = [sys.executable, "-IB", str(EXAMPLE), *args.options[1:], "--history", str(history),
               "--steps", "12" if size == 1 else "48", "--count", str(size),
               "--seeds", str(seed), "--mode", mode]
        if variant == "safe":
            cmd.append("--conservative")
        with (args.output / (tag + ".log")).open("xb") as stream:
            start = perf_counter()
            raw = subprocess.check_output(cmd, stdin=subprocess.DEVNULL, stderr=stream, timeout=210)
            elapsed = perf_counter() - start
        receipt = json.loads(raw)
        if receipt["unavailable"] or receipt["recorded"] != "recorded":
            raise RuntimeError("Check the connections and history directory")
        rows.append(dict(variant=variant, command_s=elapsed, **receipt))
        print(tag, receipt["chosen"], round(elapsed, 4), flush=True)
    files = {str(f.relative_to(ROOT)): sha256(f.read_bytes()).hexdigest()
             for f in (EXAMPLE, Path(__file__).resolve(), ROOT / "benchmarks/measure_fleet.py",
                       ROOT / "benchmarks/fleet_forecast.py", ROOT / "examples/forecast.py")}
    (args.output / "report.json").write_text(json.dumps(dict(files=files, rows=rows),
                                                       indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
