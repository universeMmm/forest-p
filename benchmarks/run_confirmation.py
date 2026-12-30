"""Interleave two repeats of every fixed Transformer placement around each automatic job.

Every submission starts a new process. Only the prescheduled and automatic
jobs share history. A prescheduled pair can explicitly confirm a pending
observation, even if the plan has a different choice. No extra probe runs.
"""
import argparse
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

from benchmarks.report import write_json_atomic

PROTOCOL = "copy-confirmation-v1"
FIXED = ("fresh", "parallel", "series")
PREFIX = ("fresh", "series", "parallel", "series")
ORDER = (tuple((0, "scheduled", name) for name in PREFIX)
         + tuple((i, role, name) for i, order in enumerate(permutations(FIXED), 1)
                 for role, names in (("scheduled", ("parallel",)), ("before", order),
                                     ("auto", ("auto",)), ("after", order[::-1]))
                 for name in names))
STEPS = {"short": 3, "standard": 5}
TOLERANCE = .0002


def workload():
    files = ("train_transformer.py", "experiment_history.py", "experiment_series.py")
    return sha256(PROTOCOL.encode() + b"".join((ROOT / "examples" / name).read_bytes() for name in files)).hexdigest()


def configuration(device, revision):
    from forest_p.experiments import RunEstimate, SeriesSpec

    primary = {task: (device,) for task in STEPS}
    pair = dict(primary, short=("cpu",))
    options = {task: [RunEstimate(group)] for task, group in primary.items()}
    options["short"].append(RunEstimate(("cpu",)))
    return primary, pair, options, SeriesSpec(tuple(STEPS), device, revision)


def _worker(folder, device, offset):
    from importlib.metadata import version
    from examples import experiment_history as jobs, experiment_series as series
    from forest_p.experiments import ExperimentHistory, batch_confirmation
    from forest_p._experiment_history import _digest

    if jobs.STEPS != STEPS or jobs.TARGET != 2.:
        raise ValueError("Example configuration differs from protocol")
    index, role, mode = ORDER[offset]
    revision = workload()
    primary, pair, options, spec = configuration(device, revision)
    live = role in ("scheduled", "auto")
    engine = ExperimentHistory(folder / ("live" if live else f"control-{offset}"), revision, device)
    key = engine._key()

    def snapshot():
        status, rows = engine._recent(key, None, capture={})
        if status not in ("hit", "miss"):
            raise ValueError(f"Cannot use history: {status}")
        return _digest(rows)

    initial = snapshot()
    plan, advice, planning = None, None, 0.
    origin = time.perf_counter()
    if role == "auto" or (index and role == "scheduled"):
        plan = engine.plan(options, series=spec, reuse_batches=[pair])
        advice = batch_confirmation(plan, pair)
        planning = time.perf_counter() - origin
    if role == "auto":
        if plan["selected"] is None:
            report = engine.run_series(spec, series.open_series)
        else:
            report = engine.execute(plan, jobs.train, open_series=series.open_series)
    elif mode == "series":
        report = engine.run_series(spec, series.open_series)
    elif advice:
        report = engine.confirm_batch(plan, pair, jobs.train)
    else:
        report = engine.run(pair if mode == "parallel" else primary, jobs.train, explain=True)
    wall = time.perf_counter() - origin
    return dict(index=index, offset=offset, role=role, mode=mode, version=version("forest-p"),
                context=key, workload=revision, plan=plan, advice=advice, planning_s=planning, wall_s=wall,
                input_digest=initial, output_digest=snapshot(), report=report)


def measure(folder, device):
    folder.mkdir(parents=True, exist_ok=False, mode=0o700)
    data = dict(protocol=PROTOCOL, device=device, records=[], complete=False, errors=[])
    target = folder / "measurements.json"

    def save():
        write_json_atomic(target, data, trailing_newline=True)

    started = time.monotonic()
    try:
        save()
        for offset, _ in enumerate(ORDER):
            start = time.monotonic()
            result = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--device", device,
                                     "--output", str(folder), "--worker", str(offset)],
                                    env=dict(os.environ, OMP_NUM_THREADS="1"), check=True,
                                    stdout=subprocess.PIPE, text=True)
            end = time.monotonic()
            row = json.loads(result.stdout)
            row.update(window_s=[start - started, end - started], seconds=end - start)
            data["records"].append(row)
            save()
            report = row["report"]
            if not report["quality_ok"] or report["history"]["status"] != "recorded":
                raise ValueError("Unusable training or recording failure")
            print(offset, row["role"], row["mode"], report["selected"],
                  "confirm" if "confirmation" in report else "-", round(row["seconds"], 3), flush=True)
        data["complete"] = True
    except BaseException as exc:
        data["errors"].append(type(exc).__name__)
        raise
    finally:
        save()
    return data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("mps", "cuda:0"), required=True)
    p.add_argument("--worker", type=int, choices=range(len(ORDER)), help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.worker is None:
        measure(args.output, args.device)
    else:
        print(json.dumps(_worker(args.output, args.device, args.worker), allow_nan=False))


if __name__ == "__main__":
    main()
