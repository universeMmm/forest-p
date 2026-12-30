"""Run five real CPU/accelerator pairs with one deliberately delayed callback.

This is an opt-in state transition check, never a speed benchmark. Use a
fresh output directory. Preserve reports even when natural variation keeps
the experiment from reaching the intended states. No automatic retries.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_confirmation import _same, _tasks
from benchmarks.compare_qwen_cluster import _require
from benchmarks.report import write_json_atomic
from benchmarks.run_confirmation import configuration, TOLERANCE, workload


# The third pair experiences a large one-off stall. The fourth returns to
# ordinary speed, which should itself be a change from the delayed sample.
EXPECTED = ("missing_overlap", "insufficient_samples", None, "timing_changed", "timing_changed", None)


def measure(folder, device, *, clock=time.perf_counter, sleep=time.sleep):
    from examples.experiment_history import train
    from forest_p.experiments import ExperimentHistory, batch_confirmation

    folder.mkdir(parents=True, exist_ok=False, mode=0o700)
    revision = workload()
    _, pair, jobs, _ = configuration(device, revision)
    history = ExperimentHistory(folder / "timings", revision, "delayed-pair-" + device)
    data = dict(protocol="copy-confirmation-delay-v1", device=device, passed=False, states=[], reports=[])
    metrics = defaultdict(list)

    def save():
        write_json_atomic(folder / "probe.json", data, trailing_newline=True)

    try:
        for index, expected in enumerate(EXPECTED):
            plan = history.plan(jobs, reuse_batches=[pair])
            entry, = [r for r in plan["history"]["coverage"] if r.get("whole_batch")]
            advice = batch_confirmation(plan, pair)
            data["states"].append(dict(selected=plan["selected"], coverage=entry, advice=advice))
            save()
            _same(entry["reason"], expected, "confirmation state")
            _same(plan["selected"], "independent" if expected is None else None, "automatic choice")
            if index == len(EXPECTED) - 1:
                break

            def callback(task, resources, attempt):
                result = train(task, resources, attempt)
                if index == 2 and task == "short" and result["quality_ok"]:
                    start = clock()
                    sleep(3.)
                    result = dict(result, injected_seconds=clock()-start)
                return result

            if index == 0:
                report = history.run(pair, callback, explain=True)
            elif index == 2:
                report = history.execute(plan, callback)
            else:
                _require(advice is not None, "Expected a pending confirmation")
                report = history.confirm_batch(plan, pair, callback)
                _same(report["confirmation"], advice, "confirmation conditions")
            data["reports"].append(report)
            save()
            row = dict(report=report, role="auto" if index == 2 else "scheduled", plan=plan)
            _tasks(row, device, "parallel", metrics)
            _require(report["history"]["status"] == "recorded" and report["history"]["batches"] == 1
                     and report["history"]["outcomes"][0]["accepted"] is True, "Unrecorded pair")
            if index == 2:
                attempt = report["tasks"][0]["attempts"][0]
                _require(3. <= attempt["result"]["injected_seconds"] <= attempt["elapsed_seconds"],
                         "Delay not observed inside the short job")
            data["max_difference"] = max(max(values)-min(values) for values in metrics.values())
            _require(data["max_difference"] <= TOLERANCE, "Training outcomes differ")
        data["passed"] = True
    except BaseException as exc:
        data["error"] = type(exc).__name__
        raise
    finally:
        save()
    return data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("mps", "cuda:0"), required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    try:
        data = measure(args.output, args.device)
    except (OSError, ValueError, RuntimeError) as exc:
        p.error(str(exc))
    print(json.dumps(dict(passed=data["passed"], states=[s["coverage"]["reason"] for s in data["states"]],
                          max_difference=data["max_difference"]), allow_nan=False))


if __name__ == "__main__":
    main()
