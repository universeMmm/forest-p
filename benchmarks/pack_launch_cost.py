"""Attach numeric step timings from a completed local launch study, without local identifiers."""
import argparse
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_launch_cost import replay
from benchmarks.check_qwen_series import _offline_package, _PACKAGE
from benchmarks.qwen_cluster import _digest
from benchmarks.report import write_json_atomic
from benchmarks.summarize_qwen_trials import _load


def _read_run(path, data, case, name):
    from benchmarks.run_launch_cost import _startup
    from benchmarks.run_profile_reuse import _summary
    from benchmarks.run_step_cycle import _allocations

    raw = _load(path)
    row = case["runs"][name]
    label = "single" if name in ("torch", "cpu") else name
    accelerator = "cpu" if name == "cpu" else data["accelerator"]
    expected = _summary(raw, row["wall_s"], label, accelerator, case["seed"], case["steps"], row["loss_delta"])
    expected["forest_p_operators_enabled_in_training"] = raw["forest_p_operators_enabled_in_training"]
    if row["source"] is not None:
        expected["history_write"] = raw["history_write"]
    if (_digest({k: row[k] for k in expected}) != _digest(expected)
            or _digest(raw["fixture_identity"]) != _digest(case["fixture"])
            or _digest(raw["source_sha256"]) != case["source_sha256"]
            or any(_digest(raw[k]) != _digest(case[k]) for k in ("optimizer", "workload_config"))):
        raise ValueError("Different training run")
    # The outer process owns the first and last timestamps. Check the intervals
    # between them against both original clocks before discarding the timestamps.
    parent = _load(Path(str(path) + ".startup.json"))
    start = parent["script_start"] - row["startup_s"]["interpreter"]
    parts = _startup(start, row["wall_s"], parent, raw["phase_clock"], row["selection_s"])
    if any(abs(seconds - row["startup_s"][k]) > 1.e-8 for k, seconds in parts.items()):
        raise ValueError("Different launch timings")
    matrix = _allocations(raw["workers"], raw["sequence_lengths"])
    for i, (event, counts) in enumerate(zip(raw["history"], matrix, strict=True), 1):
        if type(event["step"]) is not int or event["step"] != i or _digest(event["allocations"]) != _digest(counts):
            raise ValueError("Inconsistent allocation or step history")
    if name in ("zero", "joint"):
        return dict(seconds=[event["rank0_trainer_step_seconds"] for event in raw["history"]],
                    cpu_samples=[counts[1] if name == "joint" else 0 for counts in matrix])


def pack(folder):
    data = _load(folder / "summary.json")
    replay(data)
    if "trainer_steps" in data:
        raise ValueError("Expected original study output")
    evidence = []
    with _offline_package(_PACKAGE):
        for case in data["cases"]:
            record = dict(seed=case["seed"])
            for name in case["order"]:
                path = folder / str(case["seed"]) / (name + ".json")
                timings = _read_run(path, data, case, name)
                if timings is not None:
                    record[name] = timings
            evidence.append(record)
    data["trainer_steps"] = evidence
    replay(data)
    write_json_atomic(folder / "archive.json", data, trailing_newline=True, overwrite=False)
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path, help="Original output of run_launch_cost.py")
    args = parser.parse_args(argv)
    try:
        pack(args.study)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
