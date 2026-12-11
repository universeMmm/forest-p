"""Measure exclusive host costs of live eager dispatch on matched variable TinyDecoder traces."""
import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns
from types import CodeType
from unittest.mock import patch

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def targets():
    """Keep synchronization, event APIs, and trace bookkeeping out of controller time."""
    from torch.mps import Event
    from forest_p import _automatic_training as auto, _orchestration as policy, _drift, _torch_ops
    from benchmarks import devices
    from benchmarks._matched_routes import MatchedRoutes

    groups = {
        "dispatch": [_torch_ops._route, auto.automatic_preference],
        "optimizer_hooks": [auto._before_update, auto._after_update],
        "window_preparation": [auto._Window.__init__, auto._Window.prepare, policy._Workload.next_trial,
                               policy._Step.__init__],
        "commit_and_neighbors": [policy._Workload.commit, auto._OptimizerState.adapt_sequence],
        "drift_monitor": [policy._Workload.observe_boundary, _drift.DriftMonitor.observe],
        "calibration_barrier": [policy._synchronize],
        "external_barrier": [devices.sync],
        "event_api": [_drift._record, Event.query, Event.elapsed_time],
        "trace": [MatchedRoutes.begin, MatchedRoutes.end],
    }
    # A policy revision may move preparation from window construction to commit.
    for owner, name in ((auto._AutomaticWorkload, "prepare_next_visit"), (policy, "_native_choices")):
        if hasattr(owner, name):
            groups["window_preparation"].append(getattr(owner, name))
    labels = {f.__code__: group for group, functions in groups.items() for f in functions}
    # These local callbacks execute inside training, unlike the generator which
    # installs them. Register by code object to include dynamically created hooks.
    for code in inspect.unwrap(MatchedRoutes.instrument).__code__.co_consts:
        if isinstance(code, CodeType):
            labels[code] = "trace"
    return labels


class ExclusiveTimes:
    """Measure selected Python boundaries; charge nested selected calls only once."""

    def __init__(self, labels=None):
        self.labels = targets() if labels is None else labels
        # Hashing a Python code object can traverse a large constants table.
        # Address-keyed counters keep this cost outside the measured run.
        self.stats = {id(code): [0, 0] for code in self.labels}
        self.stack = []

    def enter(self, code, offset):
        envelope = perf_counter_ns()
        cell = [code, envelope, 0, 0]
        self.stack.append(cell)
        cell[2] = perf_counter_ns()

    def leave(self, code, offset, result):
        end = perf_counter_ns()
        active, envelope, start, nested = self.stack.pop()
        if active is not code:
            raise RuntimeError("Unbalanced control-function profile")
        stat = self.stats[id(code)]
        stat[0] += 1
        stat[1] += end - start - nested
        if self.stack:
            # Exclude the child's entry/exit bookkeeping from its parent, too.
            self.stack[-1][3] += perf_counter_ns() - envelope

    @contextmanager
    def measure(self):
        if not hasattr(sys, "monitoring"):
            raise RuntimeError("The selective profiler requires CPython 3.12 or later")
        mon = sys.monitoring
        tool_id = mon.PROFILER_ID
        mon.use_tool_id(tool_id, "forest-p online profile")
        events = mon.events
        try:
            mon.register_callback(tool_id, events.PY_START, self.enter)
            mon.register_callback(tool_id, events.PY_RETURN, self.leave)
            for code in self.labels:
                mon.set_local_events(tool_id, code, events.PY_START | events.PY_RETURN)
            yield
        finally:
            for code in self.labels:
                mon.set_local_events(tool_id, code, 0)
            mon.register_callback(tool_id, events.PY_START, None)
            mon.register_callback(tool_id, events.PY_RETURN, None)
            mon.free_tool_id(tool_id)
        if self.stack:
            raise RuntimeError("Profile ended with unfinished control calls")

    def report(self):
        group_ns = Counter()
        functions = []
        for code in self.labels:
            calls, elapsed = self.stats[id(code)]
            if not calls:
                continue
            group = self.labels[code]
            group_ns[group] += elapsed
            functions.append(dict(group=group, name=code.co_qualname,
                                  calls=calls, exclusive_ms=elapsed / 1e6))
        return dict(group_ms={k: v / 1e6 for k, v in group_ns.items()}, functions=functions)


def run_arm(args):
    if args.arm == "dynamic":
        os.environ["FOREST_P_STATIC_DISPATCH"] = "1"
    else:
        os.environ.pop("FOREST_P_STATIC_DISPATCH", None)
    from benchmarks._matched_routes import MatchedRoutes
    from benchmarks.compare_orchestration import worker

    original = MatchedRoutes.instrument
    profile = ExclusiveTimes() if args.mode == "profiled" else None

    @contextmanager
    def profiled(trace):
        with original(trace), profile.measure():
            yield

    with patch.object(MatchedRoutes, "instrument", profiled) if profile else nullcontext():
        run = worker(argparse.Namespace(arm=args.arm, seed=args.seed, steps=384, tail_steps=64,
                                        data=args.data, output=args.output, device="mps",
                                        matched_events=True, fixed_events=False, variable_length=True,
                                        plan=None, routes_from=None, native_validation=True))
    if run["metadata"]["chip"] != "Apple M5":
        raise RuntimeError("This diagnostic requires the M5 backend")
    run["host_profile"] = profile.report() if profile else None
    with (args.output / f"{args.seed}-{args.arm}.json").open("x", encoding="utf-8") as out:
        json.dump(run, out, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1729, 1730, 1731])
    parser.add_argument("--mode", choices=["profiled", "control"])
    parser.add_argument("--arm", choices=["capture", "dynamic"])
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.arm:
        run_arm(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    summary = []
    for i, seed in enumerate(args.seeds):
        modes = ["profiled", "control"] if i % 2 == 0 else ["control", "profiled"]
        for mode in modes:
            directory = args.output / mode
            directory.mkdir(exist_ok=True)
            runs = []
            for arm in ["capture", "dynamic"]:
                subprocess.run([sys.executable, __file__, "--data", str(args.data), "--output", str(directory),
                                "--mode", mode, "--seed", str(seed), "--arm", arm], check=True)
                run = json.loads((directory / f"{seed}-{arm}.json").read_text())
                runs.append(run)
            live, replay = runs
            for key in ("actual_batches_sha256", "initial_weights_sha256", "full_tokens",
                        "external_sync_steps", "package_source_sha256", "variable_batches"):
                if live[key] != replay[key]:
                    raise ValueError(f"Unmatched {key}")
            for key in ("timing_sha256", "route_sha256", "events", "calibration_barriers"):
                if live["matched"][key] != replay["matched"][key]:
                    raise ValueError(f"Unmatched {key}")
            summary.append(dict(seed=seed, mode=mode, live_s=live["training_s"], replay_s=replay["training_s"],
                                batches_sha256=live["actual_batches_sha256"], full_tokens=live["full_tokens"],
                                external_sync_steps=live["external_sync_steps"],
                                timing={k:live["matched"][k] for k in ("timing_sha256", "route_sha256",
                                                                      "events", "calibration_barriers")},
                                live=live["host_profile"], replay=replay["host_profile"]))
            print(seed, mode, live["training_s"], replay["training_s"],
                  live["host_profile"]["group_ms"] if live["host_profile"] else {}, flush=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
