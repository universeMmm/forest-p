"""Repeat the dedicated link interruption with explicit peer-exit supervision."""
import argparse
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_macs import _sources
from benchmarks.qwen_mac_worker import connected, inspect_workers, require, write
from benchmarks.run_qwen_link import SOURCES, Interrupt, branch
from examples.qwen_recover import configure, generations, run_job, settings

FAST_SOURCES = (*SOURCES, "benchmarks/run_qwen_peer_exit.py")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    args = p.parse_args()
    configure(args)
    require(connected(args), "Open an authenticated helper connection first")
    meta = inspect_workers(args, True)
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    seeds = list(range(args.seed, args.seed + 3))
    write(root / "manifest.json", dict(workers=meta, sources=_sources(FAST_SOURCES), seeds=seeds))
    for seed in seeds:
        args.seed = seed
        group = root / str(seed)
        jobs = group / "jobs"
        fault = run_job(args, jobs / "fault", group / "fault", meta["hosts"], pair=True,
                        resume=False, interruption=Interrupt(), stop_on_peer_failure=True)
        notice = fault["peer_failure"]
        require(notice and notice["requested_seconds"] is not None and connected(args),
                "Peer failure did not trigger the requested shutdown")
        require([row["step"] for row in fault["after"]] == [8, 16] and all(row["intact"] for row in fault["after"]),
                "Unexpected commit set")
        elapsed = fault["seconds"] - fault["cut"]["disconnected_seconds"]
        print(f"{seed} stopped after {elapsed:.3f}s exits={fault['exit_codes']}", flush=True)
        require(branch(group, "shrink") == fault["after"], "Different restart boundary")
        result = run_job(args, jobs / "shrink", group / "shrink", meta["hosts"],
                         pair=False, resume=True, shrink=True)
        require(generations(group / "fault") == fault["after"], "Original checkpoint changed")
        print(f"{seed} resumed on root in {result['seconds']:.3f}s", flush=True)


if __name__ == "__main__":
    main()
