"""Run a controlled TCPStore interruption in an isolated dev51 two-Mac study."""
import argparse
from pathlib import Path
import shutil
import sys
from time import perf_counter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.check_qwen_macs import _sources
from benchmarks.qwen_link import fault_link
from benchmarks.qwen_mac_worker import _load, connected, inspect_workers, launch, require, write
from examples.qwen_recover import configure, generations, run_job, settings

SOURCES = ("examples/qwen_recover.py", "benchmarks/qwen_link.py", "benchmarks/run_qwen_link.py",
           "benchmarks/qwen_delivery.py", "benchmarks/qwen_mac_worker.py", "benchmarks/qwen_queue_quality.py",
           "benchmarks/run_qwen_macs.py", "benchmarks/run_mac_forecast.py")
PHASES = ("reference", "fault", "strict", "same", "shrink", "repeat", "damaged")


class Interrupt:
    channel = staticmethod(fault_link)

    def __init__(self):
        self.committed = None

    def check(self, link, checkpoint, started):
        if self.committed is None:
            if not any(checkpoint.glob("forest-p-v1-*/00000000000000000016-*.pt")):
                return
            self.committed = perf_counter()
        if perf_counter() - self.committed < .45:
            return
        closed = link.disconnect()
        return dict(step=16, closed=closed, observed_seconds=self.committed - started,
                    disconnected_seconds=perf_counter() - started)


def branch(root, name, *, damage=False):
    """Use a new directory. Never write to, replace or remove an original generation."""
    target = root / name
    target.mkdir()
    for path in (root / "fault").glob("forest-p-v1-*/*.pt"):
        copy = target / path.parent.name / path.name
        copy.parent.mkdir(exist_ok=True)
        if damage and path.name.startswith("00000000000000000016-"):
            with path.open("rb") as src, copy.open("xb") as dst:
                dst.write(src.read(128))
        else:
            shutil.copyfile(path, copy)
    return generations(target)


def trial(args, root, hosts, order):
    root.mkdir()
    write(root / "order.json", list(order))
    fault = None
    for phase in order:
        name = "shrink" if phase in ("strict", "repeat") else phase
        if phase in ("strict", "same", "damaged"):
            copied = branch(root, name, damage=phase == "damaged")
            if phase == "damaged":
                require(copied[0] == fault[0] and copied[1]["expected"] == fault[1]["sha256"]
                        and not copied[1]["intact"], "Expected a truncated copy only")
            else:
                require(copied == fault, "Copy differs from interrupted state")
        job = root / "jobs" / phase
        command = run_job(args, job, root / name, hosts, pair=phase in ("reference", "same", "fault", "damaged"),
                          resume=phase not in ("reference", "fault"), shrink=phase == "shrink",
                          strict_test=phase == "strict", export=phase != "repeat",
                          interruption=Interrupt() if phase == "fault" else None)
        if phase == "fault":
            fault = command["after"]
            require([g["step"] for g in fault] == [8, 16] and all(g["intact"] for g in fault),
                    "Expected checkpoints 8 and 16")
            require(connected(args), "The SSH control connection was lost")
        elif phase != "strict":
            expected = dict(reference=0, same=16, shrink=16, repeat=32, damaged=8)[phase]
            result = _load(job / "report.json")
            require(result["recovery"]["resumed_from_step"] == expected, "Wrong restart cursor")
        print(f"{args.seed} {phase} {command['seconds']:.3f}s exits={command['exit_codes']}", flush=True)
    require(fault == generations(root / "fault"), "Original generations changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    settings(parser)
    args = parser.parse_args()
    configure(args)
    require(connected(args), "Open the authenticated helper connection first")
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    meta = inspect_workers(args, True)
    seeds = list(range(args.seed, args.seed + 3))
    write(root / "manifest.json", dict(workers=meta, sources=_sources(SOURCES), seeds=seeds))
    launch(args, root, args.seed, "preflight", meta["hosts"])
    for i, seed in enumerate(seeds):
        args.seed = seed
        order = (PHASES if i%2 == 0 else ("fault", "strict", "shrink", "repeat", "same", "damaged", "reference"))
        trial(args, root / str(seed), meta["hosts"], order)


if __name__ == "__main__":
    main()
