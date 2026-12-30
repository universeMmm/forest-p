"""Compare end-only and between-batch CPU checks on the same Qwen queue."""
import argparse
import os
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.run_qwen_queue import measure


# Every scheduled arm uses the same 12 unique seeds. The first 8 jobs have
# fixed placements. Vary order on the 4 later jobs and isolate all controls.
GROUPS = (
    ((52801, 52802), "primary", ("whole", "between", "control")),
    ((52803,), "primary", ("between", "control", "whole")),
    ((52804,), "helper", ("control", "whole", "between")),
    ((52805, 52806), "pair", ("whole", "control", "between")),
    ((52807, 52808), "pair", ("between", "whole", "control")),
    ((52809, 52810), "auto", ("whole", "between", "parallel", "control")),
    ((52811, 52812), "auto", ("control", "parallel", "between", "whole")),
)


def schedule():
    return [(seeds, [(arm if arm in ("control", "parallel") else kind, arm) for arm in arms])
            for seeds, kind, arms in GROUPS]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--accelerator", choices=("mps", "cuda:0"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=Path(".training/tiny-shakespeare.txt"))
    parser.add_argument("--workers", type=int, required=True,
                        help="Extra hash threads during the first short task only in each arm.")
    parser.set_defaults(cpu_threads=4)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= min(6, (os.cpu_count() or 0) * 3 // 5):
        parser.error("Use at most six workers and at most 60% of logical CPUs.")
    measure(args, schedule=schedule(), workers=args.workers)


if __name__ == "__main__":
    main()
