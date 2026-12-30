"""Compare two scheduling policies on the same stream of ordinary Qwen work.

Both histories start with the same completed assignments. Only the dedicated
arm pays for an additional CPU job. Controls never write into either history.
"""
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.qwen_reuse import AUTO, COLD, MAX_AGE_SECONDS, ORDER, PROTOCOL, WORKERS
from benchmarks.run_qwen_payback import _study
from benchmarks.run_qwen_recency import WORKERS as LOAD_WORKERS, _arguments, _backups


def _route(arm, index, collection, copies, origin):
    if arm.startswith("scheduled_"):
        return arm.removeprefix("scheduled_"), collection
    if arm == "probe_cpu":
        copies.update(_backups(collection, origin, {name: MAX_AGE_SECONDS for name in AUTO})[0])
        return "collect_cpu", copies["dedicated"]
    if arm in AUTO:
        return "auto", copies[arm]
    return arm, None


def measure(args):
    if WORKERS != LOAD_WORKERS:
        raise ValueError("Mismatched CPU pressure")
    return _study(args, PROTOCOL, ORDER, dict(cold=COLD), _route)


if __name__ == "__main__":
    measure(_arguments(None, __doc__))
