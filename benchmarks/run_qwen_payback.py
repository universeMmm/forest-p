"""Repeat fixed Qwen placements on both sides of a shared history collection.

Both held-out requests see independent copies of the same timing history.
Each fixed control starts with an empty directory, including its repeat.
"""
from dataclasses import replace
from pathlib import Path
import sys
import time

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.qwen_payback import HORIZONS, MAX_AGE_SECONDS, ORDER, PROTOCOL, WORKERS
from benchmarks.report import write_json_atomic
from benchmarks.run_qwen_recency import WORKERS as LOAD_WORKERS, _arguments, _backups, _run, _setup


def measure(args):
    return _study(args, PROTOCOL, ORDER, dict(horizons=list(HORIZONS)), _route)


def _route(arm, index, collection, copies, origin):
    if arm == "recent":
        if not copies:
            copies.update(_backups(collection, origin, {f"held-{i}": MAX_AGE_SECONDS for i in (1, 2)})[0])
        return "auto", copies[f"held-{index}"]
    return arm, collection if arm.startswith("collect_") else None


def _study(args, protocol, order, metadata, route):
    base, settings = _setup(args)
    if base.max_age_seconds != MAX_AGE_SECONDS or LOAD_WORKERS != WORKERS:
        raise ValueError("Mismatched protocol configuration")
    collection = replace(base, directory=args.output / "collection")
    data = dict(protocol=protocol, settings=settings, workers=WORKERS, context=base._key(),
                records=[], errors=[], quality={}, complete=False, **metadata)

    def save():
        write_json_atomic(args.output / "measurements.json", data, trailing_newline=True)

    origin = time.time()
    copies = {}
    try:
        for index, arm, seeds in order:
            label = f"{len(data['records']):02d}-{arm}"
            kind, history = route(arm, index, collection, copies, origin)
            row = dict(index=index, label=label, arm=arm, kind=kind, limit=None, seeds=list(seeds),
                       launched=False, plan=None, plan_s=0., fallback=None, rejected_s=0.)
            data["records"].append(row)
            save()
            if history is None:
                history = replace(base, directory=args.output / f"control-{label}")
            _run(args, history, row, origin, data, save)
        data["complete"] = True
    except BaseException as exc:
        data["errors"].append(type(exc).__name__)
        raise
    finally:
        save()
    return data


if __name__ == "__main__":
    measure(_arguments(None, __doc__))
