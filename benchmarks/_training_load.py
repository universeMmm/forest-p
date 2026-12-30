"""Optional, bounded CPU competition between two validation barriers.

The competing threads run in their own interpreter so they don't share a
Python GIL with either trainer. Closing the control pipe also stops them.
"""
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def validate_interval(workers, start, end, every, steps):
    if type(workers) is not int or not 1 <= workers <= min(6, (os.cpu_count() or 0) * 3 // 5):
        raise ValueError("Use 1 to 6 workers up to 60% of logical CPUs")
    if not every or not 0 < start < end < steps or start % every or end % every:
        raise ValueError("Both CPU load boundaries must be intermediate validation steps")


def _compete(n):
    # This file can also run directly with site-packages disabled.
    from _background_cpu import cpu_competition

    with cpu_competition(n, limit_seconds=120) as load:
        print(json.dumps(load.snapshot()), flush=True)
        sys.stdin.buffer.read(1)
        print(json.dumps(load.snapshot()), flush=True)


@contextmanager
def _child(workers):
    command = [sys.executable, "-B", "-S", str(Path(__file__).resolve()), str(workers)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            yield proc
        finally:
            if not proc.stdin.closed:
                proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise RuntimeError("CPU load process did not exit on pipe close")


class Competition:
    """Run only on rank zero. Transition costs belong to the validation barrier."""

    def __init__(self, workers, start, end):
        self.workers, self.start, self.end = workers, start, end
        self.stack = ExitStack()
        self.proc = None
        self.report = dict(workers=workers, after_step=start, through_step=end)

    def close(self):
        self.proc = None
        self.stack.close()

    def boundary(self, step, stop):
        if step == self.start and not stop:
            begin = time.perf_counter()
            self.proc = self.stack.enter_context(_child(self.workers))
            self.report["start"] = json.loads(self.proc.stdout.readline())
            self.report["launch_s"] = time.perf_counter() - begin
        elif self.proc is not None and (step == self.end or stop):
            begin = time.perf_counter()
            proc = self.proc
            proc.stdin.close()
            end = self.report["end"] = json.loads(proc.stdout.readline())
            self.close()
            self.report.update(finish_s=time.perf_counter() - begin, last_step=step)
            start = self.report["start"]
            if proc.returncode or end["expired"] or any(
                    b <= a for a, b in zip(start["completed"], end["completed"], strict=True)):
                raise RuntimeError("CPU load did not cover the measurement interval")


if __name__ == "__main__":
    _compete(int(sys.argv[1]))
