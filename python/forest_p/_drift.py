"""Sample the active GPU stream to detect changes between operator trials."""

from collections import deque
from math import isfinite
from statistics import mean


WINDOW = 8
SLOWDOWN = 1.20


def _record(device):
    import torch

    if device.type == "cuda":
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(device))
    else:
        event = torch.mps.Event(enable_timing=True)
        event.record()
    return event


class DriftMonitor:
    def __init__(self):
        self.available = True
        self.pending = deque()
        self.baseline = []
        self.windows = 0
        self.alarms = deque(maxlen=16)
        self.last_ms = None
        self.reset()

    def pause(self):
        """Keep settled evidence but never time a window across a probe."""
        self.anchor = None
        self.pending.clear()
        self.slow = 0

    def reset(self):
        self.pause()
        self.baseline.clear()
        self.windows_at_reset = self.windows
        self.last_completed_step = None

    def covering(self, step):
        # Two baseline windows plus two subsequent observations, all in the
        # current settled period. Age the actual GPU window, not its readback.
        return (self.available and self.windows - self.windows_at_reset >= 4
                and step - self.last_completed_step <= 3 * WINDOW)

    def observe(self, device, step):
        if not self.available or (self.anchor is not None and step - self.anchor[0] < WINDOW):
            return False
        try:
            marker = _record(device)
            if self.anchor is not None:
                start, event = self.anchor
                # Do not stall training if the device queue backs up.
                if len(self.pending) < 4:
                    self.pending.append((event, marker, step - start, step))
            self.anchor = (step, marker)
            while self.pending and self.pending[0][1].query() and self.pending[0][0].query():
                first, last, count, end_step = self.pending.popleft()
                ms = first.elapsed_time(last) / count
                if isfinite(ms) and ms > 0:
                    self.last_completed_step = end_step
                    if self._sample(ms, step):
                        self.reset()
                        return True
        except (AttributeError, NotImplementedError, RuntimeError, TypeError):
            # Older backends can supply events without timestamp support.
            self.available = False
            self.reset()
        return False

    def _sample(self, ms, step):
        self.windows += 1
        self.last_ms = ms
        if len(self.baseline) < 2:
            self.baseline.append(ms)
            return False
        reference = mean(self.baseline)
        self.slow = self.slow + 1 if ms >= SLOWDOWN * reference else 0
        if self.slow < 2:
            return False
        self.alarms.append(dict(step=step, reference_ms=reference, observed_ms=ms))
        return True

    def report(self):
        return dict(available=self.available, windows=self.windows, last_ms=self.last_ms,
                    reference_ms=mean(self.baseline) if len(self.baseline) == 2 else None,
                    alarms=[dict(alarm) for alarm in self.alarms])
