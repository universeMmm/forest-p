"""Use comparable CPU microbatch measurements to update the sample allocator."""

import math
import sys


CAPABILITY = "cpu_cap_rate_v1"
CAPABILITY_V2 = "cpu_cap_rate_v2"
SHAPE = "cpu_cap_shape_v1"
STATUS = "cpu_cap_rate"


def _known(value):
    return type(value) is int and 0 < value <= sys.maxsize


def offer(current, following, width):
    if not _known(current):
        return None
    return [current, following if _known(following) else None, width if _known(width) else None]


def common_shape(offers):
    """Return the actual shared length, optional forecast, and per-rank widths."""
    offers = list(offers)
    if not offers or any(type(item) is not list or len(item) != 3 for item in offers):
        return None
    current, following, _ = offers[0]
    if not _known(current) or any(not _known(item[0]) or item[0] != current for item in offers):
        return None
    if not _known(following) or any(not _known(item[1]) or item[1] != following for item in offers):
        following = None
    return [current, following, [item[2] if _known(item[2]) else None for item in offers]]


class Feedback:
    """Compare adjacent committed steps, without changing any caller's microbatch cap."""

    def __init__(self, cpu_ranks, *, recover_expansion=False):
        self._cpu_ranks = tuple(cpu_ranks)
        self._recover_expansion = recover_expansion
        self._previous = None
        self.expanded_ranks = []

    def commit(self, shape, counts, times_s, rates_before, rates, *, comparable):
        previous, self._previous = self._previous, None
        self.expanded_ranks = []
        if (not comparable or type(shape) is not list or len(shape) != 3 or not _known(shape[0])
                or type(shape[2]) is not list or len(shape[2]) != len(counts)):
            return []

        current, following, widths = shape
        total = sum(counts)
        widths = tuple(width if _known(width) and width <= count and type(seconds) in (int, float)
                       and 0 < seconds < math.inf else None
                       for width, count, seconds in zip(widths, counts, times_s, strict=True))
        self._previous = current, total, widths, tuple(counts) if self._recover_expansion else None
        if previous is None or previous[:2] != (current, total) or not _known(following) or following != current:
            return []

        adjusted = []
        for rank in self._cpu_ranks:
            width, old_width = widths[rank], previous[2][rank]
            if width is None or old_width is None or counts[rank] <= width or old_width == width:
                continue
            measured = counts[rank] / times_s[rank]
            prior = rates_before[rank]
            if width < old_width and 0 < measured < prior:
                # Since this shard still splits, its smaller width was imposed by a smaller cap.
                bounded = max(prior / 1.5, measured)
                if bounded < rates[rank]:
                    rates[rank] = bounded
                    adjusted.append(rank)
            elif (self._recover_expansion and width > old_width and previous[3][rank] > old_width
                  and measured >= prior * 1.5):
                # Both shards split. More rows alone cannot explain the wider calls.
                bounded = min(prior * 1.75, measured)
                if bounded > rates[rank]:
                    rates[rank] = bounded
                    adjusted.append(rank)
                    self.expanded_ranks.append(rank)
        return adjusted
