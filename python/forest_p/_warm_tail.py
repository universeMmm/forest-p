"""Reuse recently executed microbatch widths within a fixed sequence length."""

from collections import OrderedDict


class WarmTailPlanner:
    def __init__(self):
        self._sequences = OrderedDict()

    def known_widths(self, sequence_length):
        """Return the widths actually observed for this length without refreshing them."""
        context = self._sequences.get(sequence_length)
        return frozenset(context[1]) if context is not None else frozenset()

    def pair(self, sequence_length, cap, tail):
        """Split one full microbatch and its cold tail into two known widths."""
        context = self._sequences.get(sequence_length)
        if context is None:
            return None
        _, observed = context
        if tail in observed:
            return None
        total = cap + tail
        # Choose the largest valid first width to keep the boundary near its original position.
        first = max((width for width in observed
                     if total - width <= width <= cap and total - width in observed), default=0)
        return (first, total - first) if first else None

    def observe(self, sequence_length, widths):
        """Record distinct widths in execution order after a successful step."""
        revision, observed = self._sequences.pop(sequence_length, (0, OrderedDict()))
        revision += 1
        for width in widths:
            observed[width] = revision
            observed.move_to_end(width)
        while len(observed) > 16 or next(iter(observed.values())) <= revision - 16:
            observed.popitem(last=False)
        self._sequences[sequence_length] = (revision, observed)
        if len(self._sequences) > 8:
            self._sequences.popitem(last=False)
