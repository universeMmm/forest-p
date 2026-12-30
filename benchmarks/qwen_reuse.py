"""A common stream of required work followed by six balanced holdouts."""
from benchmarks.scheduling_retention import MAX_AGE_SECONDS

PROTOCOL = "qwen-reuse-v1"
WORKERS = 6
COLD = "series"
AUTO = ("reuse", "dedicated")
# Both policies get exactly the same required work and commit times. The
# dedicated policy additionally runs one otherwise unnecessary short CPU job.
_SCHEDULE = ("fresh", "series", "parallel", "fresh", "series", "parallel", "series", "parallel")
# For each held-out pair, place the two automatic requests around one
# fixed assignment. Reverse each order to balance all pairwise precedences.
_ORDERS = (
    ("reuse", "parallel", "dedicated", "series", "fresh"),
    ("series", "dedicated", "fresh", "reuse", "parallel"),
    ("fresh", "parallel", "reuse", "series", "dedicated"),
)
ORDER = (tuple((0, "scheduled_" + name, (53601 + 2*i, 53602 + 2*i)) for i, name in enumerate(_SCHEDULE))
         + ((0, "probe_cpu", (53617,)),)
         + tuple((i, arm, (53616 + 2*i, 53617 + 2*i))
                 for i, arms in enumerate(_ORDERS + tuple(order[::-1] for order in _ORDERS), 1)
                 for arm in arms))
