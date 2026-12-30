"""Predeclared Qwen placement controls, independent of the training runtime."""
from benchmarks.scheduling_retention import MAX_AGE_SECONDS

PROTOCOL = "qwen-payback-v1"
WORKERS = 6
HORIZONS = (1, 2, 5, 10, 20, 50)
_BEFORE = tuple((index, arm, seeds) for index, seeds, arms in (
    (1, (53518, 53519), ("fresh", "parallel", "series")),
    (2, (53520, 53521), ("series", "fresh", "parallel")),
) for arm in arms)
_COLLECTION = (
    ("cpu", (53501,)), ("fresh", (53502, 53503)), ("series", (53504, 53505)),
    ("fresh", (53506, 53507)), ("series", (53508, 53509)), ("parallel", (53510, 53511)),
    ("series", (53512, 53513)), ("parallel", (53514, 53515)), ("parallel", (53516, 53517)),
)
ORDER = (_BEFORE + tuple((0, "collect_" + arm, seeds) for arm, seeds in _COLLECTION)
         + ((1, "recent", (53518, 53519)), (2, "recent", (53520, 53521))) + _BEFORE[::-1])
