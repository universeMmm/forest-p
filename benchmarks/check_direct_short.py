"""Verify the independent 128-step five-way comparison without a training device."""
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks import check_direct_reuse as comparison


def replay(data):
    return comparison.replay(data, short=True)


if __name__ == "__main__":
    comparison.main(short=True)
