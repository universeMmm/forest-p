"""Run dev52 Qwen LoRA on two Macs, optionally taking over after a confirmed SSH failure."""
import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.qwen_ssh_session import ObservationPending, execute
from examples.qwen_recover import configure, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    settings(parser)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--resume", action="store_true", help="Start at the latest valid commit")
    parser.add_argument("--single", action="store_true", help="Explicitly resume on the original root alone")
    parser.add_argument("--takeover-on-disconnect", action="store_true",
                        help="Allow one local restart after confirming both training groups exited")
    parser.add_argument("--observer-socket", type=Path,
                        help="Independent SSH master for automatic takeover. After an unconfirmed exit, "
                             "provide a live connection to the original helper even with --resume --single.")
    args = parser.parse_args()
    configure(args)
    try:
        result = execute(args)
    except ObservationPending as exc:
        print(json.dumps(dict(status="observation_pending", reason=str(exc))), file=sys.stderr)
        raise SystemExit(3) from None
    print(json.dumps(result))


if __name__ == "__main__":
    main()
