"""Prepare forest-p imports without initializing PyTorch in the parent."""
from pathlib import Path
from runpy import run_path


def main(argv=None):
    # Both wheel entry points use the same script as the source distribution.
    # A normal import of forest_p.prepare_imports would run the package's
    # optimizer registration in this process before the isolated child starts.
    script = Path(__file__).resolve().parent / "forest_p" / "prepare_imports.py"
    return run_path(str(script))["main"](argv)


if __name__ == "__main__":
    main()
