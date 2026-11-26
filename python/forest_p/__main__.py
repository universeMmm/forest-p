"""Display forest-p's environment inventory."""

import argparse
import json

import forest_p


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(forest_p.environment, indent=2))


if __name__ == "__main__":
    main()
