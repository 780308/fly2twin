"""Freeze and evaluate Phase XIII static path queries."""

import argparse
from pathlib import Path

from .freeze import freeze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sampling = commands.add_parser("freeze", help="Freeze queries from the construction map only")
    sampling.add_argument("--run", type=Path, required=True)
    sampling.add_argument("--map", type=Path, help="Override the run's observed free map")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.run, args.map)


if __name__ == "__main__":
    main()
