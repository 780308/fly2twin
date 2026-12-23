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
    testing = commands.add_parser("evaluate", help="Evaluate frozen paths against the map and composed scene")
    testing.add_argument("--run", type=Path, required=True)
    testing.add_argument("--out", type=Path, required=True)
    testing.add_argument("--split", choices=("dev", "confirm"), required=True)
    testing.add_argument("--stage", type=Path, help="Override the run's A scene")
    testing.add_argument("--external", type=Path, help="External NavMesh per-query evidence")
    testing.add_argument("--reference-evidence", type=Path, help="Independent per-query evidence, without reading GT")
    testing.add_argument("--normal-route", type=Path, help="Optional exploratory normal route, outside metrics")
    independent = commands.add_parser("reference", help="Evaluate ICL queries in a separate GT-only process")
    independent.add_argument("--queries", type=Path, required=True)
    independent.add_argument("--obj", type=Path, required=True)
    independent.add_argument("--transform", type=Path, required=True)
    independent.add_argument("--obj-basis", type=Path, help="Published OBJ-to-trajectory-frame convention")
    independent.add_argument("--calibration-run", type=Path, required=True)
    independent.add_argument("--out", type=Path, required=True)
    independent.add_argument("--split", choices=("dev", "confirm"), required=True)
    visualization = commands.add_parser("plot", help="Plot selected evaluated cases in world coordinates")
    visualization.add_argument("--run", type=Path, required=True)
    visualization.add_argument("--evidence", type=Path, required=True)
    visualization.add_argument("--out", type=Path, required=True)
    visualization.add_argument("--case", action="append", required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.run, args.map)
    if args.command == "evaluate":
        from .evaluate import evaluate

        evaluate(args.run, args.out, args.split, args.stage, args.external, args.reference_evidence, args.normal_route)
    if args.command == "reference":
        from .reference import reference

        if not reference(args.queries, args.obj, args.transform, args.calibration_run, args.out, args.split, args.obj_basis):
            raise SystemExit(2)
    if args.command == "plot":
        from .plot import plot

        plot(args.run, args.evidence, args.out, args.case)


if __name__ == "__main__":
    main()
