"""E3 fixed path benchmark for independent H and M90 physical reconstructions."""

import argparse
import json
from pathlib import Path

from .common import ARMS, SPLITS


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    sub = command.add_subparsers(dest="action", required=True)
    build = sub.add_parser("build", help="Build an isolated map and collision layer for one group")
    build.add_argument("--arm", choices=(*ARMS, "fixture"), required=True)
    freeze = sub.add_parser("freeze", help="Freeze geometry without reference labels or new group assets")
    freeze.add_argument("--protocol-commit", required=True)
    predict = sub.add_parser("predict", help="Open one arm's asset in a fresh process and sweep the sealed paths")
    reference = sub.add_parser("reference", help="Use the calibrated OBJ to select and label paths independently")
    score = sub.add_parser("score", help="Join the independent output files and compute paired errors")
    witness = sub.add_parser("witness-reference", help="Verify a scored public regression obstacle with finite rays")
    witness.add_argument("--path-id", required=True)
    trace = sub.add_parser("trace-witness", help="Trace a released regression witness through one arm's assets")
    check = sub.add_parser("verify-table", help="Recompute archived path-table counts")
    check.add_argument("--paths", type=Path, required=True)
    check.add_argument("--summary", type=Path, required=True)
    for stage, paths in ((build, ("manifest", "survey")), (freeze, ("map", "legacy-paths", "protocol")),
                         (predict, ("asset", "paths")), (reference, ("candidates", "obj", "world", "basis", "calibration-run")),
                         (score, ("paths", "reference", "h", "m90")),
                         (witness, ("reference", "obj", "world", "basis")),
                         (trace, ("witness", "manifest", "tsdf", "asset"))):
        for path in (*paths, "out"):
            stage.add_argument("--" + path, type=Path, required=True)
    for stage in (reference, predict, score):
        stage.add_argument("--split", choices=SPLITS, required=True)
        stage.add_argument("--replay-root", type=Path, help="Separate physical root for an audited confirmation replay")
    return command


def main():
    args = parser().parse_args()
    if args.action == "verify-table":
        from .score import verify_table
        print(json.dumps(verify_table(args.paths, args.summary)))
        return
    if not args.worker:
        from .isolation import run
        authorization = None
        if getattr(args, "split", None) == "confirm":
            from .confirmation import authorize
            authorization = authorize(args)
        elif getattr(args, "replay_root", None) is not None:
            raise ValueError("--replay-root applies to confirmation")
        run(args, authorization=authorization)
        return
    if args.action == "build":
        from .assets import build
        build(args.manifest, args.survey, args.arm, args.out)
    elif args.action == "freeze":
        from .candidates import freeze
        freeze(args.map, args.legacy_paths, args.protocol, args.protocol_commit, args.out)
    elif args.action == "reference":
        from .adjudicate import adjudicate
        adjudicate(args.candidates, args.split, args.obj, args.world, args.basis, args.calibration_run, args.out)
    elif args.action == "predict":
        from .score import predict
        predict(args.asset, args.paths, args.split, args.out)
    elif args.action == "score":
        from .score import score
        score(args.paths, args.reference, args.h, args.m90, args.split, args.out)
    elif args.action == "witness-reference":
        from .witness import reference_points
        reference_points(args.reference, args.path_id, args.obj, args.world, args.basis, args.out)
    elif args.action == "trace-witness":
        from .witness import trace
        trace(args.witness, args.manifest, args.tsdf, args.asset, args.out)


if __name__ == "__main__":
    main()
