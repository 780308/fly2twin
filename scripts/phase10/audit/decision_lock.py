"""Record the selected model and Isaac representation before reading any blind pixels."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from .recompute_views import LOCKED_FILES, REPO, lpips_weight_files, read_json, require_hash, sha256
from ..training.inputs import R0


def model_entry(asset, backend):
    asset = asset.resolve(strict=True)
    if asset.name != "gaussians.ply":
        raise ValueError(f"Expected the complete exported gaussians.ply: {asset}")
    identity_path = asset.parent.parent / "identity.json"
    identity = read_json(identity_path)
    for filename in ("gaussians.ply", "cloud.ply", "scene.json", "cameras.npz"):
        require_hash(asset.parent / filename, identity["export_sha256"][filename])
    scene = read_json(asset.parent / "scene.json")
    model = scene["preferred_model"]
    if (model["path"] != asset.name or model["sh_degree"] != 3 or model["full_sh"] is not True
            or scene["world_up"] != [0, 0, 1] or scene["units"] != "meters"
            or scene["world_from_normalized"] != {"center": [0., 0., 0.], "meters_per_unit": 1.}):
        raise ValueError(f"Model is missing the full metric SH3 export contract: {asset}")
    return dict(asset=str(asset), sha256=identity["export_sha256"][asset.name], kind="gaussian_ply",
                backend=backend, identity_sha256=sha256(identity_path))


def build(audit, best_label, best_asset, representation, evidence, backend):
    if best_label in {"", "R0"} or not representation.strip():
        raise ValueError("Specify a distinct selected model label and the decided Isaac representation.")
    split = audit / "split.json"
    protocol = read_json(split)
    for name in ("blind/frames.csv", "blind/survey.npz"):
        require_hash(audit / name, protocol["frozen_output_sha256"][name])
    require_hash(audit / "diagnostics.json", protocol["diagnostics_sha256"])
    models = {"R0": model_entry(R0 / "gaussians.ply", backend), best_label: model_entry(best_asset, backend)}
    baseline = read_json(audit.parent / "training/references/R0/render_receipt.json")
    if models["R0"]["sha256"] != baseline["reopened_sha256"]["gaussians.ply"]:
        raise ValueError("The current R0 export differs from the formal development baseline.")
    if models["R0"]["sha256"] == models[best_label]["sha256"]:
        raise ValueError("The selected model duplicates R0.")
    implementation = {relative: sha256(REPO / relative) for relative in LOCKED_FILES}
    return dict(schema_version=1, locked_at_utc=datetime.now(timezone.utc).isoformat(),
                selected_model=best_label, representation=representation, models=models,
                split_sha256=sha256(split), decision_evidence_sha256={str(path): sha256(path) for path in evidence},
                implementation_sha256=implementation,
                lpips_weight_sha256={path.name: sha256(path) for path in lpips_weight_files()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--best", nargs=2, required=True, metavar=("LABEL", "PLY"))
    parser.add_argument("--representation", required=True)
    parser.add_argument("--evidence", type=Path, action="append", required=True,
                        help="C4 development or representation decision file; repeat to bind multiple files")
    parser.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Decision lock already exists: {args.output}")
    label, asset = args.best
    decision = build(args.audit.resolve(), label, Path(asset), args.representation,
                     [path.resolve(strict=True) for path in args.evidence], args.backend)
    with args.output.open("x") as handle:
        json.dump(decision, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print(f"{args.output.resolve()}  {sha256(args.output)}")


if __name__ == "__main__":
    main()
