"""Run the single-variable D40 Truck fusion controls through the production CLI."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "E01_pipeline"))
from run import SPRINT, sha, stage, write


CASES = {
    "baseline": ("depth-16-12-4", ()),
    "voxel-003": ("depth-16-12-4", ("--voxel-size", ".03")),
    "support-3": ("depth-16-12-4", ("--min-support", "3")),
    "agreement-0015": ("depth-16-12-4", ("--support-log-ratio", ".015")),
    "confidence-q25": ("depth-16-12-4", ("--confidence-quantile", ".25")),
    "revisit": ("depth-16-12-4", ("--revisit",)),
    "trajectory": ("depth-16-12-4", ("--scale-mode", "trajectory")),
    "overlap-16-8-8": ("depth-16-8-8", ()),
    "probe-40-30-10": ("depth-40-30-10", ()),
}


def main(depth, out):
    out.mkdir(exist_ok=True)
    (out / "evidence").mkdir(exist_ok=True)
    fingerprint = out / "run_identity.json"
    if not fingerprint.exists():
        write(fingerprint, dict(prepared=str(depth / "prepared"),
                                source_sha256={p: sha(Path(p)) for p in ("scripts/truck/depth_fuse.py", "recon_core/fusion.py", "recon_core/scale.py", "recon_core/revisit.py")},
                                cases={name: dict(depth=cache, flags=flags) for name, (cache, flags) in CASES.items()}))
    for name, (cache, flags) in CASES.items():
        stage(out, name, [sys.executable, "-u", "scripts/truck/depth_fuse.py", "--input", depth / "prepared",
                          "--depth", depth / cache, "--output", out / name, "--study-diagnostics", *flags])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("depth", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    depth, out = args.depth.resolve(strict=True), args.out.resolve()
    if out.parent != SPRINT or not out.name.startswith("d5_fusion"):
        p.error(f"Use a d5_fusion* directory in {SPRINT}")
    main(depth, out)
