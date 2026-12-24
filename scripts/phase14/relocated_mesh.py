"""Check a copy with the original absent. Provide a transient legacy dataset path on private tmpfs."""
import argparse
import os
from pathlib import Path

import cv2

from scripts.phase12.runtime import read, sha, write
from .package import reopen


def check(model, raw, package, rig, original, out):
    # The historical verifier compares dataset_root.resolve() and raw before any texture reads.
    # Never write into the old filesystem, edit a survey or relax its digest checks.
    root = next(s for s in Path("/proc/self/mountinfo").read_text().splitlines() if s.split()[4]=="/")
    old = Path(read(model/"survey/survey.json")["dataset_root"])
    ancestor = next(p for p in original.parents if p.exists())
    if (not original.is_absolute() or ".." in original.parts or original.name!=raw.parents[1].name
            or old != original/"inputs"/raw.name or os.path.lexists(original)
            or ancestor.stat().st_dev!=Path("/").stat().st_dev or " - tmpfs " not in root
            or not Path("/tmp/read.trace").is_file()):
        raise ValueError("Requires a private temporary root with the entire original absent")
    index = model/"survey/raw_inputs.sha256"
    spec = read(model/"survey/protocol.json")
    if (sha(index)!=spec["raw_manifest_sha256"] or
            sha(raw/"manifest.json")!=read(model/"audit.json")["input_sha256"]):
        raise ValueError("Unauthenticated relocated survey")
    names = set()
    for line in index.read_text().splitlines():
        digest,name = line.split("  ",1)
        path = raw/name
        if (name in names or path.resolve(strict=True).parent not in (raw/"rgb",raw/"depth")
                or sha(path)!=digest):
            raise ValueError("Unexpected relocated RGB-D")
        names.add(name)
    if len(names)!=724:
        raise ValueError("Missing paired sensor data")
    old.parent.mkdir(parents=True)
    old.symlink_to(raw, target_is_directory=True)
    if old.resolve(strict=True)!=raw:
        raise ValueError("Dataset alias did not resolve to this copy")
    reopen(model,raw,package,rig,out)
    write(out/"mount.json",dict(original_absent=True,ephemeral_root="tmpfs",recorded=str(old),
          resolves_to=str(old.resolve(strict=True)),verified_files=len(names),raw_index_sha256=sha(index)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("model","raw","package","rig","original","out"):
        cli.add_argument(k,type=Path)
    cv2.setNumThreads(1)
    check(**vars(cli.parse_args()))
