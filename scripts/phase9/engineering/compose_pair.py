"""Reuse the engineering physics package in the native full-SH3 visual stage."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def digest(p):
    with p.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def main(a):
    a.t2.mkdir(parents=True,exist_ok=False)
    for path in a.t0.iterdir():
        if path.is_file():
            shutil.copy2(path,a.t2/path.name)
    for name in ("gaussian_visual.usdc","tum_gaussian_patrol.usda"):
        shutil.copy2(a.source/name,a.t2/name)
    package=a.t2/"package_receipt.json"
    receipt=json.loads(package.read_text())
    receipt["stage"]=str((a.t2/"tum_gaussian_patrol.usda").resolve())
    receipt["visual_source"]=str(a.source.resolve())
    receipt["sha256"]={p.name:digest(p) for p in sorted(a.t2.iterdir()) if p.is_file() and p!=package}
    receipt["physics_common_files"]=["costmap.npz","measured_collision.usdc","dynamic_scene.usdc",
                                     "burger_dynamics.usda","replay.json","model.json","route.json"]
    assert all(digest(a.t0/n)==digest(a.t2/n) for n in receipt["physics_common_files"])
    package.write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("t0","source","t2"):
        p.add_argument(k,type=Path)
    main(p.parse_args())
