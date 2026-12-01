"""Build E01's loopback viewer root from an allowlist of display files."""

import os
from pathlib import Path
import shutil
import sys

from run import REPO


ASSETS = (
    "index.html", "evaluation/ply/8-pair.jpg", "evaluation/ply/16-pair.jpg",
    "evaluation/ply/views.csv", "evaluation/ply/reload.json", "export/scene.json",
    "export/cloud.ply", "export/gaussians.ply", "export/cameras.npz",
    "geometry/depth-fusion.png", "geometry/scale.json", "teaching/01-input.jpg",
    "teaching/02-cameras.jpg", "teaching/05-training.jpg", "teaching/pixel-trace.jpg",
    "teaching/pixel-trace.json", "teaching/checks.json", "video/walkthrough.mp4",
    "video/diagnostic.jpg",
)


def main(run):
    target = run / "showcase"
    target.mkdir()
    for asset in ASSETS:
        src = run / asset
        if not src.is_file():
            raise FileNotFoundError(src)
        dst = target / asset
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(os.path.relpath(src, dst.parent))
    viewer = target / "viewer"
    viewer.mkdir()
    shutil.copy2(REPO / "viewer/index.html", viewer / "index.html")
    for directory in ("src", "vendor"):
        shutil.copytree(REPO / "viewer" / directory, viewer / directory)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(strict=True))
