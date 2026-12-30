"""Four released low-view queries on one existing server asset. No training or search."""
import argparse
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys

from scripts.phase12.runtime import REPO, files, read, sha
from scripts.phase17.paths import E, R, WORK, NEW, inputs


SAMPLE = ("new0_00", "new1_08", "new2_03", "new3_06")


def prepare(source, destination, blur):
    import cv2

    destination.mkdir()
    for q in SAMPLE:
        original = source / (q + "_h018.png")
        target = destination / original.name
        if not blur:
            shutil.copyfile(original, target)
        else:
            im = cv2.imread(str(original), cv2.IMREAD_UNCHANGED)
            if im is None or im.dtype.name != "uint8" or im.shape != (480, 640, 3):
                raise ValueError(f"{original.name}: expected 640x480 RGB8")
            if not cv2.imwrite(str(target), cv2.GaussianBlur(im, (0, 0), blur)):
                raise OSError(target)


def evaluate(root, batch, query):
    # Ground truth is never mounted inside the deploy worker.
    receipt = read(root.with_suffix(".launch.json"))
    if (receipt["status"] != "complete" or receipt["exit"] != 0
            or receipt["products"] != files(root)
            or read(root / "blind.json")["poses"] != sha(root / "poses.json")):
        raise ValueError("Missing or changed blind products")
    poses = read(root / "poses.json")
    manifest = read(root / "pool/receipt.json")["queries"]
    if set(poses) != {q + "_h018" for q in SAMPLE} or manifest != {
            q: sha(query / (q + ".png")) for q in poses}:
        raise ValueError("Query ID or RGB drift")
    from scripts.phase17.portable import measure

    with gzip.open(E / "truth" / (batch + ".json.gz"), "rt") as stream:
        gt = json.load(stream)["gt"]
    return {q: dict(status=r["status"], ref=r["final"], reason=r["reason"],
                    gate_passed=r["gate_passed"],
                    metrics=measure(r["pose"], gt[q]) if r["return_allowed"] else None)
            for q, r in poses.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", choices=NEW, default="room17")
    parser.add_argument("--tool", choices=["X", "SIFT"], default="X")
    parser.add_argument("--blur", type=float, choices=[0, 1.5, 4], default=0)
    parser.add_argument("--out", type=Path, required=True, help="New directory outside the checkout")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(REPO) or out.is_relative_to(R):
        parser.error("Use a new directory outside the checkout and historical Phase XVII data")
    data = inputs(args.batch)
    out.mkdir(parents=True, exist_ok=False)
    query, runs = out / "query", out / "runs"
    prepare(data.pop("query") / "rgb", query, args.blur)
    runs.mkdir()
    # Preserve the existing GPU lock and the server's original path checks.
    lock = WORK / ".phase12-gpu0.lock"
    cmd = ["bwrap", "--ro-bind", "/", "/", "--dev-bind", "/dev", "/dev", "--proc", "/proc",
           "--bind", str(runs), str(R / "deploy")]
    if args.tool == "X":
        cmd.extend(["--bind", str(lock), str(lock)])
    cmd.extend(["--", sys.executable, "-B", "-m", "scripts.phase17.deploy",
                "--run", "sample", "--tool", args.tool, "--query", str(query)])
    for key, path in data.items():
        cmd.extend(["--" + key, str(path)])
    subprocess.run(cmd, cwd=REPO, check=True)
    result = evaluate(runs / "sample", args.batch, query)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
