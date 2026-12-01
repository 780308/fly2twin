"""Prepare frozen D40 inputs, verify the baseline depth reuse, or run bounded probes."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from recon.depth.backends import plan_windows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "E01_pipeline"))
from run import REPO, SPRINT, VGGT, WEIGHTS, WORK, read, sha, stage, write


D = WORK / "data/prepared/D"
D_DEPTH = WORK / "truck/D/depth/vggt-1b"
DEV = [8, 16, 24, 32, 40]
TRAIN = [i for i in range(1, 46) if i not in DEV]


def prepare(run):
    run.mkdir()
    (run / "evidence").mkdir()
    p = run / "prepared"
    p.mkdir()
    selection = read(D / "selection.json")
    assert selection["train_frame_ids"][:40] == TRAIN
    assert [i for i in selection["holdout_frame_ids"] if i <= 45] == DEV
    ids = sorted(TRAIN + DEV)
    manifest = read(D / "manifest.json")
    rows = [r for r in manifest["frames"] if r["frame_id"] in ids]
    for row in rows:
        row["path"] = str((D / row["path"]).resolve(strict=True))
    assert [r["frame_id"] for r in rows] == ids
    write(p / "manifest.json", dict(manifest, frames=rows))
    write(p / "selection.json", dict(train_indices=[ids.index(f) for f in TRAIN], train_frame_ids=TRAIN,
          test_indices=[ids.index(f) for f in DEV], test_frame_ids=DEV, holdout_frame_ids=DEV,
          interpolation_frame_ids=[], purpose="first 40 frozen D training RGBs and the 5 in-range frozen development RGBs"))
    with np.load(D / "cameras.npz", allow_pickle=False) as cameras:
        keep = np.isin(cameras["frame_ids"], ids)
        arrays = {key: cameras[key][keep] for key in ("frame_ids", "K", "c2w", "source_c2w", "timestamp_ns")}
        arrays["resolution"] = cameras["resolution"]
        np.savez(p / "cameras.npz", **arrays)
    fingerprints = {str(r["frame_id"]): sha(Path(r["path"])) for r in rows}
    prep_identity = {file: sha(p / file) for file in ("manifest.json", "selection.json", "cameras.npz")}
    baseline = run / "depth-16-12-4"
    baseline.mkdir()
    original = read(D_DEPTH / "windows.json")
    plans = plan_windows(TRAIN, first=16, new=12, overlap=4)
    actual = original["windows"][:len(plans)]
    if actual != plans or len(actual) != 3:
        raise ValueError("Historic prefix is not identical to D40's 16/12/4 window plan")
    if any(original["image_sha256"][str(frame)] != fingerprints[str(frame)] for frame in TRAIN):
        raise ValueError("The baseline cache was inferred from different RGB inputs")
    for k in ("method", "source_commit", "weight_sha256", "weight_revision", "image_transform",
              "aggregator_precision", "head_precision", "camera_axes", "depth", "device", "head_chunk", "head_offload"):
        if k not in original:
            raise ValueError(f"Historic provenance lacks {k}")
    if original["resolution"] != [518, 294] or original["head_offload"] or original["head_chunk"] != 2:
        raise ValueError("Historical VGGT inference settings do not match the overlapping-arm probe")
    for plan in plans:
        name = plan["id"]
        dst = baseline / name
        dst.mkdir()
        src = (D_DEPTH / name / "prediction.npz").resolve(strict=True)
        evidence = read(src.parent / "report.json")
        if sha(src) != evidence["prediction_sha256"] or evidence["frame_ids"] != plan["idx"]:
            raise ValueError(f"Source prediction changed or uses a different frame list: {name}")
        (dst / "prediction.npz").symlink_to(src)
        write(dst / "report.json", dict(evidence, d40_source_prediction=str(src)))
    common = dict(original, input=str(p), input_identity=prep_identity,
                  image_sha256={str(f): fingerprints[str(f)] for f in TRAIN},
                  windows=plans, train_rgb_frame_ids=TRAIN, excluded_evaluation_frame_ids=DEV,
                  prediction_reused_from=str(D_DEPTH))
    write(baseline / "windows.json", common)
    write(run / "identity.json", dict(git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                                     source_prepared=str(D), source_full_camera_frames=251, train_ids=TRAIN, dev_ids=DEV,
                                     units="arbitrary D SfM work units", per_rgb_sha256=fingerprints,
                                     prepared_identity=prep_identity, source_read_only={
                                         str(path): sha(path) for path in (D / "manifest.json", D / "selection.json",
                                         D / "cameras.npz", D / "source_to_work.json", D_DEPTH / "windows.json")}))
    print(f"40 fixed training slots + 5 frozen dev, 3 byte-verified historical windows at {run}")


def new_probe(run, name, window, width, extra=()):
    first, new, overlap = window
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO), str(VGGT.parent / "python"),
                                                     os.environ.get("PYTHONPATH", "")]))
    stage(run, name, [sys.executable, "-u", "scripts/truck/depth_vggt.py", "--input", run / "prepared",
                     "--output", run / name, "--source", VGGT, "--weights", WEIGHTS, "--width", width,
                     "--first", first, "--new", new, "--overlap", overlap, "--precision", "bf16",
                     "--head-chunk", 2, *extra], gpu=True, env=env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("action", choices=["prepare", "overlap", "forty"])
    a = parser.parse_args()
    run = a.run.resolve()
    if run.parent != SPRINT or not run.name.startswith("d4"):
        parser.error(f"Choose a d4* output below {SPRINT}")
    if a.action == "prepare":
        prepare(run)
    elif a.action == "overlap":
        new_probe(run, "depth-16-8-8", (16, 8, 8), 518)
    else:
        new_probe(run, "depth-40-30-10", (40, 30, 10), 392, ("--offload", "--stop-after", 1))
