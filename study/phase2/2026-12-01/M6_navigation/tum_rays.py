"""Create camera-origin, finite metric ray segments from the training RGB-D views."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from tum_rgbd import projective_samples, read_depth


def run(survey, out):
    out.mkdir(exist_ok=False, parents=True)
    report = json.loads((survey / "survey.json").read_text())
    if report["metric_registration_gate"] != "PASS":
        raise RuntimeError("TUM held-out metric registration did not pass")
    root = Path(report["dataset_root"])
    with (survey / "frames.csv").open() as f:
        frames = list(csv.DictReader(f))
    data = np.load(survey / "survey.npz")
    rows = []
    for i in data["train"]:
        pose = data["depth_c2w"][i]
        rays = projective_samples(read_depth(root, frames[i]), pose, 5, i)
        rays = rays.astype("f4")
        rows.append((rays, np.repeat(pose[None, :3, 3], len(rays), axis=0).astype("f4"),
                     np.full(len(rays), i, dtype="u2")))
    endpoints, origins, frame_id = map(np.concatenate, zip(*rows))
    np.savez(out / "rays.npz", endpoints=endpoints, origins=origins, packet_index=frame_id,
             pose_xyz=data["depth_c2w"][:, :3, 3], T_world_from_mocap=data["T_world_from_mocap"])
    (out / "floor.json").write_text(json.dumps(report["floor"], indent=2) + "\n")
    print(json.dumps(dict(training_views=len(rows), valid_metric_rays=len(endpoints),
                          optical_depth_range_m=[.50, 6.0], pixel_stride=5), indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("survey", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.survey, args.out)
