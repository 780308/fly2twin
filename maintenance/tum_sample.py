# SPDX-License-Identifier: Apache-2.0
"""Create a CPU example from 34 original Freiburg1 Room frames and the existing survey."""
import argparse
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT.parent / "fly2twin_work/phase2_20261201/m6_public_rgbd_01"
SURVEY = {
    "frames.csv": "0fe12993a31a40a589849024e4ad4d244c8e206a9c1602f4921517657ceea701",
    "survey.npz": "a82582a9032de8676b5d3d8b97a7203ef5fb3150d88104f5000dab6ce08969ef",
}
RASTERS = "d451984daae7a626f85ec6f7a538954900b7a7cecc35316d5e028be654a2780a"


def inputs(dataset, survey):
    """This example is deliberately pinned. Other scenes use the generic v1 adapter."""
    for name, digest in SURVEY.items():
        if hashlib.sha256((survey / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Expected the archived Freiburg1 Room survey at {survey / name}")
    with (survey / "frames.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))[:34]
    with np.load(survey / "survey.npz", allow_pickle=False) as archive:
        K, rgb, depth = (archive[k] for k in ("K", "rgb_c2w", "depth_c2w"))
    frames = []
    split = {f"{k}_{n}": [] for k in ("train", "test") for n in ("indices", "frame_ids")}
    digest = hashlib.sha256()
    for position, row in enumerate(rows):
        ident = int(row["frame_id"])
        train = row["training"] == "True"
        group = "train" if train else "test"
        split[group + "_indices"].append(position)
        split[group + "_frame_ids"].append(ident)
        # Do not open or include test depth files in this reconstruction.
        for key in (("rgb", "depth") if train else ("rgb",)):
            digest.update(hashlib.sha256((dataset / row[key]).read_bytes()).digest())
        frame = dict(frame_id=ident, timestamp_ns=int(Decimal(row["rgb_s"]) * 10**9),
                     path=str(dataset / row["rgb"]), pose=rgb[ident].tolist())
        if train:
            frame.update(depth_path=str(dataset / row["depth"]), depth_pose=depth[ident].tolist(),
                         depth_timestamp_ns=int(Decimal(row["depth_s"]) * 10**9))
        frames.append(frame)
    if digest.hexdigest() != RASTERS:
        raise ValueError("Input RGB or training depth changed. Restore the source PNGs for this sample.")
    # Retain the survey's registered pinhole approximation and floor-aligned axes.
    manifest = dict(schema_version=1, resolution=[640, 480], world_up=[0, 0, 1], K=K.tolist(),
                    frames=frames,
                    calibration=dict(camera_axes="opencv", distortion="none", pixel_centers="integer",
                                     pose_direction="c2w", pose_units="m", world_frame="TUM floor-aligned mocap",
                                     scale_source="TUM motion capture and Kinect factory depth units"),
                    depth=dict(unit="encoded", scale_to_m=.0002, convention="optical_z",
                               registered_to_rgb=True, max_time_delta_ns=25_000_000))
    return manifest, split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=EXAMPLE / "input/rgbd_dataset_freiburg1_room")
    parser.add_argument("--survey", type=Path, default=EXAMPLE / "survey")
    parser.add_argument("--out", required=True, type=Path, help="New example directory outside the source tree")
    args = parser.parse_args()
    dataset, survey, out = (path.expanduser().resolve() for path in (args.dataset, args.survey, args.out))
    if any(out.is_relative_to(p) for p in (ROOT, EXAMPLE, dataset, survey)):
        parser.error("Choose a new directory outside the checkout and original inputs")
    try:
        manifest, split = inputs(dataset, survey)
        settings = yaml.safe_load((ROOT / "configs/registered_rgbd.yaml").read_text())
        settings.update(output="results", selection="split.json")
        settings["depth"]["resolution"] = [320, 240]
        out.mkdir(parents=True, exist_ok=False)
        for name, data in [("frames.json", manifest), ("split.json", split)]:
            (out / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        (out / "recon.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(out / "recon.yaml")


if __name__ == "__main__":
    main()
