#!/usr/bin/env python3
"""Stop the native rotation solver at spanning-tree initialization and at L1."""

import argparse
from pathlib import Path
import shutil

import numpy as np
import pycolmap as pc

from trace import ANOMALIES, FROZEN_SHA, capture_rotation, csv_file, make_graph, mapping_options, sha, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e03", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir()
    original = args.e03 / "frozen.db"
    if sha(original) != FROZEN_SHA:
        raise ValueError("Frozen database identity differs")
    copy = args.out / "input_copy.db"
    shutil.copyfile(original, copy)
    db = pc.Database.open(copy)
    cache_options = pc.DatabaseCacheOptions(min_num_matches=15, ignore_watermarks=False)
    cache = pc.DatabaseCache.create(db, cache_options)
    options = mapping_options(args.images, False).mapper.get_rotation_averaging()
    original_iterations = options.max_num_l1_iterations, options.max_num_irls_iterations
    # Record the solved rotations before the independent post-solve edge filter.
    options.max_rotation_error_deg = 0
    stages = {}
    for name, limits in (("spanning_tree", (0, 0)), ("after_l1", (original_iterations[0], 0)),
                         ("after_irls", original_iterations)):
        options.max_num_l1_iterations, options.max_num_irls_iterations = limits
        reconstruction = pc.Reconstruction()
        reconstruction.load(cache)
        graph, input_pairs = make_graph(cache)
        if not pc.run_rotation_averaging(options, graph, reconstruction, cache.pose_priors):
            raise RuntimeError(f"Rotation initialization trace failed at {name}")
        stages[name] = capture_rotation(name, reconstruction, graph, input_pairs)
    write(args.out / "solver_prefixes.json", {"inputs": input_pairs, "stages": stages})
    model = pc.Reconstruction(args.e03 / "incremental/models/0")
    selected = []
    global_rows = []
    for pair, data in sorted(input_pairs.items()):
        a, b = [model.image(i) for i in pc.pair_id_to_image_pair(pair)]
        frames = sorted(int(Path(im.name).stem) for im in (a, b))
        d_rotation = b.cam_from_world().rotation * a.cam_from_world().rotation.inverse()
        pair_rotation = pc.Rotation3d(data["pair_cam2_from_cam1"]["quat_xyzw"])
        row = {"pair_id": pair, "from_frame": frames[0], "to_frame": frames[1], "config": data["config"],
               "inliers": data["cached_inliers"], "pair_to_D_deg": float(np.degrees(pair_rotation.angle_to(d_rotation)))}
        for stage, snapshot in stages.items():
            traced = snapshot["pairs"][pair]
            quat = traced["relative_quat_xyzw"]
            rotation = pc.Rotation3d(quat) if quat is not None else None
            row[f"{stage}_rotation_deg"] = float(np.degrees(rotation.angle())) if rotation is not None else None
            row[f"{stage}_to_pair_deg"] = traced["pair_residual_deg"]
            row[f"{stage}_to_D_deg"] = float(np.degrees(rotation.angle_to(d_rotation))) if rotation is not None else None
        global_rows.append(row)
        if frames[0] in ANOMALIES and frames[1] == frames[0] + 1:
            selected.append(row)
    csv_file(args.out / "three_rotations.csv", selected)
    csv_file(args.out / "all_graph_rotations.csv", global_rows)
    db.close()
    if sha(original) != FROZEN_SHA:
        raise RuntimeError("Frozen database changed")


if __name__ == "__main__":
    main()
