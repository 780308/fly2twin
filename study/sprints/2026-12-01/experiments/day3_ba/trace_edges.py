#!/usr/bin/env python3
"""Trace verified two-view features into final sparse tracks at E03 discontinuities."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pycolmap as pc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "E03_frontend"))
from analyze import rotation_angle  # noqa: E402
from run import sha, write  # noqa: E402


BOUNDARIES = (69, 109, 226)
ROUTES = ("global", "incremental")


def open_images(model):
    return {model.image(i).name: model.image(i) for i in model.reg_image_ids()}


def final_tracks(match, kp1, kp2, image1, image2):
    source, target = image1.points2D, image2.points2D
    if len(source) != len(kp1) or len(target) != len(kp2):
        raise ValueError("native 2D point array length differs from original DB feature count")
    count = {"same_final_track": 0, "different_final_tracks": 0, "only_one_endpoint_tracked": 0, "neither_tracked": 0}
    for i, j in match:
        a, b = source[int(i)], target[int(j)]
        if not np.array_equal(a.xy, kp1[i, :2]) or not np.array_equal(b.xy, kp2[j, :2]):
            raise ValueError("feature pixel identity differs from final reconstruction")
        if a.has_point3D() and b.has_point3D():
            key = "same_final_track" if a.point3D_id == b.point3D_id else "different_final_tracks"
        elif a.has_point3D() or b.has_point3D():
            key = "only_one_endpoint_tracked"
        else:
            key = "neither_tracked"
        count[key] += 1
    if sum(count.values()) != len(match):
        raise ValueError("track categories do not cover all verified inliers")
    return count


def rel_rot(image1, image2):
    a = image1.cam_from_world().rotation.matrix()
    b = image2.cam_from_world().rotation.matrix()
    return b @ a.T


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("e03", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    e03, out = a.e03.resolve(), a.out.resolve()
    out.mkdir()
    original = e03 / "frozen.db"
    db_sha = sha(original)
    copy = out / "native_db_read_copy.db"
    shutil.copyfile(original, copy)
    db = pc.Database.open(copy)
    names = {image.name: image for image in db.read_all_images()}
    models = {route: pc.Reconstruction(e03 / route / "models/0") for route in ROUTES}
    lookup = {route: open_images(model) for route, model in models.items()}
    rows = []
    for edge in sorted({edge for jump in BOUNDARIES for edge in range(jump - 2, jump + 3)}):
        first, second = (names[f"{image:06d}.jpg"] for image in (edge, edge + 1))
        g = db.read_two_view_geometry(first.image_id, second.image_id)
        raw = db.read_matches(first.image_id, second.image_id)
        matches = np.array(g.inlier_matches, copy=True)
        k1, k2 = [db.read_keypoints(image.image_id) for image in (first, second)]
        c1, c2 = [db.read_camera(image.camera_id) for image in (first, second)]
        has_pose = g.cam2_from_cam1 is not None
        try:
            decomposed = pc.estimate_two_view_geometry_pose(c1, k1[:, :2].astype("f8"), c2, k2[:, :2].astype("f8"), g)
        except (ValueError, RuntimeError):
            decomposed = False
        pair_r = g.cam2_from_cam1.rotation.matrix() if decomposed and g.cam2_from_cam1 is not None else None
        for route in ROUTES:
            i, j = lookup[route][first.name], lookup[route][second.name]
            c = final_tracks(matches, k1, k2, i, j)
            final_rot = rel_rot(i, j)
            rows.append({"route": route, "from_frame": edge, "to_frame": edge + 1,
                         "pre_registered_jump": edge in BOUNDARIES,
                         "db_image_id_first": first.image_id, "db_image_id_second": second.image_id,
                         "db_raw_matches": len(raw), "db_verified_inliers": len(matches),
                         "db_geometry_configuration": pc.TwoViewGeometryConfiguration(g.config).name,
                         "db_has_stored_relative_pose": has_pose, "independent_pair_decomposition_succeeded": bool(decomposed),
                         "independent_pair_rotation_deg": float(rotation_angle(pair_r)) if pair_r is not None else "",
                         "final_full_so3_deg": float(rotation_angle(final_rot)),
                         "independent_pair_to_final_so3_deg": float(rotation_angle(pair_r.T @ final_rot))
                         if pair_r is not None else "", **c})
    db.close()
    if sha(original) != db_sha:
        raise ValueError("E03 frozen database changed")
    with (out / "edge_tracks.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(out / "trace.json", {"source": str(original), "frozen_db_sha256": db_sha,
                               "script_sha256": sha(Path(__file__)), "rows": len(rows),
                               "registered_jump_rows": [row for row in rows if row["pre_registered_jump"]],
                               "boundary": "final track membership and isolated pair decomposition; native stage decisions not exposed"})


if __name__ == "__main__":
    main()
