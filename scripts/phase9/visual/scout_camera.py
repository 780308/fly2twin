"""Choose surveyed cameras that can see the live TUM route at sensor-native framing."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import open3d as o3d

from recon.io.common import dump
from scripts.phase9.visual.input_data import Survey


def run(survey_path, trajectory, output, config, allow_cuts):
    survey = Survey(survey_path, config)
    with trajectory.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["phase"] == "drive"]
    positions = np.array([[float(row[key]) for key in ("x_m", "y_m", "z_m")] for row in rows])
    selected = np.linspace(0, len(positions) - 1, 41).astype(int)
    positions = positions[selected]
    aim = positions + [0., 0., .09]
    reference = o3d.io.read_triangle_mesh(str(survey_path / "registered_rgbd_tsdf.ply"))
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(reference))
    records = []
    for index, camera in enumerate(survey.rgb_poses):
        eye = camera[:3, 3]
        rays = aim - eye
        optical = rays @ camera[:3, :3]
        uvw = optical @ survey.K.T
        uv = uvw[:, :2] / uvw[:, 2:3]
        distance = np.linalg.norm(rays, axis=1)
        radius_px = 525*.138 / np.maximum(optical[:, 2], .005)
        framed = (optical[:, 2] > .15) & (uv[:, 0] - radius_px > 22) & (uv[:, 1] - radius_px > 18)
        framed &= (uv[:, 0] + radius_px < 618) & (uv[:, 1] + radius_px < 462)
        ray_data = np.c_[np.broadcast_to(eye, rays.shape), rays].astype("f4")
        hit = scene.cast_rays(o3d.core.Tensor(ray_data), nthreads=2)["t_hit"].numpy()
        line_clear = hit >= 1 - .03 / np.maximum(distance, .005)
        visible = framed & line_clear
        if visible.any():
            ranges = np.percentile(2 * radius_px[visible], [10, 50, 90])
        else:
            ranges = [0., 0., 0.]
        records.append({
            "survey_frame": index, "role": "holdout" if index in survey.holdout_set else "train",
            "visible": int(visible.sum()), "inside_border": int(framed.sum()),
            "pixel_diameter_p10_p50_p90": list(ranges),
            "pose_camera_to_world_optical": camera.tolist(),
            "by_route_sample": visible.tolist(),
        })
    records.sort(key=lambda row: (-row["visible"], -row["inside_border"], -row["pixel_diameter_p10_p50_p90"][0], row["survey_frame"]))
    output.mkdir(parents=True)
    dump(output / "camera_candidates.json", {
        "reference": "Phase VIII TSDF occlusion of robot centre + 9 cm from 41 real PhysX driving samples",
        "intrinsic": survey.K.tolist(), "capture_resolution": [640, 480], "camera_count": len(records),
        "sample_count": len(positions), "sample_ticks": [int(rows[idx]["tick"]) for idx in selected], "ranked": records[:30]})
    def camera_file(entry):
        return dict(entry, capture_resolution=[640, 480], intrinsic=survey.K.tolist(),
                    focal_mm_at_36mm_aperture=float(36 * survey.K[0, 0] / 640), film_rate_hz=24)

    best = records[0]
    if best["visible"] == len(positions):
        dump(output / "selected_camera.json", camera_file(best))
        return
    if not allow_cuts:
        raise RuntimeError("No single surveyed view covers every robot route sample")
    candidates = []
    for first in records:
        prefix = np.logical_and.accumulate(first["by_route_sample"])
        if not prefix[0]:
            continue
        for second in records:
            suffix = np.logical_and.accumulate(second["by_route_sample"][::-1])[::-1]
            overlap = np.flatnonzero(prefix & suffix)
            if len(overlap) >= 2:
                score = (len(overlap), min(first["pixel_diameter_p10_p50_p90"][0], second["pixel_diameter_p10_p50_p90"][0]))
                candidates.append((score, first, second, int(overlap[len(overlap) // 2])))
    if not candidates:
        raise RuntimeError("Two surveyed cameras cannot cover the route continuously")
    _, first, second, cut = max(candidates, key=lambda value: value[0])
    shots = [{"first_tick": 0, **camera_file(first)},
             {"first_tick": int(rows[selected[cut]]["tick"]), **camera_file(second)}]
    for shot in shots:
        dump(output / f"camera_{shot['survey_frame']:03d}.json", shot)
    dump(output / "shot_sequence.json", {"shots": shots, "common_route_samples": len(positions)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("survey", type=Path)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--allow-cuts", action="store_true")
    args = parser.parse_args()
    run(args.survey, args.trajectory, args.output, json.loads(args.config.read_text()), args.allow_cuts)
