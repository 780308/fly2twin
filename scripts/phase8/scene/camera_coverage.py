"""Scout measured-only image coverage on the CPU. These are geometry diagnostics."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw


def heldout_floor(scene, survey):
    """Compare a local grid against Kinect measurements excluded before TSDF fusion."""
    with np.load(survey / "survey.npz") as frozen:
        poses, heldout, intrinsic = frozen["depth_c2w"], frozen["holdout"], frozen["K"]
    with (survey / "frames.csv").open() as stream:
        frames = list(csv.DictReader(stream))
    capture = survey.parent / "input/rgbd_dataset_freiburg1_room"
    grid = np.array([[x, y, 0.] for x in np.arange(1.04, 1.29, .025)
                     for y in np.arange(-1., -.67, .025)])
    measurements = []
    for idx in heldout:
        camera = poses[idx]
        inv = np.linalg.inv(camera)
        optical = grid @ inv[:3, :3].T + inv[:3, 3]
        pixel = optical @ intrinsic.T
        xy = np.rint(pixel[:, :2] / pixel[:, 2:3]).astype(int)
        in_frame = ((optical[:, 2] > .05) & (xy[:, 0] >= 4) & (xy[:, 0] < 636) &
                    (xy[:, 1] >= 4) & (xy[:, 1] < 476))
        if not in_frame.any():
            continue
        eye = np.tile(camera[:3, 3], (len(grid), 1))
        rays = o3d.core.Tensor(np.float32(np.c_[eye, grid-eye]))
        fraction = scene.cast_rays(rays, nthreads=2)["t_hit"].numpy()
        # Determine visibility from fused geometry, without consulting held-out depth.
        visible = in_frame & np.isfinite(fraction) & (abs((fraction-1)*optical[:, 2]) < .06)
        if not visible.any():
            continue
        depth = np.asarray(Image.open(capture / frames[idx]["depth"]), dtype=float) / 5000.
        projected = xy[visible]
        actual = depth[projected[:, 1], projected[:, 0]]
        measured = actual > 0
        plane = optical[visible, 2][measured]
        actual = actual[measured]
        mesh = fraction[visible][measured] * plane
        measurements.append({
            "held_out_frame_id": int(idx),
            "raw_depth_frame": frames[idx]["depth"],
            "in_fov": int(in_frame.sum()), "surface_visible": int(visible.sum()),
            "valid_measured_depth": int(measured.sum()),
            "measured_minus_plane_depth_p05_p50_p95_m":
                np.percentile(actual-plane, [5, 50, 95]).tolist() if len(plane) else None,
            "absolute_tsdf_to_measured_depth_p50_p95_m":
                np.percentile(abs(actual-mesh), [50, 95]).tolist() if len(plane) else None,
        })
    return {"frozen_heldout_frames":len(heldout), "grid_samples": len(grid),
            "grid_extents_xy_m":[grid[:, :2].min(0).tolist(), grid[:, :2].max(0).tolist()],
            "grid_step_m": .025, "target_ground_z_m": 0., "visibility_window_optical_m": .06,
            "frames":measurements}


def evaluate(survey, output):
    mesh = o3d.io.read_triangle_mesh(str(survey / "registered_rgbd_tsdf.ply"))
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    faces, colors = np.asarray(mesh.triangles), np.asarray(mesh.vertex_colors)
    anchor = np.array([1.14, -.875, .11])
    with np.load(survey / "survey.npz") as data:
        calibrated = data["rgb_c2w"]
    shots = []
    for idx in [311, 221, 198, 173, 171, 169]:
        m = calibrated[idx]
        shots.append((f"source{idx}", m[:3, 3], m[:3, 3] + m[:3, 2], -m[:3, 1], 29.53))
    for az in range(0, 360, 30):
        rad = np.deg2rad(az)
        for height, D in [(.28,.43), (.42,.57), (.57,.73), (.70,.85)]:
            offset = np.array([D * np.cos(rad), D * np.sin(rad), height])
            shots.append((f"local{az:03d}_{height:.2f}", anchor + offset, anchor, [0,0,1], 36.))
    rows = []
    previews = {}
    for name, eye, target, up, focal in shots:
        rays = scene.create_rays_pinhole(np.rad2deg(2*np.arctan(18/focal)), target, eye, -np.asarray(up), 192, 108)
        res = scene.cast_rays(rays, nthreads=2)
        t = res["t_hit"].numpy()
        hits = np.isfinite(t)
        rgb = np.full((*hits.shape, 3), .39)
        bary = res["primitive_uvs"].numpy()[hits]
        ids = res["primitive_ids"].numpy()[hits]
        weights = np.column_stack((1.-bary.sum(1), bary))
        rgb[hits] = np.einsum("ij,ijk->ik", weights, colors[faces[ids]])
        previews[name] = Image.fromarray(np.uint8(np.clip(rgb*255,0,255)))
        visible = np.r_[eye, anchor-eye].astype("f4")
        depth = scene.cast_rays(o3d.core.Tensor(visible.reshape(1,1,6)))["t_hit"].numpy().item()
        rows.append(dict(name=name, eye=eye.tolist(), target=target.tolist(), up=np.asarray(up).tolist(), focal_mm=focal,
                         coverage=float(hits.mean()), min_tenth_depth_m=float(np.percentile(t[hits],10)) if hits.any() else None,
                         direct_center_view=bool(depth>=.998)))
    ordered = rows[:6] + sorted((v for v in rows[6:] if v['direct_center_view']),key=lambda r:-r['coverage'])[:18]
    tile = Image.new("RGB", (192*4, 126*((len(ordered)+3)//4)))
    draw = ImageDraw.Draw(tile)
    for i,row in enumerate(ordered):
        x,y=(i%4)*192,(i//4)*126
        tile.paste(previews[row["name"]], (x,y))
        draw.text((x,y+108), f"{row['name']} {100*row['coverage']:.0f}%")
    output.mkdir(parents=True,exist_ok=False)
    tile.save(output / "cpu_coverage.jpg")
    (output / "rays.json").write_text(json.dumps(rows, indent=2)+"\n")
    (output / "heldout_floor.json").write_text(json.dumps(heldout_floor(scene, survey), indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("survey", type=Path)
    p.add_argument("new_output", type=Path)
    args = p.parse_args()
    evaluate(args.survey,args.new_output)
