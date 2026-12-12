"""Transfer two surveyed SH3 renders to visible vertices of the measured TUM surface."""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d

from scripts.phase9.visual.input_data import backproject, digest
from scripts.phase9.visual.render_views import mesh_renderer


def bake(mesh_path, shots_path, plates, output):
    output.mkdir()
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    xyz = np.asarray(mesh.vertices)
    original = np.asarray(mesh.vertex_colors)
    sums = np.zeros_like(original)
    weights = np.zeros(len(xyz))
    counts = {}
    inputs = {str(mesh_path): digest(mesh_path), str(shots_path): digest(shots_path)}
    for shot in json.loads(shots_path.read_text())["shots"]:
        if shot["role"] != "train":
            raise ValueError("Only training cameras may color the surface")
        w, h = shot["capture_resolution"]
        K = np.array(shot["intrinsic"])
        pose = np.array(shot["pose_camera_to_world_optical"])
        render, _ = mesh_renderer(mesh_path, backproject(w, h, K))
        _, observed_z, _ = render(pose)
        plate = plates / f"{shot['survey_frame']:03d}.npz"
        inputs[str(plate)] = digest(plate)
        with np.load(plate) as data:
            if int(data["frame"]) != shot["survey_frame"] or data["rgb"].shape != (h, w, 3):
                raise ValueError("Unequal plate and survey camera")
            camera_xyz = (xyz - pose[:3, 3]) @ pose[:3, :3]
            z = camera_xyz[:, 2]
            uv = camera_xyz @ K.T
            pixels = np.rint(uv[:, :2] / np.maximum(z[:, None], 1e-6)).astype(np.int64)
            x, y = pixels.T
            ids = np.flatnonzero((z > .2) & (x >= 0) & (x < w) & (y >= 0) & (y < h))
            depth_delta = np.abs(observed_z[y[ids], x[ids]] - z[ids])
            ids = ids[(depth_delta <= .05) & (data["alpha"][y[ids], x[ids]] >= .6)]
            weight = 1. / np.maximum(z[ids], .2)**2
            sums[ids] += data["rgb"][y[ids], x[ids]] * weight[:, None]
            weights[ids] += weight
            counts[str(shot["survey_frame"])] = len(ids)
    painted = weights > 0
    rgb = original.copy()
    rgb[painted] = sums[painted] / weights[painted, None]
    linear = np.where(rgb <= .04045, rgb/12.92, ((rgb + .055)/1.055)**2.4).astype("f4")
    np.savez(output / "surface.npz", positions=xyz.astype("f4"), linear=linear)
    receipt = {"source": "two full SH3 training-camera plates sampled on measured TSDF vertices",
               "vertices": len(xyz), "painted_unique": int(painted.sum()), "supported_by_shot": counts,
               "first_hit_tolerance_m": .05, "alpha_min": .6, "overlap_weight": "inverse optical depth squared",
               "unobserved": "original TSDF vertex color", "sha256": inputs, "surface_sha256": digest(output/"surface.npz")}
    (output/"bake_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mesh", "shots", "plates", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    bake(args.mesh, args.shots, args.plates, args.output)
