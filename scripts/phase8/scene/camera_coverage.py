"""Scout measured-only image coverage on the CPU. These are geometry diagnostics."""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw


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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("survey", type=Path)
    p.add_argument("new_output", type=Path)
    args = p.parse_args()
    evaluate(args.survey,args.new_output)
