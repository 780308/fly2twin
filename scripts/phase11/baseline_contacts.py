"""Measure fixed visual geometry at actual load-bearing wheel contacts; CPU only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from pxr import Usd, UsdGeom


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def raytrace(scene, xy):
    origins = np.column_stack((xy, np.full(len(xy), 0.10)))
    directions = np.tile([0, 0, -1], (len(xy), 1))
    rays = o3d.core.Tensor(np.column_stack((origins, directions)).astype("f4"))
    hit = scene.cast_rays(rays, nthreads=2)["t_hit"].numpy()
    return 0.10 - hit


def ray_scene(mesh):
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene


def percentiles(values):
    return dict(zip(("p50", "p90", "p99", "max"), np.percentile(values, [50, 90, 99, 100]).tolist()))


def run(work, run_dir):
    repo = Path(__file__).resolve().parents[2]
    base = json.loads((repo / "study/phase11/baseline.json").read_text())
    if (work / base["run"]).resolve() != run_dir:
        raise ValueError("Run directory differs from restored baseline")
    arm = base["native_arms"]["M-RGB"]
    take = (work / arm["capture"]["path"]).parent
    physics = json.loads((work / arm["physics"]["path"]).read_text())["native_metrics"]
    contacts = take / physics["contact_file"]
    visual = work / base["surface"]["mesh"]["path"]
    stage = (work / arm["stage"]["path"]).parent / "measured_collision.usdc"
    costmap = stage.parent / "costmap.npz"
    output = repo / "study/phase11/pipeline_visual_physics.json"
    print(f"inputs={contacts}, {stage}, {visual}, {costmap}; outputs={output}, {run_dir/'baseline'}", flush=True)
    paths = {"contact_log": (contacts, physics["contact_sha256"]),
             "visual_mesh": (visual, base["surface"]["mesh"]["sha256"]),
             "costmap": (costmap, arm["relative_asset_sha256"]["costmap.npz"]),
             "collision_layer": (stage, arm["relative_asset_sha256"]["measured_collision.usdc"])}
    for path, expected in paths.values():
        if sha(path) != expected:
            raise ValueError(f"Unexpected asset identity {path}")
    with contacts.open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["kind"]=="ground"
                and r["collider"]=="/World/Collision/Floor"
                and r["link"].split("/")[-1] in {"LeftWheel","RightWheel"}
                and float(r["normal_impulse_N_s"]) > 0.]
    xy = np.array([[float(r["point_x_m"]), float(r["point_y_m"])] for r in rows])
    contact_ticks = np.array([int(r["tick"]) for r in rows])
    links = np.array([r["link"].split("/")[-1] for r in rows])
    usd = Usd.Stage.Open(str(stage))
    collision = UsdGeom.Mesh.Get(usd, "/World/Collision/Floor")
    vertices = np.asarray(collision.GetPointsAttr().Get())
    if np.any(vertices[:,2] != 0) or not np.all(np.asarray(collision.GetFaceVertexCountsAttr().Get())==3):
        raise ValueError("Expected planar floor triangles")
    floor = o3d.geometry.TriangleMesh()
    floor.vertices = o3d.utility.Vector3dVector(vertices.astype("f8"))
    floor.triangles = o3d.utility.Vector3iVector(np.array(collision.GetFaceVertexIndicesAttr().Get(), copy=True).reshape(-1,3))
    z_floor = raytrace(ray_scene(floor), xy)
    z_visual = raytrace(ray_scene(o3d.io.read_triangle_mesh(str(visual))), xy)
    # In an open TSDF a ray can continue to another surface below the local floor.
    local = np.isfinite(z_visual) & (abs(z_visual)<=0.05)
    physical = np.isfinite(z_floor)
    common = physical & local
    signed_mm = (z_visual[common]-z_floor[common])*1000.
    with np.load(costmap) as data:
        cell_width = float(data["resolution_m"])
        origin = data["grid_origin_m"][:2]
    cells = np.floor((xy-origin)/cell_width).astype(int)
    cell_rows = []
    for cell in np.unique(cells, axis=0):
        relevant = np.all(cells==cell, axis=1)
        supported = relevant & common
        cell_rows.append({"ix":int(cell[0]),"iy":int(cell[1]),"contacts":int(relevant.sum()),
                          "local_visual_and_floor_hits":int(supported.sum()),
                          "median_signed_mm_if_supported":float(1000*np.median(z_visual[supported]-z_floor[supported]))
                          if np.any(supported) else None})
    per_wheel = {}
    for name in sorted(set(links)):
        use = links==name
        ticks = np.unique(contact_ticks[use])
        per_wheel[name] = {"contact_rows":int(use.sum()),"positive_impulse_ticks":len(ticks),
                           "ticks_with_any_local_visual_and_floor_hit":len(np.unique(contact_ticks[use & common])),
                           "visible_support_rows":int(np.count_nonzero(use & common))}
    # Show the spatial distribution once per 5 cm cell so stationary ticks do not dominate the map.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.7, 4.6), constrained_layout=True)
    present = [r for r in cell_rows if r["median_signed_mm_if_supported"] is not None]
    extent = max(abs(r["median_signed_mm_if_supported"]) for r in present)
    first = ax.scatter([origin[0]+(r["ix"]+.5)*cell_width for r in present],
                       [origin[1]+(r["iy"]+.5)*cell_width for r in present],
                       c=[r["median_signed_mm_if_supported"] for r in present],
                       cmap="RdBu_r", vmin=-extent, vmax=extent, marker="s", s=46, linewidth=0)
    missing = [r for r in cell_rows if r["local_visual_and_floor_hits"] < r["contacts"]]
    if missing:
        ax.scatter([origin[0]+(r["ix"]+.5)*cell_width for r in missing],
                   [origin[1]+(r["iy"]+.5)*cell_width for r in missing],
                   marker="x", c="black", label="cell with missing local support")
        ax.legend()
    ax.set(xlabel="Survey world X (m)",ylabel="Survey world Y (m)",aspect="equal",
           title="Visual surface height minus collision floor at wheel contacts")
    fig.colorbar(first, ax=ax, label="Median per 5 cm cell (mm)")
    plot = repo/"docs/pipeline/diagrams/wheel_floor.png"
    print(f"map output={plot}", flush=True)
    fig.savefig(plot, dpi=160)
    plt.close(fig)
    result = {
        "scope":"Phase XI CPU diagnostic of the unchanged Phase X TSDF and collision on the M-RGB route. Positive normal-impulse contacts of the two wheels only.",
        "ray":"World -Z at recorded contact XY, starting 0.10 m above survey floor. First visual TSDF hit within +/- 0.05 m of survey floor is local. Collision query intersects the actual /World/Collision/Floor mesh at the same XY. All misses and out-of-band first hits remain in denominator.",
        "sha256":{key:h for key, (_,h) in paths.items()},
        "positive_impulse_rows":len(rows),"positive_impulse_ticks":len(np.unique(contact_ticks)),
        "physical_floor_hits":int(physical.sum()),"visual_no_hit":int((~np.isfinite(z_visual)).sum()),
        "visual_first_hit_outside_local_band":int((np.isfinite(z_visual) & ~local).sum()),
        "paired_local_visual_and_floor_hits":int(common.sum()),
        "local_visual_higher_than_physical_sign":"positive",
        "signed_p10_p50_p90_mm":np.percentile(signed_mm,[10,50,90]).tolist(),
        "absolute_offset_mm":percentiles(abs(signed_mm)),"wheel":per_wheel,
        "cell_width_m":cell_width,"visited_positive_impulse_cells":len(cell_rows),
        "cells_with_no_local_visual_and_floor_hit":sum(r["local_visual_and_floor_hits"]==0 for r in cell_rows),
        "cells_with_partial_local_support":sum(0<r["local_visual_and_floor_hits"]<r["contacts"] for r in cell_rows),
        "cell_rows":cell_rows,
        "limitations":"Contact samples and neighboring ticks are correlated. Vertical local agreement here is not a global surface error. The TSDF ray can hit any nearby visual surface, and a missing ray does not itself indicate collision failure."}
    text=json.dumps(result,indent=2,allow_nan=False)+"\n"
    (run_dir/"baseline"/"visual_physics.json").write_text(text)
    output.write_text(text)
    print({k:v for k,v in result.items() if k not in ("cell_rows","sha256")},flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    args=p.parse_args()
    run(args.work.resolve(),args.run.resolve())
