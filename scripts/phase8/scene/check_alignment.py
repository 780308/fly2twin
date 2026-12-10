"""Reopen the exported stage, cross-check its provenance, and inspect local wheel paths."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from build_room import digest, open_tsdf
from visual_clearance import HeightSlab, slab_audit

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "phase6/dynamics"))
from safety import MapGuard


class FloorSampler:
    """Vertical intersections against observed faces near the physical floor."""
    def __init__(self, points, indices, xy):
        triangles = points[indices].astype("f8")
        lower, upper = triangles.min(axis=1), triangles.max(axis=1)
        mask = ((upper[:,:2] >= xy.min(0) - .15).all(1) &
                (lower[:,:2] <= xy.max(0) + .15).all(1) &
                (upper[:,2] >= -.08) & (lower[:,2] <= .08))
        self.a, b, c = triangles[mask].transpose(1,0,2)
        self.u, self.v = b - self.a, c - self.a
        self.det = self.u[:,0]*self.v[:,1] - self.u[:,1]*self.v[:,0]
        self.valid = abs(self.det) > 1e-12
        self.det[~self.valid] = 1.

    def sample(self, xy):
        x = xy[0] - self.a[:,0]
        y = xy[1] - self.a[:,1]
        v = (x * self.v[:,1] - y * self.v[:,0]) / self.det
        w = (y * self.u[:,0] - x * self.u[:,1]) / self.det
        hits = self.valid & (v >= -1e-9) & (w >= -1e-9) & (v + w <= 1.000000001)
        z = (self.a[:,2] + v*self.u[:,2] + w*self.v[:,2])[hits]
        near = z[abs(z) <= .08]
        return float(near[np.argmin(abs(near))]) if near.size else np.nan


def route_samples(xys):
    samples = []
    for i,(a,b) in enumerate(zip(xys[:-1],xys[1:])):
        u = b - a
        heading = np.arctan2(u[1],u[0])
        for p in np.linspace(a,b,1+math.ceil(np.linalg.norm(u)/.005)):
            samples.append((p,heading))
        if i+2 < len(xys):
            delta = xys[i+2]-b
            turn = (np.arctan2(delta[1],delta[0])-heading+np.pi) % (2*np.pi)-np.pi
            for yaw in np.linspace(heading,heading+turn,1+math.ceil(abs(turn)/.04)):
                samples.append((b,yaw))
    return samples


def stats(array):
    a=np.asarray(array)
    finite=a[np.isfinite(a)]
    if not finite.size:
        raise ValueError("No supported near-floor surface under route")
    return {"rays": len(a), "hits": len(finite), "z_m_min_p05_p50_p95_max": np.percentile(finite,[0,5,50,95,100]).tolist()}


def support(samples, visual, physical, config):
    out = {}
    r = config["wheel"]["track_m"] / 2
    locations = {"center": (0,0), "left": (0,r), "right": (0,-r), "rear": config["supports"][0]["position_m"][:2]}
    for point,(x,y) in locations.items():
        diffs = []
        for pos,angle in samples:
            c,s = np.cos(angle), np.sin(angle)
            xy = pos + [x*c - y*s, x*s + y*c]
            diffs.append(visual.sample(xy) - physical.sample(xy))
        out[point] = stats(diffs)
    return out


def link_gaps(poses_path, visual, model, ticks):
    """Distance from the bottom of each solver-placed tire/ball to observed TSDF."""
    rows = [json.loads(line) for line in poses_path.open()]
    if [row["tick"] for row in rows] != ticks:
        raise ValueError("Rigid-link timestamps do not match the trajectory ticks")
    wheel = model["wheel"]
    up = np.array([0., 0., 1.])
    result = {}
    for link in ("LeftWheel", "RightWheel", "Support0"):
        posed = np.array([row["links_xyzw"][link] for row in rows])
        center = posed[:, :3]
        if link == "Support0":
            bottom = center - up * model["supports"][0]["radius_m"]
        else:
            axis = Rotation.from_quat(posed[:, 3:]).apply([0., 1., 0.])
            projection = up - axis * axis[:, 2:3]
            radial = projection / np.linalg.norm(projection, axis=1)[:, None]
            # Select the lowest point of the upright/tilted finite cylinder.
            bottom = center - wheel["radius_m"] * radial
            bottom -= (wheel["width_m"] / 2.) * np.sign(axis[:, 2:3]) * axis
        result[link] = stats([p[2] - visual.sample(p[:2]) for p in bottom])
    return {"sign": "positive means nominal support bottom is above the visible TSDF",
            "solver_link_file": str(poses_path.resolve()), "sha256": digest(poses_path),
            "shapes": "Ideal URDF wheel cylinder / rear support sphere, at solved poses",
            "solver_samples": len(rows), "support_bottom_above_rgbd_surface": result}


def colliders(stage):
    return sorted(str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI))


def audit(work, bundle, output, candidate, trajectory=None, links=None):
    root = work / "phase2_20261201/m6_public_rgbd_01"
    pkg = work / "phase6_20261208/p2_exec_01"
    stage = Usd.Stage.Open(str(bundle / "real_room.usda"))
    original = Usd.Stage.Open(str(pkg / "dynamic_scene.usdc"))
    mesh = UsdGeom.Mesh.Get(stage,"/World/RealRoom/Surface")
    assert UsdGeom.GetStageUpAxis(stage) == "Z" and UsdGeom.GetStageMetersPerUnit(stage) == 1.
    assert np.array_equal(np.array(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default())),np.eye(4))
    xyz, normals, rgb, tris = open_tsdf(root / "survey/registered_rgbd_tsdf.ply")
    assert np.array_equal(xyz, mesh.GetPointsAttr().Get())
    assert np.array_equal(tris.ravel(), mesh.GetFaceVertexIndicesAttr().Get())
    assert np.array_equal(normals, mesh.GetNormalsAttr().Get())
    color = np.asarray(mesh.GetDisplayColorPrimvar().Get())
    restored = np.where(color <= .0031308, 12.92*color, 1.055*color**(1/2.4)-.055)
    assert np.array_equal(rgb, np.rint(255*restored).astype("u1"))
    assert colliders(stage) == colliders(original)
    assert not mesh.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
    assert mesh.ComputeVisibility() == "inherited"
    geometry = {}
    with np.load(root / "occupancy_retry/collision.npz") as raw:
        for key,path in (("floor","Floor"),("obstacle","MeasuredObstacles")):
            g = UsdGeom.Mesh.Get(stage, "/World/Collision/"+path)
            assert g.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
            assert np.array_equal(np.array(g.ComputeLocalToWorldTransform(Usd.TimeCode.Default())),np.eye(4))
            assert g.ComputeVisibility() == "invisible"
            gv = np.asarray(g.GetPointsAttr().Get())
            gf = np.asarray(g.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
            assert np.array_equal(gv,raw[key+"_v"].astype("f4"))
            assert np.array_equal(gf,raw[key+"_f"])
            geometry[path]={"vertices":len(gv),"triangles":len(gf)}
            if key=="floor":
                floor_points,floor_faces=gv,gf
    with np.load(root/"survey/survey.npz") as s, np.load(root/"occupancy_retry/occupancy.npz") as m, np.load(root/"recording/rays.npz") as r:
        transform=s["T_world_from_mocap"]
        assert np.array_equal(transform,r["T_world_from_mocap"])
        assert np.array_equal(transform,m["T_world_from_lio"])
        assert np.array_equal(np.eye(4),m["T_world_from_level"])
        assert np.allclose(transform,np.asarray(stage.GetPrimAtPath("/World").GetAttribute("fly2twin:TWorldFromMocap").Get()).T,atol=1e-10,rtol=0.)
        all_state=m["state"]
        codes,counts=np.unique(all_state,return_counts=True)
        state={str(k):int(v) for k,v in zip(codes,counts)}
    model=json.loads((bundle/"model.json").read_text())
    guard=MapGuard(bundle/"costmap.npz",model)
    sources={"historical_rectangle":np.array(json.loads((pkg/"replay.json").read_text())["cases"][0]["waypoints_xy_m"])}
    if candidate is not None:
        sources["candidate"]=np.asarray(candidate)
    slabs = {f"{bottom:.3f}..0.205": HeightSlab(xyz, tris, bottom, .205) for bottom in (.01, .03)}
    routes={}
    for name,xy in sources.items():
        prism=FloorSampler(xyz,tris,xy)
        floor=FloorSampler(floor_points,floor_faces,xy)
        samples = route_samples(xy)
        centers = np.array([p for p, _ in samples])
        clearance=[guard.clearance(a,b) for a,b in zip(xy[:-1],xy[1:])]
        routes[name]={"waypoints_xy_m":xy.tolist(),"min_planned_map_clearance_m":min(clearance),
                      "visual_body_clearance_by_z_slab_m": {k: slab_audit(layer, centers, guard.radius) for k, layer in slabs.items()},
                      "wheel_floor_visual_minus_collision":support(samples,prism,floor,model)}
    if trajectory:
        with trajectory.open() as stream:
            rows=list(csv.DictReader(stream))
        poses=[(np.array([float(row["x_m"]),float(row["y_m"])]),float(row["yaw_rad"])) for row in rows]
        xy=np.array([p[0] for p in poses])
        vfloor=FloorSampler(xyz,tris,xy)
        pfloor=FloorSampler(floor_points,floor_faces,xy)
        routes["solver"]={"trajectory_file":str(trajectory.resolve()),"sha256":digest(trajectory),
                          "visual_body_clearance_by_z_slab_m": {k: slab_audit(layer, xy, guard.radius) for k, layer in slabs.items()},
                          "wheel_floor_visual_minus_collision":support(poses,vfloor,pfloor,model)}
        if links:
            ticks = [int(row["tick"]) for row in rows]
            routes["solver"]["posed_support_gap_m"] = link_gaps(links, vfloor, model, ticks)
    elif links:
        raise ValueError("--rigid-poses requires its matching --trajectory")
    receipt={"format":"TUM Freiburg1 Room calibrated Kinect RGB-D and mocap, metres",
             "world_from_mocap_column_vector":transform.tolist(),"usd_world_from_ply":"identity", "color_roundtrip_max_integer_error":0,
             "color_vertex_count":len(rgb),"visual_face_count":len(tris),"physical_meshes":geometry,
             "collision_shapes":colliders(stage),"occupancy_code_counts":state,"minimum_frozen_margin_m":guard.margin,
             "measured_robot_envelope_m":guard.radius,"routes":routes}
    with output.open("x") as out:
        json.dump(receipt,out,indent=2,allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("bundle",type=Path)
    p.add_argument("new_receipt",type=Path)
    p.add_argument("--candidate",type=json.loads,help="JSON array of waypoint XY pairs")
    p.add_argument("--trajectory",type=Path,help="120 Hz solver CSV with x_m, y_m and yaw_rad")
    p.add_argument("--rigid-poses",type=Path,help="Matching 120 Hz solved link poses JSONL")
    args=p.parse_args()
    audit(args.work,args.bundle,args.new_receipt,args.candidate,args.trajectory,args.rigid_poses)
