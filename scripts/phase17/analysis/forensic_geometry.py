"""Post-scoring geometric audit of the open-room and difficult-route failures."""
import csv
from collections import Counter
from pathlib import Path
from statistics import median
import sys

import cv2
import numpy as np
import open3d as o3d

from scripts.phase10.audit.reopen_assets import usd_stage
from scripts.phase12.runtime import read, sha, write
from scripts.phase13.mesh import Mesh, rays
from scripts.phase14.sensor.scene import occupancy, pixel_rays, tensor
from scripts.phase16.gallery import K, reopened_hits
from scripts.phase17.scene.geometry import CAMERA_GAP, Footprint
from scripts.phase17.scene.world import VanGogh, clearance, open_icl
from scripts.phase17.visual import describe


def matrix(rows):
    return np.asarray([row["c2w"] for row in rows])


def depth_vector(mesh, pinhole, pose):
    direction = pinhole @ pose[:3, :3].astype("f4").T
    origin = np.broadcast_to(pose[:3, 3], direction.shape)
    return mesh.scene.cast_rays(tensor(np.concatenate((origin, direction), axis=-1)), nthreads=4)["t_hit"].numpy()


def projection(points, training, capture_path):
    p = np.asarray(points, dtype=np.float64)
    result = {k: np.zeros(len(p), dtype=np.uint16) for k in (
        "frustum", "uncut_w_observed", "mapping_usable_05_to_6", "uncut_w_observed_below_05",
        "uncut_w_observed_6_or_farther")}
    raw_index = {r["id"]: r for r in read(capture_path / "manifest.json")["frames"]}
    batch = read(training / "manifest.json")
    for frame in batch["frames"]:
        pose = np.asarray(frame["c2w"])
        xyz = (p - pose[:3, 3]) @ pose[:3, :3]
        z = xyz[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = xyz[:, :2] / z[:, None] * (420., 420.) + (319.5, 239.5)
        in_fov = np.flatnonzero((z > 0) & np.isfinite(uv).all(axis=1)
                               & (uv >= -.5).all(axis=1) & (uv < (639.5, 479.5)).all(axis=1))
        result["frustum"][in_fov] += 1
        if not len(in_fov):
            continue
        x, y = np.floor(uv[in_fov] + .5).astype(int).T
        src = raw_index[frame["id"]]
        filtered = training / frame["depth"]
        raw = capture_path / src["z"]
        if sha(filtered) != frame["sha256"]["depth"] or sha(raw) != src["sha256"]["z"]:
            raise ValueError(f"Mapping projection parent SHA changed: {frame['id']}")
        stored = cv2.imread(str(filtered), cv2.IMREAD_UNCHANGED)[y, x] / 5000.
        uncut = np.load(raw, allow_pickle=False)[y, x]
        target = z[in_fov]
        uncut_w = (uncut > 0) & (abs(uncut - target) <= .05)
        usable = (stored >= .5) & (stored < 6.) & (abs(stored - target) <= .05)
        near, far = uncut_w & (uncut < .5), uncut_w & (uncut >= 6.)
        for key, flag in (("uncut_w_observed", uncut_w), ("mapping_usable_05_to_6", usable),
                          ("uncut_w_observed_below_05", near), ("uncut_w_observed_6_or_farther", far)):
            result[key][in_fov[flag]] += 1
    return result


def icl(root, work):
    scene = open_icl(work / "phase13_real2sim", color=True)
    xiv = work / "phase14_robot_view/icl/main_001"
    artifact = xiv / "package/M90/scene/scene.usda"
    model = Mesh(artifact)
    _, _, vtx, _, _, deps = usd_stage(artifact)
    lower, upper = vtx.min(axis=0), vtx.max(axis=0)
    training = xiv / "inputs/M90"
    train_manifest = read(training / "manifest.json")
    mapping = matrix(train_manifest["frames"])
    truth = read(root / "truth/route17.json")["frames"]
    details = read(root / "old_route_001/design/geometry.json")
    geom = {r["id"]: r for s in details["segments"] for r in s["metrics"]}
    store = {r["id"]: r for r in csv.DictReader((root / "diagnostics/route17/frames.csv").open())}
    gallery = {r["id"]: r for r in read(xiv / "lists/gallery_low.json")["frames"]}
    features = read(root.parent / "deploy/route17_AlexNet_V11_001/visual/features.json")["AlexNet_V11_X"]
    pinhole = rays(640,480,np.asarray(K))
    w_rays = pixel_rays(np.asarray(K), 640, 480)
    y, x = np.mgrid[9:480:20, 9:640:20]
    rows, point_clouds = [], []
    for frame in truth:
        key = frame["id"]
        pose = np.asarray(frame["c2w"])
        rgb, wz, materials = scene.render(w_rays, pose)
        _, az = reopened_hits(model, pinhole, pose)
        az0 = depth_vector(model, pinhole, pose)
        assert (az > 0).sum() == int(store[key]["a_valid"])
        assert (wz > 0).sum() == int(store[key]["w_valid"])
        rotated = pose.copy()
        rotated[:, :3] = pose[:, :3] @ np.diag([-1., 1., -1.])
        aiz = depth_vector(model, pinhole, rotated)
        origin = pose[:3, 3]
        valid = wz > 0
        projected = w_rays[y, x] @ pose[:3,:3].T
        visible = wz[y, x] > 0
        sampled = origin + projected[visible] * wz[y, x][visible, None]
        point_clouds.append(sampled)
        dist_a = model.scene.compute_distance(tensor(sampled), nthreads=4).numpy()
        a_in_bounds = ((sampled >= lower) & (sampled <= upper)).all(axis=1)
        xyz_d = float(model.scene.compute_distance(tensor(origin[None]), nthreads=4).numpy()[0])
        t = features[key]["five"]
        _, textured = describe(rgb, query=True)
        nearest = np.linalg.norm(mapping[:, :3, 3] - origin, axis=1)
        optical_only_w_overlap = geom[key]["visible_overlap"]
        top_geometry = []
        for r in t:
            ref = gallery[r["g"]]
            ref_pose = np.asarray(ref["c2w"])
            dist = float(np.linalg.norm(pose[:3, 3] - ref_pose[:3, 3]))
            angle = abs((frame["yaw_deg"] - ref["yaw_deg"] + 180) % 360 - 180)
            top_geometry.append(dict(g=ref["id"], distance_m=dist, heading_deg=angle, state=r["status"],
                                     matches=r["matches"], lifted=r["depth"], ransac_inliers=r.get("ransac_inliers",0)))
        rows.append({
            "id":key, "segment":frame["segment"], "camera_xyz_m":origin.tolist(), "yaw_deg":frame["yaw_deg"],
            "w_valid":int(valid.sum()), "w_z_lt_005":int((valid&(wz<.05)).sum()),
            "w_z_lt_05":int((valid&(wz<.5)).sum()), "w_z_ge_6":int((valid&(wz>=6)).sum()),
            "w_z_median":float(np.median(wz[valid])), "w_materials":materials,
            "a_valid":int((az>0).sum()), "a_positive_before_near":int(((az0>0)&np.isfinite(az0)).sum()),
            "a_within_005":int(((az0>0)&(az0<.05)).sum()),
            "a_positive_when_yaw_rotated_180":int(((aiz>0)&np.isfinite(aiz)).sum()),
            "a_surface_distance_from_camera_m":xyz_d,
            "camera_within_a_bbox":bool(((origin>=lower)&(origin<=upper)).all()),
            "camera_nearest_map_optical_m":float(nearest.min()),
            "camera_nearest_map_xy_m":float(np.linalg.norm(mapping[:, :2, 3] - origin[:2], axis=1).min()),
            "nearest_reference_same_heading_m":geom[key]["nearest_same_heading_m"],
            "w_visible_at_nearest_same_heading_overlap":optical_only_w_overlap,
            "w_textured_windows":int(textured.sum()),
            "w_hit_points_sampled":len(sampled),
            "w_hit_points_in_a_bbox":int(a_in_bounds.sum()),
            "w_hit_points_with_a_surface_within_20cm":int((dist_a<=.2).sum()),
            "w_hit_points_nearest_a_surface_median_m":float(np.median(dist_a)),
            "primary_top5":top_geometry,
        })
    points = np.concatenate(point_clouds)
    project = projection(points, training, xiv / "capture/build/data")
    cursor = 0
    for row, points in zip(rows, point_clouds, strict=True):
        count = len(points)
        row.update({key+"_points": int((value[cursor:cursor+count]>0).sum()) for key,value in project.items()})
        cursor += count
    rec = {}
    counts = ("w_valid","a_valid","a_positive_before_near","a_within_005","a_positive_when_yaw_rotated_180",
              "w_z_lt_005","w_z_lt_05","w_z_ge_6","w_hit_points_sampled","w_hit_points_in_a_bbox",
              "w_hit_points_with_a_surface_within_20cm","frustum_points","uncut_w_observed_points",
              "mapping_usable_05_to_6_points","uncut_w_observed_below_05_points","uncut_w_observed_6_or_farther_points",
              "w_textured_windows")
    medians = ("w_z_median","a_surface_distance_from_camera_m","camera_nearest_map_optical_m","camera_nearest_map_xy_m",
               "nearest_reference_same_heading_m","w_visible_at_nearest_same_heading_overlap",
               "w_hit_points_nearest_a_surface_median_m","w_textured_windows")
    for segment in sorted(set(r["segment"] for r in rows)):
        subset = [r for r in rows if r["segment"] == segment]
        mat = Counter()
        for r in subset:
            mat.update(r["w_materials"])
        rec[segment] = {k: sum(r[k] for r in subset) for k in counts}
        rec[segment].update({k+"_p50": median(r[k] for r in subset) for k in medians})
        rec[segment].update(w_dominant_material_pixels=mat.most_common(8), a_bbox_camera_n=sum(r["camera_within_a_bbox"] for r in subset),
                            primary_top5_states=dict(Counter(t["state"] for r in subset for t in r["primary_top5"])))
    return {"input_manifest_sha256":sha(training/"manifest.json"),"source_world":scene.identity,"A_asset":deps,
            "A_bbox_m":[lower.tolist(),upper.tolist()], "mapping_n":len(mapping),
            "mapping_camera_bounds_m":[mapping[:,:3,3].min(axis=0).tolist(),mapping[:,:3,3].max(axis=0).tolist()],
            "sampling":"grid 20 px each axis, integer centers; nearest-pixel raw registered z; abs error <= 5 cm",
            "segments":rec,"rows":rows}


def van_room(root):
    base = root / "new_room_001"
    scene = VanGogh(base / "source/van-gogh-room.glb", color=True)
    groups = {
      "build": read(base/"mapping/manifest.json")["frames"],
      "gallery": read(base/"design/gallery_low.json")["frames"],
      "query": read(root/"truth/room17.json")["frames"],
    }
    footprint = Footprint(scene)
    bounds = np.array(scene.identity["bounds_m"])
    w_rays = pixel_rays(np.asarray(K),640,480)
    meshes, offset = {}, 0
    for item, raw in zip(scene.identity["primitives"],scene.parts,strict=True):
        n = item["vertices"]
        verts, face = scene.vertices[offset:offset+n], raw[0]
        welded, inverse = np.unique(verts,axis=0,return_inverse=True)
        facets = inverse[face]
        facets = facets[(np.diff(np.sort(facets,axis=1),axis=1)!=0).all(axis=1)]
        meshes[item["name"]] = (welded,facets)
        offset += n
    out={}
    for key, rows in groups.items():
        poses = matrix(rows)
        center = poses[:,:3,3]
        gap = clearance(scene,center)
        face_contains = occupancy(meshes,center,4)
        per = []
        for i,(row,pose) in enumerate(zip(rows,poses,strict=True)):
            if key!="build" or row["build_valid"]==0:
                _, z,_ = scene.render(w_rays,pose)
                valid = z>0
                n_valid = int(valid.sum())
                near_empty = dict(w_z_lt_05=int((valid&(z<.5)).sum()),w_z_ge_6=int((valid&(z>=6.)).sum()),
                                  w_min_m=float(z[valid].min()) if valid.any() else None,
                                  w_max_m=float(z[valid].max()) if valid.any() else None)
            else:
                n_valid = row["w_valid"]
                near_empty={}
            per.append(dict(id=row["id"],w_positive=n_valid,wall_clearance_m=float(gap[i]),
                       within_world_bbox=bool(((center[i]>bounds[0])&(center[i]<bounds[1])).all()),
                       within_guarded_base=bool(footprint.contains(np.array([row["base_xy_m"]]))[0]),
                       inside_closed_mesh_components=face_contains[i],**near_empty))
        out[key]=dict(n=len(rows),w_empty=sum(r["w_positive"]==0 for r in per),
                      min_w_positive=min(r["w_positive"] for r in per),minimum_camera_clearance_m=float(gap.min()),
                      camera_clearance_below_required=int((gap<CAMERA_GAP).sum()),
                      outside_world_bbox=sum(not r["within_world_bbox"] for r in per),
                      outside_guarded_base=sum(not r["within_guarded_base"] for r in per),
                      inside_identified_closed_component=sum(bool(r["inside_closed_mesh_components"]) for r in per),
                      build_range_empty=[dict(row) for row in per if key=="build" and next(
                          r["build_valid"]==0 for r in rows if r["id"]==row["id"])], rows=per)
        print("VanGogh",key,{k:v for k,v in out[key].items() if k!="rows"},flush=True)
    return {"world":scene.identity,"near_sphere_m":float(CAMERA_GAP),"closed_check":"exact welding, only closed components", "splits":out}


if __name__=="__main__":
    cv2.setNumThreads(1)
    root = Path(sys.argv[1]).resolve(strict=True)
    work = root.parent.parent
    a = van_room(root)
    b = icl(root,work)
    write(root/"diagnostics/forensic_geometry.json",{"room17":a,"route17":b,"eval_sha256":sha(root.parent/"confirm_eval_001/seal.json")})
    print("ICL",b["segments"],flush=True)
