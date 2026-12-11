"""Score frozen structure fits on disjoint time blocks and PnP-excluded pixels."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from shutil import copy2

import cv2
import numpy as np
import pycolmap as pc
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial.transform import Rotation

from audit_clock import checksum, json_save, save_csv, WINDOWS
from structure import Window, Residual, TEMPORAL, state, poses, project, pct

CONTROL = np.array([4., -4., 2., 4., -3., 1., 0.])
NO_OFFSET = np.zeros(7)


def locate(model, db, filename, camera, refs):
    view = db.read_image_with_name(filename)
    if view is None:
        return "missing_image_in_database", None, 0, 0
    kp = db.read_keypoints(view.image_id)[:, :2].astype(float)
    votes = defaultdict(Counter)
    for ref in refs:
        if not db.exists_two_view_geometry(view.image_id, ref.image_id):
            continue
        for key, ref_key in db.read_two_view_geometry(view.image_id, ref.image_id).inlier_matches:
            point = ref.points2D[ref_key]
            if point.has_point3D():
                votes[key][point.point3D_id] += 1
    # One landmark per pixel, one pixel per landmark. Reserve evaluation tiles before PnP.
    chosen = {}
    for key,candidates in votes.items():
        ranked = candidates.most_common(2)
        if len(ranked)==2 and ranked[0][1]==ranked[1][1]:
            continue
        point,n = ranked[0]
        if point not in chosen or n > chosen[point][1]:
            chosen[point] = (key,n)
    if not chosen:
        return "no_matches", None, 0, 0
    landmark_ids = np.array(list(chosen))
    xy = kp[[key for key,_ in chosen.values()]]
    xyz = np.array([model.points3D[i].xyz for i in landmark_ids])
    tile = (xy//32).astype(int)
    reserved = (tile[:,0]+tile[:,1]) % 2 == 1
    nfit, nscore = int((~reserved).sum()), int(reserved.sum())
    if nfit < 20:
        return "fewer_than_20_pnp_pixels", None, nfit, nscore
    opt = pc.AbsolutePoseEstimationOptions()
    opt.ransac.max_error = 3.
    opt.ransac.min_inlier_ratio = .25
    result = pc.estimate_and_refine_absolute_pose(xy[~reserved], xyz[~reserved], camera, estimation_options=opt)
    if result is None or result["num_inliers"] < 20:
        return "pnp_failed", None, nfit, nscore
    return "ok", (result["cam_from_world"].inverse(), xy[reserved], xyz[reserved],
                  landmark_ids[reserved], result["num_inliers"]), nfit, nscore


def ranges(cloud, observed, K, shape, r, t):
    p = (cloud-t) @ r
    p = p[np.isfinite(p).all(axis=1) & (p[:,2]>.5)]
    x,y = np.rint(project(p,K)).astype(int).T
    h,w = shape
    good = (x>=0)&(x<w)&(y>=0)&(y<h)
    d = np.full(shape,np.inf)
    np.minimum.at(d,(y[good],x[good]),p[good,2])
    near = minimum_filter(d,size=7)
    far = maximum_filter(np.where(np.isfinite(d),d,-np.inf),size=7)
    u,v = np.rint(observed).astype(int).T
    u,v = np.clip(u,0,w-1),np.clip(v,0,h-1)
    z = near[v,u]
    spread = np.where(np.isfinite(z),far[v,u],0) - np.where(np.isfinite(z),z,0)
    supported = np.isfinite(z)
    accepted = supported & (spread < .25)
    return d, z, supported, accepted


def ledger(rows, file):
    import csv
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(file, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def panels(file, image, lidar, arms, xy, shape):
    views = []
    for name in arms:
        d, proj, _ = lidar[name]
        frame = image.copy()
        y,x = np.where(np.isfinite(d))
        cmap = cv2.applyColorMap(np.uint8(np.clip(d[y,x]*25,0,255)),cv2.COLORMAP_TURBO)[:,0]
        frame[y,x] = (frame[y,x]*.3+cmap*.7).astype(np.uint8)
        for (u0,v0),(u1,v1) in zip(xy[::6],proj[::6]):
            if np.isfinite(u1+v1) and 0<=u1<shape[1] and 0<=v1<shape[0]:
                cv2.line(frame, (round(u0),round(v0)),(round(u1),round(v1)),(40,240,255),1)
                cv2.circle(frame,(round(u0),round(v0)),2,(255,255,255),-1)
        cv2.putText(frame, name,(12,26),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),4,cv2.LINE_AA)
        cv2.putText(frame, name,(12,26),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1,cv2.LINE_AA)
        views.append(frame)
    cv2.imwrite(str(file), np.hstack(views))


def calc_summary(metrics, pixels):
    output = {}
    groups = defaultdict(list)
    pixel_groups = defaultdict(list)
    for row in metrics:
        groups[row["split"],row["arm"]].append(row)
    for row in pixels:
        pixel_groups[row["split"],row["arm"]].append(row)
    for (split,arm),frames in groups.items():
        ps = pixel_groups[split,arm]
        accepted = [p for p in ps if p["depth_status"]=="ok"]
        angle = pct([r["pnp_delta_angle_deg"] for r in frames if "pnp_delta_angle_deg" in r])
        translation = pct([r["pnp_delta_translation_m"] for r in frames if "pnp_delta_translation_m" in r])
        field = lambda s: pct([r[s] for r in frames if r.get(s) is not None])
        depth_by_band = {}
        for lo,hi in ((.5,2),(2,4),(4,12),(12,np.inf)):
            subset = [p for p in accepted if lo <= p["visual_z_m"] < hi]
            pending = sum(lo <= p["visual_z_m"] < hi for p in ps)
            depth_by_band[str(lo)] = {
                "accepted_of_visual_reference": [len(subset),pending],
                "depth_error_m_p50_p90":pct([p["depth_abs_m"] for p in subset]),
                "lidar_over_visual_z_p50_p90":pct([p["lidar_z_m"]/p["visual_z_m"] for p in subset])}
        output.setdefault(split,{})[arm] = dict(
            frames=len(frames), pnp_status=dict(Counter(r["pnp_status"] for r in frames)),
            reserve_pixels=len(ps),
            reserved_px_status=dict(Counter(p["depth_status"] for p in ps)),
            frame_with_min_20_depth=sum(r.get("depth_n",0)>=20 for r in frames),
            median_frame_held_feature_reprojection_p50_p90=field("reproj_px_frame_p50"),
            frame_candidate_feature_reprojection_p50_p90=field("candidate_reproj_px_frame_p50"),
            median_frame_depth_error_m_p50_p90=field("depth_frame_p50"),
            median_frame_structure_edge_px_p50_p90=field("edge_frame_p50"),
            fixed_pnp_to_candidate_position_m_p50_p90=translation,
            fixed_pnp_to_candidate_angle_deg_p50_p90=angle,
            distance_bands_visual_z_m=depth_by_band)
    return output


def run(args, name, fit):
    window = Window(args.replay,name)
    out = args.out/name
    out.mkdir()
    model_path = window.reference/"visual_ba/model_prior"
    model = pc.Reconstruction(model_path)
    camera = next(iter(model.cameras.values()))
    shape = (camera.height,camera.width)
    training = [model.images[i] for i in model.reg_image_ids()]
    train_idx = {int(im.name[:6]) for im in training}
    source_db = window.reference/"visual_sfm/features.db"
    db_path = copy2(source_db, out/"features_readonly_copy.db")
    db = pc.Database.open(db_path)
    this = {}
    for source,blocks in fit.items():
        for block,b in blocks.items():
            this[source+"_"+block+"_zero"] = np.array(b["best"]["False"]["x"])
            this[source+"_"+block+"_time"] = np.array(b["best"]["True"]["x"])
    eval_arms = {"vendor_zero":NO_OFFSET, **this, "bad_control":CONTROL}
    split = {"strict_time_and_space":[i for i in range(*TEMPORAL)
                                     if window.rows[i]["spatial_fit"]=="False"],
             "near_space":[i for i in range(TEMPORAL[0]) if window.rows[i]["spatial_fit"]=="False"],
             "strict_time_only":[i for i in range(*TEMPORAL,9)
                                 if window.rows[i]["spatial_fit"]=="True"]}
    views, pixels = [], []
    plotted = set()
    for label, indices in split.items():
        for i in indices:
            row = window.rows[i]
            image = row["image"]
            ns = int(row["header_ns"])
            s, edge_status, _, _ = window.sample(i)
            res = Residual(window, [s]) if s is not None else None
            refs = [im for im in training if abs(int(im.name[:6])-i)<=18]
            if label == "strict_time_only":
                # The reference model saw these RGB images. Only fresh edge values are valid here.
                status,result,nfit,nscore = "edge_only_in_historical_ba",None,0,0
            else:
                assert i not in train_idx
                status,result,nfit,nscore = locate(model,db,image,camera,refs)
            core = dict(split=label,sample=i,image=image,header_ns=ns,pnp_status=status,
                        pnp_input_pixels=nfit,reserved_pixel_candidates=nscore,
                        structure_status=edge_status,structure_points=len(s.points) if s else 0)
            save_plot = status=="ok" and label not in plotted and len(result[1]) >= 80
            overlay = {}
            for arm, x in eval_arms.items():
                entry = dict(core,arm=arm)
                if res:
                    entry["edge_frame_p50"] = float(np.median(res(x,weight=False)))
                if result is None:
                    views.append(entry)
                    continue
                ns_test = ns+round(state(window.vendor,x)[2]*1e9)
                pc_pose, xy, xyz, ids, n_inliers = result
                r0,t0 = pc_pose.rotation.matrix(),pc_pose.translation
                if arm=="vendor_zero":
                    candidates = {"fixed_pnp":(r0,t0)}
                else:
                    candidates = {}
                if window.tr.supported("imu_anchored",np.array([ns_test]))[0]:
                    aa,bb = poses(window.tr,np.array([ns]),window.vendor,x)
                    candidates[arm] = (aa[0],bb[0])
                if arm not in candidates:
                    views.append(dict(entry,pose_status="no_pose_at_offset"))
                v = (xyz-t0)@r0
                px0 = project(v,window.K)
                pnp_px = np.linalg.norm(px0-xy,axis=1)
                # XY excluded from PnP. A 3-pixel check independently verifies the landmark
                # correspondence before using it as a visual depth reference.
                ref_ok = (v[:,2]>.5)&(pnp_px<=3.)
                cloud = window.cloud(ns,half=2_000_000_000)
                for projection,(r,t) in candidates.items():
                    cam = (xyz-t)@r
                    pred = project(cam,window.K)
                    e = np.linalg.norm(pred-xy,axis=1)
                    dep,d,sup,ok = ranges(cloud,xy,window.K,shape,r,t)
                    accept = ref_ok & ok & (cam[:,2]>.5)
                    err = abs(v[:,2]-d)
                    if save_plot and projection in ("fixed_pnp","vendor_zero",name+"_early_time","bad_control"):
                        overlay[projection] = (dep,pred,pnp_px)
                    views.append(dict(entry,arm=projection, pnp_inliers=int(n_inliers),
                                      reproj_px_frame_p50=float(np.median(pnp_px)) if len(xy) else None,
                                      candidate_reproj_px_frame_p50=float(np.median(e[ref_ok])) if ref_ok.any() else None,
                                      depth_n=int(accept.sum()),depth_frame_p50=(float(np.median(err[accept]))
                                                                              if accept.sum()>=20 else None),
                                      pnp_delta_angle_deg=abs(float(Rotation.from_matrix(r0.T@r).magnitude()*180/np.pi)),
                                      pnp_delta_translation_m=float(np.linalg.norm(t-t0))))
                    for p in range(len(xy)):
                        reason = ("reserved_visual_reprojection_gt3px_or_behind" if not ref_ok[p]
                                  else "candidate_landmark_behind" if cam[p,2]<=.5
                                  else "no_lidar_near_pixel" if not sup[p]
                                  else "lidar_spread_ge_25cm" if not ok[p] else "ok")
                        pixels.append(dict(split=label,sample=i,image=image,arm=projection,landmark=int(ids[p]),
                                           pixel_x=float(xy[p,0]),pixel_y=float(xy[p,1]),
                                           pnp_holdout_px=float(pnp_px[p]),candidate_px=float(e[p]),
                                           visual_z_m=float(v[p,2]),lidar_z_m=float(d[p]) if sup[p] else None,
                                           depth_abs_m=float(err[p]) if accept[p] else None,
                                           depth_status=reason))
            if save_plot and len(overlay)==4:
                rgb = cv2.imread(str(window.reference/"visual/images"/image))
                panels(out/f"{label}_{i:06d}.jpg",rgb,overlay,
                       ["fixed_pnp","vendor_zero",name+"_early_time","bad_control"],xy,shape)
                plotted.add(label)
    db.close()
    ledger(views,out/"heldout_views.csv")
    ledger(pixels,out/"heldout_pixels.csv")
    summary = calc_summary(views,pixels)
    json_save(out/"heldout_summary.json",summary)
    json_save(out/"inputs.json",{"source_sha256":checksum(Path(__file__)),
             "fit_sha256":checksum(args.fit), "db_sha256":checksum(source_db),
             "model_sha256":{str(p):checksum(p) for p in model_path.glob("*.bin")},
             "image_sha256":{i:checksum(window.reference/"visual/images"/i) for i in
                             sorted({r["image"] for r in views})}})
    return summary


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1)
    pc.set_random_seed(42)
    fit = json.loads(args.fit.read_text())
    for name in WINDOWS:
        summary = run(args,name,fit)
        key = "strict_time_and_space"
        for arm,result in summary[key].items():
            print(name,key,arm,result["frame_with_min_20_depth"],
                  result["median_frame_depth_error_m_p50_p90"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay",required=True,type=Path)
    p.add_argument("--fit",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    main(p.parse_args())
