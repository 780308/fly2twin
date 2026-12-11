"""Inspect annotated held-out wall/floor joints and a doorway silhouette."""
import argparse
from pathlib import Path
import json

import cv2
import numpy as np

from audit_clock import json_save
from structure import Window, poses, project, pct

# RGB-only regions from three frozen holdouts, undistorted 640x480 pixel coordinates.
ANNOTATIONS = (
    ("high", 537, "wall_floor", [[130,465],[223,358]], [[161,180,224,298],[197,393,299,457]]),
    ("high", 537, "left_doorjamb", [[151,25],[128,420]], []),
    ("high", 582, "backwall_floor", [[266,373],[307,373]], [[267,248,308,358],[207,391,314,467]]),
    ("low", 592, "rightwall_floor", [[516,222],[631,251]], [[528,107,611,176],[494,278,620,323]]),
)


def plane(x, seed):
    rng = np.random.default_rng(seed)
    if len(x) < 30:
        return None
    triplets = x[rng.integers(len(x), size=(120,3))]
    n = np.cross(triplets[:,1]-triplets[:,0],triplets[:,2]-triplets[:,0])
    n /= np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
    d = np.sum(n*triplets[:,0],axis=1)
    dist = abs(x@n.T-d)
    valid = (dist < .025) & (np.linalg.norm(n,axis=1)>.99)
    ok = valid[:,np.argmax(valid.sum(axis=0))]
    if ok.sum() < max(25,len(x)*.5):
        return None
    support = x[ok]
    c = support.mean(axis=0)
    _, _, v = np.linalg.svd(support-c,full_matrices=False)
    return v[-1], c@v[-1], len(support), pct(abs((support-c)@v[-1])), support


def residual(uv, line):
    a,b = np.asarray(line)
    normal = np.array([a[1]-b[1],b[0]-a[0]])/np.linalg.norm(b-a)
    return abs((uv-a) @ normal)


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    fit = json.loads(args.fit.read_text())
    results = []
    for label in ("high","low"):
        w = Window(args.replay,label)
        for name,i,structure,line,rois in ANNOTATIONS:
            if name != label:
                continue
            ns = int(w.rows[i]["header_ns"])
            assert w.rows[i]["spatial_fit"]=="False" and i>=420
            zero = np.zeros(7)
            r,t = poses(w.tr,np.array([ns]),w.vendor,zero)
            b_r,b_t = r[0],t[0]
            image = cv2.imread(str(w.reference/"visual/images"/w.rows[i]["image"]))
            cloud = w.cloud(ns,half=1_600_000_000)
            camera = (cloud-b_t)@b_r
            xy = project(camera,w.K)
            info = dict(window=name, frame=i, structure=structure, line=line, rois=rois)
            a,b = np.array(line)
            if rois:
                masks = [(camera[:,2]>.5)&(xy[:,0]>=x0)&(xy[:,0]<x1)&(xy[:,1]>=y0)&(xy[:,1]<y1)
                         for x0,y0,x1,y1 in rois]
                planes = [plane(cloud[m],i+j) for j,m in enumerate(masks)]
                info["plane_counts"] = [int(m.sum()) for m in masks]
                if any(p is None for p in planes):
                    results.append(dict(info,status="insufficient_plane_consensus"))
                    continue
                N = np.stack([p[0] for p in planes])
                offset = np.array([p[1] for p in planes])
                cross = np.cross(*N)
                cross /= max(np.linalg.norm(cross),1e-12)
                origin = np.linalg.lstsq(N,offset,rcond=None)[0]
                info["plane_inliers"] = [p[2] for p in planes]
                info["plane_flatness_m"] = [p[3] for p in planes]
                info["normals_abs_dot"] = abs(float(N[0]@N[1]))
                if info["normals_abs_dot"]>.25:
                    results.append(dict(info,status="non_orthogonal_surfaces"))
                    continue
                rays = np.c_[np.stack([a,b]),[1,1]]@np.linalg.inv(w.K).T@b_r.T
                world_range = [np.linalg.lstsq(np.stack([cross,-ray],axis=1),b_t-origin,rcond=None)[0][0]
                               for ray in rays]
                world = origin+np.linspace(*world_range,40)[:,None]*cross
                # Extrapolation from ROI interiors to the joint is explicit.
                near_dist = [float(np.median(np.min(np.linalg.norm(world[:,None]-p[4][None],axis=2),axis=1)))
                             for p in planes]
                info["joint_to_measured_plane_sample_m"] = near_dist
            else:
                # This thin structure is a silhouette. Select fixed foreground candidates
                # around the annotated side in baseline coordinates, keeping their 3-D identities.
                sample,*_ = w.sample(i)
                if sample is None:
                    results.append(dict(info,status="insufficient_depth_jump_samples"))
                    continue
                uv = project((sample.points-b_t)@b_r,w.K)
                keep = (residual(uv,line)<35)&(uv[:,1]>55)&(uv[:,1]<415)
                world = sample.points[keep]
                if len(world)<8:
                    results.append(dict(info,status="insufficient_depth_jump_candidates",
                                        candidates=len(world)))
                    continue
            arms = {"vendor":zero,
                    "early":np.array(fit[name]["early"]["best"]["True"]["x"]),
                    "late":np.array(fit[name]["late"]["best"]["True"]["x"])}
            panels = []
            for arm,x in arms.items():
                r,t = poses(w.tr,np.array([ns]),w.vendor,x)
                local = (world-t[0])@r[0]
                uv = project(local,w.K)
                frame = image.copy()
                cv2.line(frame,tuple(a),tuple(b),(20,210,255),2)
                for u,v in uv:
                    if 0<=u<640 and 0<=v<480:
                        cv2.circle(frame,(round(u),round(v)),2,(255,255,30),-1)
                info[arm] = {"point_to_rgb_line_px_p50_p90":pct(residual(uv,line)),
                             "z_m_p50_p90":pct(local[:,2]), "points":len(uv)}
                cv2.putText(frame,arm,(35,35),cv2.FONT_HERSHEY_SIMPLEX,.8,(50,240,255),2)
                panels.append(frame)
            cv2.imwrite(str(args.out/f"{name}_{i}_{structure}.jpg"),np.hstack(panels))
            results.append(dict(info,status="ok"))
    json_save(args.out/"surfaces.json",results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay",required=True,type=Path)
    p.add_argument("--fit",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    run(p.parse_args())
