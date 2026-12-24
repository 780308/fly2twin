"""Independently back-project two diagnostic views and tally the actual depth observations."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shlex
import sys

import numpy as np
import open3d as o3d
from PIL import Image

from scripts.phase14.review.main_table import REPO,rows,sha


def run_review():
    run=REPO.parent/"fly2twin_work/phase14_robot_view/icl/main_001"
    ev=REPO/"study/phase14/evidence/mechanism"
    sites=json.loads((ev/"sites.json").read_text())["observations"]
    refs={v["id"]:v for v in json.loads((run/"capture/dev/data/manifest.json").read_text())["frames"]}
    report_rows={(r["asset"],r["id"]):r for r in rows(ev/"support.csv")}
    points=[];spans={};sample={};out={}
    for key,data in sites.items():
        val=refs[key];transform=np.array(val["c2w"]);K=np.array(val["K"]);depth=np.load(run/"capture/dev/data"/val["z"])
        y,x=np.mgrid[4:480:8,4:640:8];z=depth[y,x];ok=np.isfinite(z)&(z>0)
        cam=np.stack([(x-K[0,2])*z/K[0,0],(y-K[1,2])*z/K[1,1],z],axis=-1)
        ps=cam[ok]@transform[:3,:3].T+transform[:3,3]
        spans[key]=slice(sum(map(len,points)),sum(map(len,points))+len(ps))
        u,v=data["xy_pixel"];sample[key]=int(np.flatnonzero((x[ok]==u)&(y[ok]==v))[0])+spans[key].start
        points.append(ps)
    all_xyz=np.concatenate(points)
    for key,data in sites.items(): assert np.max(abs(all_xyz[sample[key]]-data["xyz_m"]))<1e-8
    for tag in ("H","M90"):
        root=run/f"inputs/{tag}"
        cams=json.loads((root/"manifest.json").read_text())["frames"];tally=np.zeros((len(all_xyz),9),dtype=int)
        for val in cams:
            p=np.array(val["c2w"]);K=np.array(val["K"])
            xyz=(all_xyz-p[:3,3])@p[:3,:3];z=xyz[:,2]
            projection=xyz@K.T
            with np.errstate(divide="ignore",invalid="ignore"):
                u,v=(projection[:,:2]/z[:,None]).T
            fov=(z>0)&(u>=-.5)&(u<639.5)&(v>=-.5)&(v<479.5)
            measurable=(z>=.5)&(z<=6.)
            tally[~fov,0]+=1;tally[fov&~measurable,1]+=1
            which=np.flatnonzero(fov&measurable)
            assert sha(root/val["depth"])==val["sha256"]["depth"]
            image=np.asarray(Image.open(root/val["depth"]))
            reading=image[np.rint(v[which]).astype(int),np.rint(u[which]).astype(int)]/5000.
            valid=(reading>=.5)&(reading<=6.)
            diff=reading-z[which]
            high=abs(diff)<=.05
            tally[which]+=np.column_stack([np.zeros((len(which),2)),~valid,valid&(diff<-.05),valid&(diff>.05),valid&high,
                                          valid&(abs(diff)<=.025),valid&(abs(diff)<=.10),valid&high&(val["height_m"]==.18)]).astype(int)
        mesh=o3d.io.read_triangle_mesh(str(run/f"build/{tag}/survey/registered_rgbd_tsdf.ply"))
        scene=o3d.t.geometry.RaycastingScene(nthreads=2)
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        distances=scene.compute_distance(o3d.core.Tensor(all_xyz.astype(np.float32)),nthreads=2).numpy()
        assert np.all(tally[:,:6].sum(axis=1)==362)
        for key,s in spans.items():
            r=report_rows["A_"+tag,key];target=sites[key]["inputs"][tag]
            fov,rng,zero,occ,conf,agree,strict,loose,low=tally[s].T;near=distances[s]<=.05
            vals={"points":len(agree),"behind_only":int(((occ>0)&(conf+agree==0)).sum()),"multi":int((agree>=3).sum()),
                  "multi_and_near":int((near&(agree>=3)).sum()),"near_surface":int(near.sum()),"low_multi":int((low>=3).sum())}
            assert vals=={k:int(r[k]) for k in vals}
            i=sample[key]
            found=dict(zip(("outside_fov","outside_range","no_depth","occluded","conflict","support","within_25mm",
                            "within_100mm","supported_low"),[int(v) for v in tally[i]]))
            assert found==target["votes"] and abs(float(distances[i])-target["distance_to_TSDF_m"])<2e-6
            out[key+"/"+tag]=dict(grid=vals,pixel=sites[key]["xy_pixel"],votes=found,mesh_nearest_m=float(distances[i]))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);args=p.parse_args()
    answer=dict(positions=run_review(),status="PASS",checked_utc=datetime.now(timezone.utc).isoformat(),numpy=np.__version__,
                open3d=o3d.__version__,python=sys.version.split()[0],cwd=str(REPO),reviewer_sha256=sha(Path(__file__)),
                command=shlex.join([sys.executable,"-B","-m","scripts.phase14.review.lesson_support",str(args.out)]))
    args.out.write_text(json.dumps(answer,indent=2,allow_nan=False)+"\n")
    print(answer["positions"]["dev0_00_h018/M90"])
