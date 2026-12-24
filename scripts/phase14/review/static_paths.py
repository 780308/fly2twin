"""Independent three-state path counts and original-OBJ/TSDF/USD ray check for s3-07."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sys
import re

import numpy as np
from PIL import Image
from plyfile import PlyData
from pxr import Usd,UsdGeom

from scripts.phase14.review.freeze import REPO, read, git
from scripts.phase14.review.gaussian import sha


def check_split(physical,split):
    ref=read(physical/f"reference_{split}/result/reference.json")
    summary=read(physical/f"score_{split}/result/summary.json")
    arms={a:read(physical/f"{split}_{a}/result/predictions.json") for a in ("H","M90")}
    assert all(r["paths_sha256"]==ref["paths_sha256"] for r in arms.values())
    tables=defaultdict(Counter)
    danger=defaultdict(list)
    for i,r in enumerate(ref["paths"]):
        for radius in ("body","with_margin"):
            truth=r["reference"][radius]["status"]
            for arm,rows in arms.items():
                row=rows["paths"][i]
                assert all(r[k]==row[k] for k in ("id","start","goal","kind"))
                grid=row["grid"][radius]["status"]
                mesh=row["loaded_collision"][radius]["status"]
                combo="BLOCKED" if "BLOCKED" in (grid,mesh) else "PASS" if grid==mesh=="PASS" else "UNKNOWN"
                assert combo==row["combined"][radius]["status"]
                for component,pred in (("combined",combo),("grid",grid),("loaded_collision",mesh)):
                    tables[r["kind"],radius,arm,component][truth,pred]+=1
                if truth=="BLOCKED" and combo=="PASS":
                    danger[r["kind"],radius,arm].append(r["id"])
    output={}
    for (kind,radius,arm,mode),cells in tables.items():
        metrics=summary["metrics"][kind][radius][mode]["arms"][arm]
        # Every joint cell and both error denominators are checked before pooling.
        assert all(n==cells[tuple(reversed(key.split(":")))] for key,n in metrics["joint"].items())
        n=sum(cells.values())
        allowed=sum(v for (t,p),v in cells.items() if t=="PASS")
        blocked=sum(v for (t,p),v in cells.items() if t=="BLOCKED")
        for key,num,den in [("false_pass",cells["BLOCKED","PASS"],blocked),("false_blocked",cells["PASS","BLOCKED"],allowed),
                            ("unknown_all",sum(v for (t,p),v in cells.items() if p=="UNKNOWN"),n)]:
            assert metrics[key]["numerator"]==num and metrics[key]["denominator"]==den
        if mode=="combined":
            output[f"{kind}/{radius}/{arm}"]=dict(n=n,true_blocked=blocked,true_pass=allowed,unknown_truth=n-blocked-allowed,
                false_pass=cells["BLOCKED","PASS"],false_blocked=cells["PASS","BLOCKED"],unknown=metrics["unknown_all"]["numerator"],
                false_pass_ids=danger[kind,radius,arm])
    return output


def coord_on_triangles(triangles,point,axis):
    # Barycentric intersection with the line parallel to one axis, using the
    # other two coordinates for an independent 2-D containment check.
    a,b,c=triangles.transpose(1,0,2)
    dims=[i for i in (0,1,2) if i!=axis]
    u=(b-a)[:,dims]
    v=(c-a)[:,dims]
    w=point[dims]-a[:,dims]
    det=u[:,0]*v[:,1]-u[:,1]*v[:,0]
    ix=np.flatnonzero(abs(det)>1e-15)
    s=(w[ix,0]*v[ix,1]-w[ix,1]*v[ix,0])/det[ix]
    t=(u[ix,0]*w[ix,1]-u[ix,1]*w[ix,0])/det[ix]
    good=(s>=-1e-9)&(t>=-1e-9)&(s+t<=1+1e-9)
    j=ix[good]
    return a[j,axis]+s[good]*(b[j,axis]-a[j,axis])+t[good]*(c[j,axis]-a[j,axis])


def old_surface(old):
    vertices,faces,meta=[],[],[]
    group=material=None
    with (old/"icl/reference_001/raw/living-room.obj").open() as f:
        for line in f:
            fields=line.split()
            if not fields: continue
            if fields[0]=="v": vertices.append(list(map(float,fields[1:4])))
            if fields[0] in ("g","o"): group=fields[1]
            if fields[0]=="usemtl": material=fields[1]
            if fields[0]=="f":
                faces.append([int(x.split("/")[0])-1 for x in fields[1:]])
                meta.append((group,material))
    matrix=np.array(read(old/"icl/run_001/survey/world.json")["world_from_global"]) @ np.array(read(REPO/"study/phase13/physical/icl_obj_basis.json")["global_from_obj"])
    xyz=np.array(vertices)@matrix[:3,:3].T+matrix[:3,3]
    assert len(faces[865])==4 and meta[865][1]=="rug"
    triangles=[]
    floors=[]
    for i,poly in enumerate(faces):
        if i!=865 and meta[i][1]!="room_floor":
            continue
        dest=triangles if i==865 else floors
        for j in range(1,len(poly)-1):
            dest.append(xyz[[poly[0],poly[j],poly[j+1]]])
    return np.array(triangles),np.array(floors)


def mounted_sources(physical,run,arm):
    folder=physical/f"build_{arm}"
    launch=read(folder/"launch.json")
    declared={Path(k).resolve():v for k,v in launch["data_read_only"].items()}
    allowed={run/f"inputs/{arm}",run/f"build/{arm}/survey"}
    assert all(any(p.is_relative_to(d) for d in allowed) for p in declared)
    expected={Path(v).as_posix() for k,v in declared.items() if k.suffix==".png"}
    opened=set()
    for line in (folder/"opens.log").open():
        if "O_DIRECTORY" in line: continue
        m=re.search(r'"(/inputs/[^"]+\.png)".* = [0-9]+',line)
        if m: opened.add(m[1])
    assert len(expected)==724 and expected==opened
    return dict(mounted_inputs=len(declared),rgbd_image_opens=len(opened),trace_sha256=sha(folder/"opens.log"))


def witness(physical,run,old):
    raw_rug,raw_floor=old_surface(old)
    row=next(p for p in read(physical/"reference_regression/result/reference.json")["paths"] if p["id"]=="s3-07")
    start=np.array(row["start"])
    goal=np.array(row["goal"])
    assert np.allclose(goal-start,[0,.4,0],atol=1e-9)
    targets=[]
    raw_heights=[]
    for off in [-.050,-.025,0,.025,.050]:
        ray=start+[off,0,.005]
        hits=coord_on_triangles(raw_rug,ray,1)
        forward=hits[(hits>=start[1])&(hits<=goal[1])]
        assert len(forward)
        p=ray.copy();p[1]=forward.min()
        floor=coord_on_triangles(raw_floor,p,2)
        assert len(floor) and floor.max()<p[2]
        targets.append(p);raw_heights.append(float(p[2]-floor.max()))
    xyz=np.array(targets)
    authored=read(physical/"witness_s3-07_r02/result/witness.json")
    np.testing.assert_allclose(xyz,[s["world_xyz_m"] for s in authored["samples"]],atol=2e-7,rtol=0)
    result={}
    for arm in ("H","M90"):
        folder=physical/f"build_{arm}/result"
        source=run/f"build/{arm}/survey/registered_rgbd_tsdf.ply"
        ply=PlyData.read(source)
        verts=np.column_stack([ply["vertex"][v] for v in ("x","y","z")])
        triangles=verts[np.stack(ply["face"]["vertex_indices"])].astype(float)
        stage=Usd.Stage.Open(str(folder/"measured_collision.usdc"))
        collider=stage.GetPrimAtPath("/World/Collision/MeasuredObstacles")
        np.testing.assert_array_equal(np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(collider)),np.eye(4))
        index=np.array(collider.GetAttribute("faceVertexIndices").Get()).reshape(-1,3)
        colliders=np.array(collider.GetAttribute("points").Get())[index].astype(float)
        hits={}
        for kind,tris in (("pre_filter_tsdf",triangles),("loaded_obstacle_usd",colliders)):
            hits[kind]=[]
            for x in xyz:
                intersect=coord_on_triangles(tris,x,1)
                viable=intersect[(intersect>=start[1])&(intersect<=goal[1])]
                hits[kind].append(None if not len(viable) else float(viable.min()-start[1]))
        manifest=read(run/f"inputs/{arm}/manifest.json")
        support=np.zeros(5,dtype=int)
        for frame in manifest["frames"]:
            pose=np.array(frame["c2w"])
            camera=(xyz-pose[:3,3])@pose[:3,:3]
            k=np.array(frame["K"])
            uv=np.rint((camera @ k.T)[:,:2]/camera[:,2:]).astype(int)
            use=(camera[:,2]>=.5)&(camera[:,2]<=6.) & (uv>=0).all(1) & (uv<[640,480]).all(1)
            if use.any():
                with Image.open(run/"inputs"/arm/frame["depth"]) as im:
                    z=np.array(im)[uv[use,1],uv[use,0]]/5000.
                support[use]+=(z>0)&(abs(z-camera[use,2])<=.025)
        prior=read(physical/f"trace_s3-07_{arm}_r02/result/trace.json")
        assert support.sum()==prior["tolerance_counts_m"]["0.025"]["support_votes"]
        assert all(sum(v is not None for v in hits[k])==prior["finite_ray_hits"][k]["path_hit"] for k in hits)
        result[arm]=dict(finite_ray_hits_m=hits,support_votes_2_5cm_by_point=support.tolist(),
                         original_tsdf_sha256=sha(source),loaded_collider_sha256=sha(folder/"measured_collision.usdc"),
                         source_access=mounted_sources(physical,run,arm))
    return dict(original_face_id_zero_based=865,material="rug",world_hits_m=xyz.tolist(),
                height_above_local_OBJ_floor_m=raw_heights,arms=result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    work=REPO.parent/"fly2twin_work"
    phys=work/"phase14_robot_view/icl/physical_formal_001"
    report={s:check_split(phys,s) for s in ("dev","regression")}
    report["s3-07"]=witness(phys,phys.parent/"main_001",work/"phase13_real2sim")
    report.update(status="PASS",version=git("rev-parse","HEAD").decode().strip(),review_sha256=sha(Path(__file__)),
                  checked_utc=datetime.now(timezone.utc).isoformat(),python=sys.version.split()[0],usd=Usd.GetVersion(),
                  command=shlex.join([sys.executable,"-B","-m","scripts.phase14.review.static_paths",str(args.out)]),cwd=str(REPO))
    args.out.write_text(json.dumps(report,indent=2)+"\n")
    print(report["regression"]["legacy_regression/with_margin/M90"],report["s3-07"]["height_above_local_OBJ_floor_m"])


if __name__=="__main__": main()
