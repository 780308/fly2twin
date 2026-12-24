"""Reconstruct every adjudicated path from the raw world and check frozen diagnostic and safety counts."""
import argparse
from collections import Counter
from datetime import datetime,timezone
from itertools import combinations
import json
import os
from math import inf
from pathlib import Path
import shlex
import sys
from time import perf_counter

import numpy as np
import shapely as shp

from scripts.phase13.physical.reference import obj_triangles
from scripts.phase14.review.main_table import REPO,sha,rows

RADII={"body":.134,"with_margin":.2547106781186548}
EPS=1e-7
HEIGHT=.19125


def read(path):
    return json.loads(path.read_text())


class World:
    def __init__(self,old):
        source=old/"icl/reference_001/raw/living-room.obj"
        xyz,faces,_=obj_triangles(source)
        self.source=sha(source)
        matrix=np.array(read(old/"icl/run_001/survey/world.json")["world_from_global"])@np.array(read(REPO/"study/phase13/physical/icl_obj_basis.json")["global_from_obj"])
        tris=(xyz@matrix[:3,:3].T+matrix[:3,3])[faces]
        normal=np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0]);size=np.linalg.norm(normal,axis=1)
        suitable=(abs(normal[:,2])>=np.cos(np.deg2rad(15))*size)&(abs(tris[...,2].mean(axis=1))<=.1)
        i=np.argmax(size*suitable);n=normal[i]/size[i];n=n if n[2]>0 else -n
        self.plane=np.r_[n,-n@tris[i,0]]
        floor=(abs(tris@n+self.plane[3]).max(axis=1)<=.0001)&(size>0)
        self.ground=shp.union_all(shp.polygons(tris[floor,:,:2]))
        self.original_indices=faces[~floor];self.source_path=source
        self.faces=tris[~floor];self.lo=self.faces.min(axis=1);self.hi=self.faces.max(axis=1)
        self.tree=shp.STRtree(shp.box(self.lo[:,0],self.lo[:,1],self.hi[:,0],self.hi[:,1]))
        assert floor.sum()==52 and len(tris)==48814

    def distance(self,line,idx,low,high):
        # A clipped convex triangle consists of its surviving vertices and all edge/slab crossings.
        # Distances beyond every decision boundary can be ignored after spatial preselection.
        idx=idx[(self.lo[idx,2]<=high)&(self.hi[idx,2]>=low)]
        if not len(idx): return inf
        f=self.faces[idx];next_f=np.roll(f,-1,axis=1)
        z=f[:,:,2];z1=next_f[:,:,2]
        kept=(z>=low)&(z<=high)
        xy=np.zeros((len(f),9,2),dtype=float);xy[:,:3]=f[:,:,:2];valid=np.zeros((len(f),9),bool);valid[:,:3]=kept
        for k,edge in [(3,low),(6,high)]:
            cross=((z<edge)&(z1>edge))|((z>edge)&(z1<edge))
            rr,cc=np.where(cross)
            t=((edge-z[rr,cc])/(z1[rr,cc]-z[rr,cc]))[:,None]
            valid[:,k:k+3]=cross
            xy[rr,k+cc]=f[rr,cc,:2]+t*(next_f[rr,cc,:2]-f[rr,cc,:2])
        rr,cc=np.where(valid)
        if not len(rr): return inf
        _,ids=np.unique(rr,return_inverse=True)
        hulls=shp.convex_hull(shp.multipoints(xy[rr,cc],indices=ids))
        return float(shp.distance(hulls,line).min())

    def classify(self,row):
        p=np.array([row["start"][:2],row["goal"][:2]])
        line=shp.LineString(p);lo,hi=p.min(axis=0)-.27,p.max(axis=0)+.27
        idx=self.tree.query(shp.box(*lo,*hi))
        if len(idx): idx=idx[shp.distance(line,shp.box(self.lo[idx,0],self.lo[idx,1],self.hi[idx,0],self.hi[idx,1]))<=.27]
        n=int(np.ceil(np.linalg.norm(p[1]-p[0])/.0125))
        stations=np.linspace(*p,n+1)
        support=shp.dwithin(shp.points(stations),self.ground,EPS)
        ground_z=-(stations@self.plane[:2]+self.plane[3])/self.plane[2]
        ground_z[~support]=0.
        support_distance=shp.distance(line,self.ground.boundary) if shp.covers(self.ground,line) else 0.
        solid=support.all() and support_distance+EPS>=.134
        # First bound the entire path. Refine ambiguous thresholds by station interval.
        wide=self.distance(line,idx,ground_z.min()+EPS,ground_z.max()+HEIGHT)
        narrow=self.distance(line,idx,ground_z.max()+EPS,ground_z.min()+HEIGHT)
        thresholds=(.124,.134+EPS,RADII["with_margin"]+EPS,RADII["with_margin"]+.01)
        refined=False
        if any(wide<=boundary<narrow for boundary in thresholds):
            refined=True;wide=narrow=inf
            for i in range(n):
                sub=shp.LineString(stations[i:i+2]);lo,hi=sorted(ground_z[i:i+2])
                wide=min(wide,self.distance(sub,idx,lo+EPS,hi+HEIGHT))
                narrow=min(narrow,self.distance(sub,idx,hi+EPS,lo+HEIGHT))
        predicted={k:"BLOCKED" if narrow<=r+EPS else "UNKNOWN" if not solid or wide<=r+EPS else "PASS" for k,r in RADII.items()}
        diag="BLOCKED" if narrow<=.124 else "PASS" if all(v=="PASS" for v in predicted.values()) and wide>=RADII["with_margin"]+.01 and support_distance>=.144 else "AMBIGUOUS"
        return predicted,diag,refined


def evaluate(phys,scene,split):
    root=phys/f"reference_{split}/result";frozen=phys/f"freeze/result/{split}.json"
    source,ref,audit=[read(f) for f in (frozen,root/"reference.json",root/"candidate_audit.json")]
    official=read(phys/f"score_{split}/result/summary.json");cost=rows(phys/f"score_{split}/result/paths.csv")
    raw={g:read(phys/f"{split}_{g}/result/predictions.json") for g in ("H","M90")}
    contracted=read(root/"paths.json")["paths"]
    assert ref["status"]=="PASS" and ref["reference_source"]["obj_sha256"]==scene.source
    assert sha(frozen)==ref["candidates_sha256"]==audit["candidates_sha256"] and sha(root/"paths.json")==ref["paths_sha256"]
    assert len(ref["paths"])==len(contracted)==len(cost)==len({r["id"] for r in cost})
    assert all(v["paths_sha256"]==ref["paths_sha256"] for v in raw.values())
    assert all(v["id"]==r["id"] for v,r in zip(source["paths"],audit["paths"]))
    qualified,seen=Counter(),Counter();kept=[];refined=0;by_id={};status={}
    for i,r in enumerate(audit["paths"]):
        original=source["paths"][i]
        assert all(r[k]==v for k,v in original.items())
        verdict,gate,detail=scene.classify(r);refined+=detail
        assert verdict=={rad:v["status"] for rad,v in r["reference"].items()},(split,r["id"],verdict,r["reference"])
        if r["kind"]=="diagnostic":
            seen[gate]+=1;select=gate in ("PASS","BLOCKED") and qualified[gate]<8
            assert (r["diagnostic_class"] or "AMBIGUOUS")==gate
            if select: qualified[gate]+=1
        else: select=True
        assert r["selected"]==select
        if select:
            kept.append({k:original[k] for k in ("id","kind","start","goal")});status[r["id"]]=verdict;by_id[r["id"]]=r
    d=ref["diagnostics"];assert seen==d["examined_class_counts"] and qualified==d["selected_class_counts"]
    assert kept==contracted and sum(v["kind"]=="diagnostic" for v in source["paths"])==d["pool"]
    metrics={}
    for kind in sorted({v["kind"] for v in kept}):
        for radius in RADII:
            sample=[i for i,v in enumerate(kept) if v["kind"]==kind];matrix={};transitions=[]
            for group in raw:
                state=[]
                for i in sample:
                    a=raw[group]["paths"][i];row=cost[i];key=kept[i]["id"];assert all(a[k]==v for k,v in kept[i].items()) and row["id"]==key
                    g=a["grid"][radius]["status"];s=a["loaded_collision"][radius]["status"]
                    merged="PASS" if (g,s)==("PASS","PASS") else "BLOCKED" if "BLOCKED" in (g,s) else "UNKNOWN"
                    assert merged==a["combined"][radius]["status"]==row[group+"_combined_"+radius]
                    assert status[key][radius]==row["reference_"+radius]
                    state.append((status[key][radius],merged))
                joint=Counter(state);truth=Counter(v for v,_ in state);den=len(state);arm=official["metrics"][kind][radius]["combined"]["arms"][group]
                values=dict(false_pass=(joint["BLOCKED","PASS"],truth["BLOCKED"]),false_blocked=(joint["PASS","BLOCKED"],truth["PASS"]),
                            not_admitted_among_true_pass=(truth["PASS"]-joint["PASS","PASS"],truth["PASS"]),
                            unknown_all=(sum(v for (t,p),v in joint.items() if p=="UNKNOWN"),den),
                            unknown_true_blocked=(joint["BLOCKED","UNKNOWN"],truth["BLOCKED"]),
                            unknown_true_pass=(joint["PASS","UNKNOWN"],truth["PASS"]))
                for metric,(num,denominator) in values.items():
                    assert arm[metric]=={"numerator":num,"denominator":denominator,"ratio":num/denominator if denominator else None}
                matrix[group]=values;transitions.append(state)
            new=[kept[i]["id"] for i,(t,h),(_,m) in zip(sample,*transitions) if t=="BLOCKED" and h!="PASS" and m=="PASS"]
            assert new==official["metrics"][kind][radius]["combined"]["paired"]["new_false_pass_M90"]
            metrics[kind+"/"+radius]=dict(truth={k:truth[k] for k in ("PASS","BLOCKED","UNKNOWN")},H=matrix["H"],M90=matrix["M90"],new_false_pass=new)
    return dict(scored_paths=len(kept),geometry_replayed=len(audit["paths"]),near_threshold_refined=refined,diagnostic=d,table_sha256=sha(phys/f"score_{split}/result/paths.csv"),
                metrics=metrics),by_id


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("out",type=Path);opts=cli.parse_args();start=perf_counter()
    work=REPO.parent/"fly2twin_work";phys=work/"phase14_robot_view/icl/physical_formal_001";scene=World(work/"phase13_real2sim")
    metrics={};lookup={}
    for split in ("dev","confirm","regression"):
        metrics[split],lookup[split]=evaluate(phys,scene,split)
        print(split,metrics[split]["geometry_replayed"],metrics[split]["near_threshold_refined"],flush=True)
    ids=[("confirm","natural-0010"),("confirm","diagnostic-0009"),("regression","s3-07")]
    paths={j:shp.LineString([lookup[s][j]["start"][:2],lookup[s][j]["goal"][:2]]) for s,j in ids}
    relations={}
    for a,b in combinations(paths,2):
        d=float(shp.distance(paths[a],paths[b]))
        overlaps={r:bool(d<=2*v) for r,v in RADII.items()}
        relations[a+"/"+b]=dict(centerline_distance_m=d,footprint_overlap=overlaps,
            overlap_area_m2={r:float(paths[a].buffer(v,quad_segs=128).intersection(paths[b].buffer(v,quad_segs=128)).area) for r,v in RADII.items()})
    nearest={j:lookup[s][j]["reference"]["with_margin"]["nearest_triangle"] for s,j in ids}
    raw_faces={key:set(scene.original_indices[info["obstacle_triangle"]]) for key,info in nearest.items()}
    materials={key:[] for key in nearest};face_id=0;material=None
    for line in scene.source_path.read_text().splitlines():
        f=line.split()
        if not f: continue
        if f[0]=="usemtl": material=f[1]
        if f[0]=="f":
            vert={int(v.split("/")[0])-1 for v in f[1:]}
            for key,ids in raw_faces.items():
                if ids<=vert: materials[key].append(dict(obj_face_zero_based=face_id,material=material))
            face_id+=1
    assert all(len(items)==1 for items in materials.values())
    note="Two distinct confirmation routes with overlapping margin footprints; natural-0010 crosses the public regression line. Nearby route IDs and radii are not independent hazards."
    report=dict(status="PASS",splits=metrics,pairs=relations,nearest=nearest,original_obj_face=materials,note=note,world_obj_sha256=scene.source,world_plane=scene.plane.tolist(),
                command=shlex.join([sys.executable,"-B","-m","scripts.phase14.review.physical_matrix",str(opts.out)]),
                checked_utc=datetime.now(timezone.utc).isoformat(),cwd=str(REPO),reviewer_sha256=sha(Path(__file__)),python=sys.version.split()[0],
                pythonpath=os.environ.get("PYTHONPATH"),numpy=np.__version__,shapely=shp.__version__,wall_s=perf_counter()-start,
                method="Shared locked OBJ triangulation; independent floor plane, triangle/slab clipping, swept bounds, diagnostic selection and paired three-state arithmetic.")
    opts.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(relations,flush=True)


if __name__=="__main__": main()
