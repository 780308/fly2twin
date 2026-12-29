"""Recount gallery-z sampling directly from sealed NPY arrays, using the standard library."""
import argparse
import array
import ast
import csv
import gzip
import hashlib
import itertools
import json
import math
import re
import struct
import sys
import zipfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def npy(blob):
    assert blob[:6]==b"\x93NUMPY" and tuple(blob[6:8]) in ((1,0),(2,0))
    offset=10 if blob[6]==1 else 12
    length=int.from_bytes(blob[8:offset],"little")
    header=ast.literal_eval(blob[offset:offset+length].decode("latin1"))
    assert not header["fortran_order"]
    return header,memoryview(blob)[offset+length:]


@lru_cache(maxsize=128)
def depth(root, image_id):
    header,buffer=npy((root/"z"/(image_id+".npy")).read_bytes())
    assert header["descr"]=="<f4" and header["shape"]==(480,640)
    return buffer.cast("f")


def copies(records):
    return {name:array.array("i") for name in records}


def readset(trace, dataset):
    paths=set()
    for line in trace.read_text(errors="replace").splitlines():
        if "O_WRONLY" in line or "O_DIRECTORY" in line:
            continue
        m=re.search(r"= \d+<(/[^>]+)>$",line)
        if m:
            path=Path(m[1])
            if path.is_relative_to(dataset):
                paths.add(path.relative_to(dataset).as_posix())
    return paths


def run(archive, server):
    assert sys.byteorder=="little" and array.array("i").itemsize==4
    study=archive/"study/phase15"
    rows=defaultdict(dict)
    with gzip.open(study/"evidence/tables/attempts.csv.gz","rt",newline="") as stream:
        for r in csv.DictReader(stream):
            group=tuple(r[k] for k in ("scene","run","split","tag"))
            slot=r["id"],int(r["rank"]),r["mode"]
            assert slot not in rows[group]
            rows[group][slot]=r
    counts=Counter();pairs_checked=Counter()
    for (scene,run_id,split,tag), records in rows.items():
        job_root=server/scene/run_id/split
        phase=next(iter(records.values()))["phase"]
        config=read(job_root/f"{phase}_jobs.json")
        manifest=next(j for j in config["jobs"] if j["label"]==tag)
        mdir=Path(manifest["match"])
        assert mdir==job_root/"match"/tag
        wroot=Path(config["world"]);arm=manifest["depth"]
        if arm=="W":
            aroot=wroot
        elif run_id=="replay_001":
            aroot=server.parent/"phase14_robot_view/icl/main_001/observe/dev"/("A_"+arm)/"gallery"
        else:
            aroot=server/scene/config["build"]/"observe"/arm/"gallery"
        meta=read(mdir/"index.json")
        data=mdir/"matches.npz"
        assert meta["matches_sha"]==digest(data.read_bytes())
        with zipfile.ZipFile(data) as z:
            p_header,pp=npy(z.read("points.npy"))
            _,counts_by_pair=npy(z.read("counts.npy"))
            _,slots=npy(z.read("slots.npy"))
            _,grid=npy(z.read("grid.npy"))
        assert p_header["descr"]=="<f8" and p_header["shape"][1]==5
        last=0
        for k,(n,s) in enumerate(zip(counts_by_pair.cast("q"),slots.cast("q"),strict=True)):
            q=meta["q"][k//5];g=meta["g"][s];rank=k%5+1
            p=pp[40*last:40*(last+n)]
            m=grid[last:last+n]
            last+=n
            cases={mode:r for (qid,j,mode),r in records.items() if q==qid and rank==j}
            assert all(v["g"]==g and v["match_sha"]==digest(p) for v in cases.values())
            masks=copies(cases)
            za=depth(aroot,g);zw=depth(wroot,g)
            grid_count=0;grid_coords=bytearray()
            for i,xy in enumerate(struct.iter_unpack("<5d",p)):
                u,v=math.floor(xy[2]+.5),math.floor(xy[3]+.5)
                assert 0<=u<640 and 0<=v<480
                az,wz=za[640*v+u],zw[640*v+u]
                av=az>0 and math.isfinite(az);wv=wz>0 and math.isfinite(wz)
                overlap=.5<=az<=6 and .5<=wz<=6
                near=0<wz<.5
                if av:
                    masks["native"].append(i)
                if "world" in masks:
                    if wv: masks["world"].append(i)
                    if overlap:
                        masks["common_A"].append(i); masks["common_W"].append(i)
                    if av or wv: masks["fill"].append(i)
                    if near: masks["near"].append(i)
                    if near and not av: masks["blind_only"].append(i)
                    if av or near: masks["fill_near"].append(i)
                    if m[i]:
                        grid_coords.extend(p[40*i:40*(i+1)])
                        if av: masks["grid"].append(grid_count)
                        grid_count+=1
            for mode,idx in masks.items():
                r=cases[mode]
                assert int(r["depth"])==len(idx) and r["index_sha"]==digest(idx)
                assert int(r["matches"])==(grid_count if mode=="grid" else n)
                assert r["used_sha"]==digest(grid_coords if mode=="grid" else p)
                counts[mode]+=1
            pairs_checked[run_id]+=1
        assert last==p_header["shape"][0] and last==len(grid)
    print("Direct raw RGB-only coordinate/candidate checks",sum(pairs_checked.values()),dict(pairs_checked))
    print("Direct source depth sampling and original-index hashes",sum(counts.values()),dict(counts))

    run=server/"room"
    for stage_name in ("build_001","rebuild_001"):
        current=run/stage_name; other="rebuild_001" if stage_name=="build_001" else "build_001"
        manifest=read(run/"prep_001/capture_001/M90/manifest.json")
        expected={"prep_001/capture_001/M90/manifest.json"}
        for row in manifest["frames"]:
            expected.update("prep_001/capture_001/M90/"+row[k] for k in ("rgb","depth"))
        processed=0
        for stage in ("build","package","validate","observe","quality"):
            dest=current/"_state"/stage/"M90.json"
            rec=read(dest);assert rec["status"]=="complete" and rec["exit"]==0 and not rec["resume"]
            assert not any("/"+other+"/" in str(i) for i in rec["parents"])
            trace=current/"_attempts"/rec["attempt"]/stage/"M90/open.trace"
            files=readset(trace,run)
            assert not any(f.startswith(other+"/") for f in files)
            if stage=="build":
                assert {f for f in files if f.startswith("prep_001/")}==expected
            if stage=="observe":
                assert {f for f in files if f.startswith("prep_001/")}=={
                    "prep_001/lists/gallery_low.json","prep_001/lists/confirm.json"}
            processed+=1
        print(stage_name,processed,"fresh stage receipts, independent parent bindings, read traces")
    for run_id,expected_build in (("formal_001","build_001"),("repeat_001","rebuild_001")):
        stage="confirm" if run_id=="formal_001" else "repeat"
        folder=run/run_id/"confirm"
        bundle=read(folder/(stage+"_jobs.json"));assert bundle["build"]==expected_build
        for job in bundle["jobs"]:
            tag=job["label"]
            mat=Path(job["match"]);sol=Path(job["solution"])
            assert mat.is_relative_to(folder) and sol.is_relative_to(folder)
            for worker in (mat/"pixels",sol/"pnp"):
                rec=read(worker/"audit.json");assert rec["exit"]==0 and not readset(worker/"opens",server)
            if job["intervene"]:
                receipt=read(folder/"receipts"/"intervene"/(tag+".json"))
                zpath=run/expected_build/"observe/M90/gallery/z"
                assert str(zpath) in receipt["inputs"]
        print(run_id,"jobs",len(bundle["jobs"]),"own anonymous workers and gallery-depth parent",expected_build)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("server",type=Path)
    a=p.parse_args()
    run(a.archive,a.server)
