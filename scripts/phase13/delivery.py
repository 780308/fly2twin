"""Group the signed Phase XIII server products. Inspect hashes without loading external file formats."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tarfile

STUDY = Path(__file__).resolve().parents[2]/"study/phase13"
RUNS = {"fr1":"run_002","fr3":"run_001","icl":"run_001"}


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text())


def checked(root, rel):
    if Path(rel).is_absolute() or ".." in Path(rel).parts or any(c in str(rel) for c in "\n\r\\"):
        raise ValueError(f"Unsafe asset name {rel}")
    p=root/rel
    if p.resolve(strict=True) != p or not p.is_file():
        raise ValueError(f"Not a regular, non-symlink file: {p}")
    return p


def groups(w):
    for row in read(STUDY/"runs.json")["downloads"]:
        yield "archives_"+Path(row["path"]).name.split(".")[0], [row["path"]]
    yield "reference", ["icl/reference_001/raw/living-room.obj"]
    for scene,run in RUNS.items():
        base=f"{scene}/{run}"
        folder=w/base
        for arm in ("A",) if scene=="icl" else ("A","B"):
            receipt=read(folder/arm/"scene/package_receipt.json")
            for key,h in receipt["sha256"].items():
                if sha(folder/arm/"scene"/key)!=h:
                    raise ValueError(f"Package changed: {base}/{arm}/{key}")
            yield scene+"_"+arm, [f"{base}/{arm}/{name}" for name in ("scene","readback.json","first.png","first_z_m.npy")]
        yield scene+"_metric", [base+"/"+p for p in ("survey","navigation/map","queries")]
        if scene=="icl":
            continue
        yield scene+"_H2", [base+"/train/model/export",base+"/train/model/identity.json",base+"/survey/survey.npz"]
        yield scene+"_optimizer", [base+"/train/fit"]
        yield scene+"_scores", [base+"/score_dev"]+([base+"/score_confirm"] if scene=="fr3" else [])
        for split in (["gallery","dev","motion"] if scene=="fr1" else ["gallery","dev","confirm"]):
            yield scene+"_"+split, [base+"/"+split+"_"+a for a in "ABC"]+[
                base+("/onboard" if split=="motion" else "/poses_"+split)]
        yield scene+"_VR", [f"vr/{scene}_001/c_{name}" for name in
                          (["gallery","dev","views"] if scene=="fr1" else ["gallery","dev","confirm"])]
    yield "fr1_drive", ["fr1/run_002/"+k for k in ("dry","dry_B","paired_physics")]
    yield "movies", ["fr1/film_001","fr1/film_share_001"]
    yield "fr3_conflict", ["fr3/ray_case_001","physical/oriented_001/attempt_003"]
    yield "new_drives", ["physical/wheel_002","physical/low_views_001","physical/visibility_001"]
    yield "D", ["habitat/run_001/"+k for k in ("tum_dev","fr3_dev","icl_dev","tum_rgbd","local_review")]
    yield "D_comparison", ["physical/admission_001"]
    yield "synchrony", ["vr/fr1_sync_001/sync_readback.json","vr/fr1_sync_001/requests","vr/fr1_sync_001/replies"]
    yield "recovery", ["fr3/recovery_001/proof.json"]
    yield "reviews", ["review/run_00"+str(i) for i in (1,2,3)]


def members(w, entries):
    result=[]
    for item in entries:
        entry=w/item
        paths=sorted(entry.rglob("*")) if entry.is_dir() else [entry]
        before=len(result)
        for p in paths:
            if p.is_dir():
                continue
            name=str(p.relative_to(w))
            checked(w,name)
            result.append(name)
        if len(result)==before:
            raise ValueError(f"Empty input {entry}")
    if len(set(result))!=len(result):
        raise ValueError("Duplicate file")
    return sorted(result)


def pack(w, names, path, hashes):
    with tarfile.open(path,"x",format=tarfile.PAX_FORMAT) as archive:
        for key in names:
            src=w/key
            info=tarfile.TarInfo(key)
            info.size=src.stat().st_size
            info.mode=0o644
            with src.open("rb") as f:
                archive.addfile(info,f)
    with tarfile.open(path,"r:") as archive:
        if archive.getnames()!=names:
            raise ValueError("Archive roster mismatch")
        for key in names:
            h=hashlib.sha256()
            with archive.extractfile(key) as f:
                for b in iter(lambda:f.read(2**20),b""):
                    h.update(b)
            if h.hexdigest()!=hashes[key]:
                raise ValueError(f"Bad archive payload {key}")


def collect(root, out):
    out.mkdir(parents=True)
    rel=out.relative_to(root)
    report={"root":str(root),"directory":str(rel),"pid":os.getpid(),"groups":{}}
    def register(key, path):
        return {key:str(path.relative_to(root)),key+"_sha256":sha(path),key+"_bytes":path.stat().st_size}
    for group,entries in groups(root):
        names=members(root,entries)
        hashes={n:sha(root/n) for n in names}
        checksum=out/(group+".sha256")
        checksum.write_text("".join(h+"  "+n+"\n" for n,h in hashes.items()))
        record=dict(paths=entries,n=len(names),bytes=sum((root/n).stat().st_size for n in names),
                    **register("checksum",checksum))
        record["key_files"]={k:h for k,h in hashes.items() if len(names)==1 or Path(k).name in {
            "scene.usda","measured_collision.usdc","survey_visual.usdc","appearance.png","costmap.npz",
            "gaussians.ply","scene.json","registered_rgbd_tsdf.ply","init_cloud.ply","receipt.json",
            "fr1_onboard.mp4","views.json","tum.navmesh","RESULTS.md","physics_validation.json",
            "checkpoint_050000.pt","render_manifest.json","report.json","paths.json","trajectory_tum_patrol.csv"}}
        if group in {s+"_"+a for s in RUNS for a in ["A","B","H2"]}:
            archive=out/(group+".tar")
            pack(root,names,archive,hashes)
            record.update(register("archive",archive))
        report["groups"][group]=record
        print(group,len(names),record["bytes"],flush=True)
    report["finished"]=datetime.now(timezone.utc).isoformat()
    (out/"artifacts.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")


def verify(root, manifest, selected):
    doc=read(manifest)
    groups=doc["groups"]
    count=0
    for name in selected or groups:
        g=groups[name]
        for field in ("checksum","archive"):
            if field not in g:
                continue
            p=checked(root,g[field])
            if sha(p)!=g[field+"_sha256"]:
                raise ValueError(f"Corrupt {field} {p}")
        rows=checked(root,g["checksum"]).read_text().splitlines()
        if len(rows)!=g["n"] or not rows:
            raise ValueError(f"Incomplete group {name}")
        size=0
        for line in rows:
            h,rel=line.split("  ",1)
            f=checked(root,rel)
            if sha(f)!=h:
                raise ValueError(f"File changed {rel}")
            size+=f.stat().st_size
        if size!=g["bytes"]:
            raise ValueError(f"Group size mismatch {name}")
        count+=len(rows)
    print("verified",count,"files in",len(selected or groups),"groups")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    task=parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--out",type=Path)
    task.add_argument("--verify",type=Path)
    parser.add_argument("--only",nargs="+",default=[])
    a=parser.parse_args()
    if a.out is not None:
        collect(a.root.resolve(),a.out.resolve())
    else:
        verify(a.root.resolve(),a.verify,a.only)
