"""Join the same reference rays across input observations, TSDF retention, RGB-D rendering and task rows."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.phase12.runtime import read, sha, write
from .pipeline import A
from .task_table import cameras, rows, write as csv_write

# Explicit illustrative development sites, never independent test samples.
SITES = {"failure":"dev0_00_h018", "normal":"dev1_05_h018"}
CATEGORIES = ("outside_fov","outside_range","no_depth","occluded","conflict","support",
              "within_25mm","within_100mm","supported_low")


def sources(run, diagnosis, split, group):
    root = diagnosis/"support"/split/group
    report = read(root/"audit.json")
    if (report["source"] != sha(run/"inputs"/group.removesuffix("_r")/"manifest.json")
            or report["mesh"] != sha(run/"build"/group/"survey/registered_rgbd_tsdf.ply")
            or report["query"] != sha(run/"lists"/(split+"_low.json"))
            or report["reference"] != sha(run/"capture"/split/"data/manifest.json")
            or report["votes"] != sha(root/"votes.npz")):
        raise ValueError("Wrong support source")
    return np.load(root/"votes.npz",allow_pickle=False)


def sample(run, split, tag, target, x, y, ref, original):
    name = target["id"]
    base = run/"observe"/split/tag/split
    item = original[tag,name]
    if item["status"] == "ERROR":
        return dict(z=np.zeros_like(ref),valid=np.zeros_like(ref,dtype=bool),
                    alpha=None,ok=np.zeros_like(ref,dtype=bool))
    def fetch(field):
        path = base/field/(name+".npy")
        if sha(path) != item[field+"_sha256"]:
            raise ValueError("Changed predictions")
        return np.load(path,allow_pickle=False)[y,x].astype("f8")
    estimate = fetch("z")
    valid = (estimate>0) & np.isfinite(estimate)
    alpha = fetch("alpha") if "alpha_sha256" in item else None
    if alpha is not None:
        valid &= alpha >= .6
    ok = valid & (np.abs(estimate-ref)<=.2)
    return dict(z=estimate, valid=valid, alpha=alpha, ok=ok)


def stats(pred, multi, near, raw):
    both = multi & near
    disagree = pred["valid"] & ~pred["ok"]
    loss = ~pred["ok"]
    return dict(points=len(multi), multi=int(multi.sum()), retained=int(both.sum()),
        good=int(pred["ok"].sum()), missing=int((~pred["valid"]).sum()), wrong=int(disagree.sum()),
        loss_no_multi=int((~multi & loss).sum()), loss_multi_no_near=int((multi & ~near & loss).sum()),
        loss_multi_near_missing=int((both & ~pred["valid"]).sum()),
        loss_multi_near_wrong=int((both & disagree).sum()),
        from_front=int((both & disagree & (pred["z"]<raw)).sum()),
        from_behind=int((both & disagree & (pred["z"]>raw)).sum()),
        alpha_low_multi_near=int((both & (pred["alpha"]<.6)).sum()) if pred["alpha"] is not None else None)


def witness(key, pick, x, y, z, predictions, counts, distances, task, pnp, scores, pose):
    i = int(pick)
    u,v = int(x[i]),int(y[i])
    p = np.asarray(pose["c2w"])
    point = p[:3,3] + p[:3,:3] @ (np.linalg.solve(pose["K"],[u,v,1.])*z[i])
    example = dict(id=key,xy_pixel=[u,v],camera=pose["c2w"],xyz_m=point.tolist(),
                   reference_z_m=float(z[i]),inputs={},models={})
    for g in ("H","M90"):
        votes = list(map(int,counts[g][i]))
        if sum(votes[:6]) != 362:
            raise ValueError("Broken evidence partition")
        example["inputs"][g] = dict(votes=dict(zip(CATEGORIES,votes)),distance_to_TSDF_m=float(distances[g][i]))
    for tag in ("A_H","A_M90","C_H","C_M90"):
        if tag not in predictions:
            continue
        sample = predictions[tag]
        q,r = scores[tag,key], task[tag,key]
        local = pnp.get((tag,key))
        example["models"][tag] = dict(z_m=float(sample["z"][i]),accepted=bool(sample["valid"][i]),
            alpha=float(sample["alpha"][i]) if sample["alpha"] is not None else None, good=bool(sample["ok"][i]),
            q20_frame=int(q["good"])/int(q["reference"]), good_frame=int(q["good"]), n_frame=int(q["reference"]),
            missing_frame=int(q["missing"]), excess_frame=int(q["excess"]), best=r["best"],
            top1=bool(int(r["top1"])), top5=bool(int(r["top5"])), t_m=float(r["t_m"]), angle=float(r["r_deg"]),
            local_status=local["status"] if local else None, matches=int(local["max_matches"]) if local else None)
    return example


def join(run, diagnosis, tables, out, dev):
    out.mkdir(parents=True,exist_ok=False)
    table = defaultdict(list)
    def index(path):
        return {(r["asset"],r["id"]):r for r in rows(tables/(path+".csv"))}
    task,pnp,scores = map(index,("ranks","pnp","frames"))
    samples = {}
    for split in (("dev",) if dev else ("dev","confirm")):
        pose = cameras(run/"lists"/(split+"_low.json"))
        truth_dir = run/"capture"/split/"data"
        truth = cameras(truth_dir/"manifest.json")
        tags = [v["asset"] for v in scores.values() if v["id"] == next(iter(pose))]
        original = {}
        for tag in tags:
            for k,v in cameras(run/"observe"/split/tag/split/"manifest.json").items():
                original[tag,k] = v
        votes = {g:sources(run,diagnosis,split,g) for g in A}
        for g in A:
            for row in rows(diagnosis/"support"/split/g/"support.csv"):
                table["support"].append(dict(run=run.name,split=split,asset="A_"+g,**row))
        for key, item in pose.items():
            base = dict(run=run.name,scene="icl",split=split,id=key,segment=item["segment"],height_cm=18)
            ids = votes["H"][key+"_uv_index"]
            y,x = np.divmod(ids,80)
            y,x = y*8+4,x*8+4
            file = truth_dir/"z"/(key+".npy")
            if sha(file) != truth[key]["sha256"]["z"]:
                raise ValueError("Truth drift")
            ref = np.load(file,allow_pickle=False)[y,x].astype("f8")
            count,dist,model = {},{},{}
            for group,product in votes.items():
                if not (np.array_equal(ids,product[key+"_uv_index"]) and np.array_equal(ref,product[key+"_z"])):
                    raise ValueError("Mismatched support grid")
                count[group] = product[key+"_counts"]
                dist[group] = product[key+"_distance"]
                if not np.all(count[group][:,:6].sum(axis=1)==362):
                    raise ValueError("Dropped observation in support trace")
            for tag in tags:
                pred = sample(run,split,tag,item,x,y,ref,original)
                model[tag] = pred
                g = tag[2:]
                detail = stats(pred,count[g][:,5]>=3,dist[g]<=.05,ref)
                if (detail["wrong"]+detail["missing"] != sum(v for k,v in detail.items() if k.startswith("loss_"))
                        or detail["points"] != detail["good"]+detail["wrong"]+detail["missing"]):
                    raise ValueError("Attribution dropped prediction errors")
                table["retention"].append(dict(**base,asset=tag,**detail))
            h,m = count["H"],count["M90"]
            a,b = model["A_H"],model["A_M90"]
            shared = (h[:,5]>=3)&(m[:,5]>=3)
            new = (h[:,5]<3)&(m[:,5]>=3)
            gained = ~a["ok"] & b["ok"]
            behind = (h[:,3]>0)&(h[:,4]==0)&(h[:,5]==0)
            pair = dict(common_multi=int(shared.sum()), gained_multi=int(new.sum()),
                H_behind_only=int(behind.sum()),new_good=int(gained.sum()),
                new_good_behind_only=int((gained&behind).sum()),new_good_new_multi=int((gained&new).sum()),
                new_good_shared_multi=int((gained&shared).sum()),lost=int((a["ok"]&~b["ok"]).sum()))
            for arm in ("H","M90"):
                if "C_"+arm not in model:
                    continue
                mesh,cloud = model["A_"+arm],model["C_"+arm]
                keep = (count[arm][:,5]>=3)&(dist[arm]<=.05)
                pair[arm+"_mesh_good_cloud_bad"] = int((keep&mesh["ok"]&~cloud["ok"]).sum())
                pair[arm+"_cloud_good_mesh_bad"] = int((keep&cloud["ok"]&~mesh["ok"]).sum())
            table["pair"].append(dict(**base,**pair))
            if key in SITES.values():
                selection = ((behind & ~a["valid"] & b["ok"] & (dist["H"]>.05) & (dist["M90"]<=.05)
                              & (m[:,5]>=3)) if key == SITES["failure"] else
                             (shared & a["ok"] & b["ok"] & (dist["H"]<=.05) & (dist["M90"]<=.05)))
                choices = np.flatnonzero(selection)
                if not len(choices):
                    raise ValueError("Cannot illustrate the named mechanism at this site")
                i = choices[np.argmin((x[choices]-319.5)**2+(y[choices]-239.5)**2)]
                samples[key] = witness(key,i,x,y,ref,model,count,dist,task,pnp,scores,item)
        for product in votes.values():
            product.close()
    for name,entries in table.items():
        csv_write(out/(name+".csv"),entries)
    write(out/"sites.json",dict(selection="development example, closest qualifying grid ray to (319.5,239.5)",
        roles=SITES,observations=samples))
    print({key:len(items) for key,items in table.items()})
    for key,entry in samples.items():
        print(key,entry["xy_pixel"],entry["reference_z_m"],entry["inputs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("run","diagnosis","tables","out"):
        cli.add_argument(field,type=Path)
    cli.add_argument("--dev",action="store_true")
    join(**vars(cli.parse_args()))
