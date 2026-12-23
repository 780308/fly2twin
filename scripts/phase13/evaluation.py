"""Join blind retrieval rankings to calibrated poses only after the worker exits."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

from scripts.phase12.runtime import read, sha, write

ARMS = ("A", "B", "C")
T_METRES, R_DEGREES = .50, 30.


def rgb(path):
    with Image.open(path) as image:
        result = np.asarray(image.convert("RGB"))
    if result.shape != (480,640,3):
        raise ValueError(f"Invalid resolution: {path}")
    return result


def roster(file):
    frames = read(file)["frames"]
    if not frames or len({r["id"] for r in frames}) != len(frames):
        raise ValueError(f"Empty or duplicate requests: {file}")
    return frames


def load_manifest(directory, requests, *, required=False):
    frames = roster(requests)
    expected = {r["id"]:r for r in frames}
    data = read(directory/"render_manifest.json")
    if data.get("requests_sha256", data.get("views",{}).get("sha256")) != sha(requests):
        raise ValueError(f"Source digest mismatch: {directory}")
    by_id = {}
    for row in data["frames"]:
        key = row["id"]
        if key not in expected or key in by_id:
            raise ValueError(f"Unexpected duplicate or unknown frame {key}")
        if "c2w" in row:
            for k in ("K", "timestamp_s", "width", "height", "c2w"):
                np.testing.assert_allclose(row[k], expected[key][k], atol=1e-8, rtol=0)
        if row["status"] == "PASS":
            if sha(directory/row["image"]) != row["sha256"]:
                raise ValueError(f"Corrupted frame {directory}/{key}")
        elif required:
            raise ValueError(f"Missing input measurement {directory}/{key}")
        by_id[key] = row
    if required and set(by_id) != set(expected):
        raise ValueError("A required reference image is missing")
    return [by_id.get(r["id"], dict(id=r["id"],status="MISSING")) for r in frames]


def views(run, group, extra):
    source = run/("poses_"+group)/"views.json"
    folders = {"photo":run/("real_"+group), **{a:run/(group+"_"+a) for a in ARMS}, **extra}
    return roster(source), {a:(d, load_manifest(d, source, required=a=="photo")) for a,d in folders.items()}


def pixels(batch, order):
    folder, rows = batch
    if not len(order):
        return np.empty((0,480,640,3), dtype="uint8")
    return np.stack([rgb(folder/rows[i]["image"]) for i in order])


def blind(galleries, queries):
    rng = np.random.default_rng(918286)
    q_order = rng.permutation(len(queries[1]))
    full_order = rng.permutation(len(galleries["photo"][1]))
    orders = {a:np.array([i for i in full_order if rows[i]["status"]=="PASS"], dtype=int)
              for a, (_,rows) in galleries.items()}
    # Anonymous, seekable file descriptors. The worker receives RGB only, in independent
    # opaque orders. No camera records, hashes, file names, sequence numbers or frame times.
    result = {}
    with tempfile.TemporaryFile() as source, tempfile.TemporaryFile() as reply:
        np.save(source, pixels(queries, q_order), allow_pickle=False)
        for arm,order in orders.items():
            np.save(source, pixels(galleries[arm], order), allow_pickle=False)
        source.seek(0)
        worker = subprocess.run([sys.executable,"-B","-m","scripts.phase13.blind"],
                                stdin=source, stdout=reply, check=True)
        reply.seek(0)
        inv = np.argsort(q_order)
        for arm,order in orders.items():
            ranks,sim,control = [np.load(reply,allow_pickle=False) for _ in range(3)]
            if ranks.shape != (len(inv),len(order)) or sim.shape != ranks.shape:
                raise ValueError("Retrieval dimensions changed")
            if np.any(np.diff(sim,axis=1)>0) or not np.array_equal(
                    ranks.argsort(axis=1).argsort(axis=1),ranks):
                raise ValueError("Malformed pixel-only ranking")
            result[arm] = (order[ranks[inv]], sim[inv], control.tolist())
        if reply.read() or worker.returncode:
            raise ValueError("Retrieval protocol mismatch")
    return result


def errors(q, g):
    query, gallery = (np.stack([r["c2w"] for r in rows]) for rows in (q,g))
    metres = np.linalg.norm(query[:,None,:3,3] - gallery[None,:,:3,3], axis=2)
    trace = np.einsum("iab,jab->ij",query[:,:3,:3],gallery[:,:3,:3])
    degrees = np.rad2deg(np.arccos(np.clip((trace-1)/2.,-1,1)))
    return metres, degrees, (metres<=T_METRES)&(degrees<=R_DEGREES)


def quantiles(values):
    seq = [v for v in values if v is not None]
    if not seq:
        return {"n":0,"p50":None,"p90":None}
    return {"n":len(seq),"p50":float(np.median(seq)),"p90":float(np.quantile(seq,.90))}


def rate(n,d):
    return {"hits":int(n), "n":int(d), "rate":float(n/d) if d else None}


def summarize(rows):
    return dict(top1=rate(sum(r["top1"] for r in rows),len(rows)),
                top5=rate(sum(r["top5"] for r in rows),len(rows)),
                failures=sum(not r["top1"] for r in rows), no_result=sum(r["best"] is None for r in rows),
                translation_m=quantiles(r["translation_m"] for r in rows),
                rotation_deg=quantiles(r["rotation_deg"] for r in rows))


def join(q, g, ranks, sim, common, truth):
    metres,degrees,eligible = truth
    shuffled = np.random.default_rng(13).permutation(len(g))
    output = []
    for i,query in enumerate(q):
        items = [(int(j),float(score)) for j,score in zip(ranks[i],sim[i],strict=True) if j in common]
        ids = [j for j,_ in items]
        best = ids[0] if ids else None
        output.append(dict(id=query["id"],matchable=bool(eligible[i].any()),
                           available_match=bool(eligible[i,ids].any()), eligible_count=int(eligible[i].sum()),
                           best=g[best]["id"] if ids else None,
                           translation_m=float(metres[i,best]) if ids else None,
                           rotation_deg=float(degrees[i,best]) if ids else None,
                           top1=bool(eligible[i,ids[:1]].any()),top5=bool(eligible[i,ids[:5]].any()),
                           random_top1=bool(eligible[i,shuffled[ids[:1]]].any()),
                           random_top5=bool(eligible[i,shuffled[ids[:5]]].any()),
                           list5=[dict(id=g[j]["id"],cosine=v,t_m=float(metres[i,j]),angle_deg=float(degrees[i,j]),
                                       eligible=bool(eligible[i,j])) for j,v in items[:5]]))
    return output


def differences(a,b):
    gains,losses=[],[]
    for x,y in zip(a,b,strict=True):
        if x["id"] != y["id"]:
            raise ValueError("Query mismatch")
        if x["top1"] != y["top1"]:
            (gains if y["top1"] else losses).append(x["id"])
    return dict(n=len(a),gains=gains,losses=losses,net=len(gains)-len(losses))


def retrieve(q,g,reference,galleries):
    if len(g)!=96:
        raise ValueError("Expected 96 poses")
    valid = {a:{i for i,r in enumerate(rows) if r["status"]=="PASS"} for a,(_,rows) in galleries.items()}
    shared = set.intersection(*valid.values())
    predictions = blind(galleries, reference)
    truth = errors(q,g)
    arms = {}
    for arm,(ranks,sim,control) in predictions.items():
        raw = join(q,g,ranks,sim,valid[arm],truth)
        common = join(q,g,ranks,sim,shared,truth)
        arms[arm] = dict(rows=raw,common_rows=common,all=summarize(raw), self_query=rate(*control),
                         matchable=summarize([r for r in raw if r["matchable"]]),
                         common=summarize(common),common_matchable=summarize([r for r in common if r["matchable"]]),
                         no_available_reference=sum(not r["available_match"] for r in raw),
                         missing=[r["id"] for i,r in enumerate(g) if i not in valid[arm]],
                         randomized_top1=rate(sum(r["random_top1"] for r in raw),len(q)),
                         randomized_top5=rate(sum(r["random_top5"] for r in raw),len(q)))
    pairs = {f"{a}_to_{b}":differences(arms[a]["common_rows"],arms[b]["common_rows"])
             for i,a in enumerate(arms) for b in list(arms)[i+1:]}
    return dict(feature="AlexNet 7be5be79, bilinear antialiased 224, features + pool 6x6, L2, cosine",
                translation_m=T_METRES,rotation_deg=R_DEGREES,opaque_seed=918286,shuffle_seed=13,
                queries=len(q),gallery=len(g),common_count=len(shared),
                unmatchable=[r["id"] for i,r in enumerate(q) if not truth[-1][i].any()],
                pairs=pairs,arms=arms)


def image_scores(query_views, batches, examples):
    import torch
    from scripts.phase10.film.score_dev import score
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    torch.set_num_threads(3)
    metric = LearnedPerceptualImagePatchSimilarity(net_type="alex",normalize=True).eval()
    refdir,ref = batches["photo"]
    arms = {}
    for arm,(folder,rows) in batches.items():
        if arm=="photo":
            continue
        results = []
        for spec,candidate,target in zip(query_views,rows,ref,strict=True):
            r = dict(id=spec["id"],status=candidate["status"])
            results.append(r)
            if candidate["status"]!="PASS":
                continue
            r.update(score(metric,rgb(refdir/target["image"]),rgb(folder/candidate["image"])))
            if not candidate.get("depth"):
                r.update(depth_source=None)
                continue
            actual = np.load(refdir/target["depth"],allow_pickle=False)
            with np.load(folder/candidate["depth"],allow_pickle=False) as pred:
                z = pred["z"]
                good = (actual>0)&np.isfinite(actual)
                overlap = good & pred["valid"]
                error = np.abs(z[overlap]-actual[overlap])
                if target["valid"]!=good.sum() or candidate["valid"]!=pred["valid"].sum():
                    raise ValueError(f"Depth denominator mismatch: {r['id']}")
            r.update(depth_source=candidate["depth_source"],measured=int(good.sum()),paired=int(overlap.sum()),
                     coverage=float(overlap.sum()/good.sum()),depth_mae_m=float(error.mean()) if error.size else None,
                     depth_p50_m=float(np.median(error)) if error.size else None,
                     depth_p90_m=float(np.quantile(error,.9)) if error.size else None)
        good = [r for r in results if r["status"]=="PASS"]
        def average(k):
            values = [r[k] for r in good if r.get(k) is not None]
            return float(np.mean(values)) if values else None
        summary = {k:average(k) for k in ("psnr_db","lpips_alex","coverage","depth_mae_m","depth_p50_m","depth_p90_m")}
        ordered = sorted(good,key=lambda r:r["lpips_alex"])
        paired=sum(r.get("paired",0) for r in good)
        denominator=sum(r.get("measured",0) for r in good)
        arms[arm]=dict(n=len(results),failures=len(results)-len(good),mean=summary,rows=results,
                       paired_pixels=paired,measured_pixels=denominator,
                       pooled_coverage=paired/denominator if denominator else None,
                       depth_frames=sum(bool(r.get("paired")) for r in good),
                       median_lpips_id=ordered[len(ordered)//2]["id"] if good else None,
                       worst_lpips=[r["id"] for r in ordered[::-1][:examples]])
    return arms


def save_csv(target, report):
    with target.open("x", newline="") as f:
        writer = None
        for arm,summary in report["retrieval"]["arms"].items():
            quality = report["quality"].get(arm,{}).get("rows",[{}]*len(summary["rows"]))
            for a,b in zip(summary["rows"],quality,strict=True):
                row = {"arm":arm,**{k:v for k,v in a.items() if k!="list5"},
                       "first_five":" ".join(x["id"] for x in a["list5"])}
                for k in ("status","psnr_db","lpips_alex","measured","paired","coverage",
                          "depth_mae_m","depth_p50_m","depth_p90_m"):
                    row[k] = b.get(k)
                if writer is None:
                    writer = csv.DictWriter(f,fieldnames=list(row),lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)


def evaluate(run, split, examples, vr=None, out=None):
    if split=="confirm" and read(run/"run.json")["scene"]!="fr3":
        raise ValueError("Only fr3 has held-out visual confirmation")
    out = out or run/("score_"+split)
    out.mkdir()
    g,galleries = views(run,"gallery",{"VR":vr/"c_gallery"} if vr else {})
    q,targets = views(run,split,{"VR":vr/("c_"+split)} if vr else {})
    report = dict(scene=read(run/"run.json")["scene"],split=split,examples=examples,
                  gallery_sha256=sha(run/"poses_gallery/views.json"),
                  query_sha256=sha(run/("poses_"+split)/"views.json"),
                  retrieval=retrieve(q,g,targets["photo"],galleries))
    write(out/"retrieval.json",report["retrieval"])
    report["quality"] = image_scores(q,targets,examples)
    save_csv(out/"scores.csv",report)
    write(out/"report.json",report)
    for arm,m in report["retrieval"]["arms"].items():
        print(arm,m["all"],"self",m["self_query"],"quality",report["quality"].get(arm,{}).get("mean"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=["dev","confirm"])
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--examples",type=int,default=3)
    parser.add_argument("--vr",type=Path,help="Separate auxiliary comparison of VR-Robo RGB and poses")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.examples<1 or (args.vr and not args.out):
        parser.error("Require positive example count, and separate output for auxiliary arms")
    evaluate(**vars(args))
