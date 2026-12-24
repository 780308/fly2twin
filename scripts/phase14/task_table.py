"""Portable retrieval replay from post-unseal gallery IDs and public poses. No learning libraries."""
import csv
from collections import Counter
import json
import math
from pathlib import Path

from .counts import groupby

GATES = (45, 50, 55)
PNP = ("A_H", "A_M90", "A_H_r", "A_M90_r")


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, data):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def cameras(path):
    return {p["id"]:p for p in read(path)["frames"]}


def error(a, b):
    if any(len(camera) != 4 or any(len(row) != 4 or not all(map(math.isfinite,row)) for row in camera)
           for camera in (a,b)):
        raise ValueError("Invalid pose matrix")
    translation = math.dist([row[3] for row in a[:3]], [row[3] for row in b[:3]])
    trace = math.fsum(a[i][j]*b[i][j] for i in range(3) for j in range(3))
    return translation, math.degrees(math.acos(min(1., max(-1., (trace-1)/2))))


def quantile(values, q):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    i = q*(len(values)-1)
    a, b = math.floor(i), math.ceil(i)
    return values[a]+(values[b]-values[a])*(i-a)


def export_tasks(run, split, tags, tables):
    query = cameras(run/"lists"/(split+"_low.json"))
    reference = None
    for tag in tags:
        base = run/"local"/split/tag/"results"
        audit, result, source = [read(base/path) for path in ("audit.json", "retrieval.json", "unseal.json")]
        if (audit["retrieval_status"] != "PASS" or
                audit["ranking_sealed"]["monotonic_ns"] > audit["pose_unseal_start_monotonic_ns"]):
            raise ValueError("Incomplete blind retrieval or poses exposed before rank")
        refs = source["rgb_inventory"]["query"]
        if reference is not None and reference != refs:
            raise ValueError("Different query RGB across groups")
        reference = refs
        identity = dict(run=run.name, scene="icl", split=split, asset=tag)
        gallery = source["rgb_inventory"]["gallery"]
        for key, obj in gallery.items():
            tables["gallery"].append(dict(**identity, id=key, status=obj["status"], sha256=obj.get("sha256")))
        ranking = source["rankings"]
        raw = result["by_threshold_m"]
        all_queries = raw["0.50"]["rows"]
        checks = result["self_query"]
        tables["controls"].append(dict(**identity, self_hits=checks["hits"], self_n=checks["n"],
            random_hits=sum(r["random_top1"] for r in all_queries),
            random_hits5=sum(r["random_top5"] for r in all_queries),
            expected_hits=raw["0.50"]["all"]["randomized_expected_top1_hits"],
            expected_hits5=raw["0.50"]["all"]["randomized_expected_top5_hits"],
            gallery_sha256=result["gallery_pose_sha256"], query_sha256=result["query_pose_sha256"],
            sealed=audit["ranking_sealed"]["sha256"]))
        for i, obs in enumerate(all_queries):
            key = obs["id"]
            ids = ranking.get(key, [])
            if any(left["cosine"] < right["cosine"] for left,right in zip(ids,ids[1:])):
                raise ValueError("Unsorted rank")
            tables["ranks"].append(dict(**identity, id=key, segment=query[key]["segment"],
                query_status=refs[key]["status"], query_sha256=refs[key].get("sha256"),
                eligible=obs["eligible_count"], available=obs["available_eligible_count"], best=obs["best"],
                t_m=obs["translation_m"], r_deg=obs["rotation_deg"],
                top1=int(obs["top1"]), top5=int(obs["top5"]),
                top1_45=int(raw["0.45"]["rows"][i]["top1"]), top1_55=int(raw["0.55"]["rows"][i]["top1"]),
                random1=int(obs["random_top1"]), random5=int(obs["random_top5"]),
                ranking=" ".join(item["id"] for item in ids)))
        if tag not in PNP:
            continue
        for item in read(base/"pnp.json")["rows"]:
            key = item["id"]
            solved = item["status"] == "SOLVED"
            attempts = item["attempts"]
            if [a["gallery_id"] for a in attempts] != [v["id"] for v in ranking.get(key, [])[:5]]:
                raise ValueError("PnP candidates differ from first five ranks")
            for a in attempts:
                tables["attempts"].append(dict(**identity, id=key, rank=a["coarse_rank"],
                    gallery=a["gallery_id"], status=a["status"], matches=a.get("mutual_matches"),
                    depth=a.get("depth_matches"), ransac=a.get("ransac_inliers"), inliers=a.get("inliers"),
                    median_px=a.get("median_px")))
            chosen = attempts[item["selected_rank"]-1] if solved else None
            tables["pnp"].append(dict(**identity, id=key, segment=item["segment"], status=item["status"],
                selected=item["selected_gallery_id"], hit=int(item["hit"]),
                t_m=item["translation_m"], r_deg=item["rotation_deg"],
                max_matches=max((a.get("mutual_matches", 0) for a in attempts), default=0),
                estimated_c2w=json.dumps(chosen["estimate_c2w"], separators=(",",":")) if chosen else ""))


def score_one(query, gallery, row, available, *, check):
    order = row["ranking"].split()
    if check and (set(order) != (available if row["query_status"] == "PASS" else set()) or
                  len(order) != len(set(order))):
        raise ValueError("Rank is not a permutation of the available gallery")
    ids = [name for name in order if name in available]
    distances = {k:error(query["c2w"],v["c2w"]) for k,v in gallery.items()}
    first = ids[0] if ids else ""
    t, a = distances[first] if ids else (None,None)
    out = dict(id=query["id"],segment=query["segment"],best=first,t=t,angle=a,query=row["query_status"])
    for gate in GATES:
        ok = {key for key,(d,r) in distances.items() if d <= gate/100 and r <= 30.}
        out["hits"+str(gate)] = int(first in ok)
        out["five"+str(gate)] = int(bool(ok.intersection(ids[:5])))
        if gate == 50:
            out.update(eligible=len(ok), available=len(available & ok),
                       first_eligible_in_five=next((key for key in ids[:5] if key in ok), None))
    if check:
        if (row["best"] != first or row["segment"] != query["segment"] or
                any(int(row[a]) != out[b] for a,b in (("eligible","eligible"), ("available","available"),
                ("top1","hits50"), ("top5","five50"), ("top1_45","hits45"), ("top1_55","hits55"))) or
                (first and not (abs(float(row["t_m"])-t) <= 1e-7 and abs(float(row["r_deg"])-a) <= 1e-5))):
            raise ValueError(f"Independent gate mismatch {row['asset']} {query['id']}")
    return out


def report(data):
    report = dict(n=len(data), top1=sum(r["hits50"] for r in data), top5=sum(r["five50"] for r in data),
        no_candidate=sum(not r["eligible"] for r in data), no_available=sum(not r["available"] for r in data),
        no_result=sum(not r["best"] for r in data), query_failures=sum(r["query"] != "PASS" for r in data),
        t50=quantile((r["t"] for r in data),.5), t90=quantile((r["t"] for r in data),.9),
        r50=quantile((r["angle"] for r in data),.5), r90=quantile((r["angle"] for r in data),.9))
    return dict(report, failures=len(data)-report["top1"],
                **{f"top{k}_{g}":sum(r[key+str(g)] for r in data)
                   for k,key in ((1,"hits"),(5,"five")) for g in (45,55)})


def changes(base, treatment):
    if [(r["id"],r["segment"]) for r in base] != [(r["id"],r["segment"]) for r in treatment]:
        raise ValueError("Task identities differ")
    out = {}
    for k in ("hits45","hits50","hits55","five50"):
        wins = [r for b,r in zip(base,treatment) if r[k] and not b[k]]
        lost = [b["id"] for b,r in zip(base,treatment) if b[k] and not r[k]]
        field = "first_eligible_in_five" if k == "five50" else "best"
        out[k] = dict(net=len(wins)-len(lost), gains=[r["id"] for r in wins], losses=lost,
                      winning_gallery=Counter(r[field] for r in wins))
    return out


def shared_pnp(first, second):
    # Conditional diagnostic. The all-query denominator above is retained unchanged.
    a,b = [{r["id"]:r for r in items if r["status"]=="SOLVED"} for items in (first,second)]
    common = sorted(a.keys() & b.keys())
    result = dict(ids=common,n=len(common))
    for field in ("t_m","r_deg"):
        before,after = [[float(rows[k][field]) for k in common] for rows in (a,b)]
        result[field] = dict(base=[quantile(before,q) for q in (.5,.9)],
            arm=[quantile(after,q) for q in (.5,.9)],
            decreased=sum(y<x for x,y in zip(before,after)))
    return result


def validate_controls(lists, split, tag, samples, query, gallery, prepared, entry, scored):
    from hashlib import sha256
    permutation = read(lists.parent/"evidence/shuffle.json")["mapping"]
    n = len(gallery)
    if sorted(permutation) != list(range(n)):
        raise ValueError("Bad label permutation")
    names = list(gallery)
    shuffled = {k:names[i] for k,i in zip(names,permutation)}
    file = lists/("gallery_high.json" if tag == "A_H_high" else "gallery_low.json")
    if (entry["gallery_sha256"] != sha256(file.read_bytes()).hexdigest() or
            entry["query_sha256"] != sha256((lists/(split+"_low.json")).read_bytes()).hexdigest() or
            int(entry["self_n"]) != len(prepared) or not 0 <= int(entry["self_hits"]) <= len(prepared)):
        raise ValueError("Control pose or self-query denominator mismatch")
    e1 = e5 = total1 = total5 = 0
    for result in scored:
        key = result["id"]
        r = samples[key]
        candidates = r["ranking"].split()[:5]
        m = len(candidates)
        facts = [error(query[key]["c2w"],gallery[shuffled[name]]["c2w"]) for name in candidates]
        matches = [t <= .50 and a <= 30 for t,a in facts]
        y1, y5 = int(any(matches[:1])), int(any(matches))
        if (y1,y5) != (int(r["random1"]),int(r["random5"])):
            raise ValueError("Incorrect label-permuted hit")
        total1 += y1
        total5 += y5
        if m:
            e1 += result["eligible"]/n
            e5 += 1-math.comb(n-result["eligible"],m)/math.comb(n,m)
    if (total1 != int(entry["random_hits"]) or total5 != int(entry["random_hits5"]) or
            not math.isclose(e1,float(entry["expected_hits"])) or
            not math.isclose(e5,float(entry["expected_hits5"]))):
        raise ValueError("Randomized control count or expectation changed")


def validate_attempts(p, order, attempts):
    expected = list(enumerate(order["ranking"].split()[:5],1))
    if [(int(a["rank"]),a["gallery"]) for a in attempts] != expected:
        raise ValueError("PnP attempts must use the blind top five, in order")
    if max((int(a["matches"] or 0) for a in attempts),default=0) != int(p["max_matches"]):
        raise ValueError("Incorrect match count")
    qualified = [a for a in attempts if a["status"]=="SOLVED"]
    for a in qualified:
        if (int(a["depth"]) > int(a["matches"]) or not 0 <= float(a["median_px"]) <= 3 or
                any(not max(12,int(a["depth"])*.25) <= int(a[k]) <= int(a["depth"])
                    for k in ("inliers","ransac"))):
            raise ValueError("Invalid final inlier set")
    chosen = min(qualified, key=lambda a:(-int(a["inliers"]),float(a["median_px"]),int(a["rank"])),
                 default=None)
    if (p["selected"] != (chosen["gallery"] if chosen else "") or
            (p["status"]=="SOLVED") != bool(chosen)):
        raise ValueError("Wrong PnP candidate selected")


def recheck_tasks(path, lists, split, tags):
    def data(name):
        return groupby([r for r in rows(path/(name+".csv")) if r["split"] == split], "asset")
    query = cameras(lists/(split+"_low.json"))
    high,low = [cameras(lists/f"gallery_{v}.json") for v in ("high","low")]
    ranks, photos, local, tries, controls = map(data, ("ranks","gallery","pnp","attempts","controls"))
    if set(ranks) != set(tags) or len(query) != 40 or len(high) != len(low) or len(low) != 96:
        raise ValueError("Incomplete task comparison")
    order = {}
    raw, prepared, summary, successes = {}, {}, {}, {}
    pixels = {}
    for tag in tags:
        entry, = controls[tag]
        for r in ranks[tag]:
            value = r['query_status'],r['query_sha256']
            if pixels.setdefault(r['id'],value) != value:
                raise ValueError('Nonidentical query pixels across arms')
        gallery = high if tag == "A_H_high" else low
        order[tag] = {row["id"]:row for row in ranks[tag]}
        if (list(order[tag]) != list(query) or len(ranks[tag]) != len(query) or
                {r["id"] for r in photos[tag]} != set(gallery) or len(photos[tag]) != len(gallery)):
            raise ValueError("Task manifest mismatch")
        available = {r["id"] for r in photos[tag] if r["status"] == "PASS"}
        prepared[tag] = available
        raw[tag] = [score_one(q,gallery,order[tag][k],available,check=True) for k,q in query.items()]
        block = raw[tag]
        validate_controls(lists,split,tag,order[tag],query,gallery,available,entry,block)
        summary[tag] = dict(all=report(block), matchable=report([r for r in block if r["eligible"]]),
            available_matchable=report([r for r in block if r["available"]]),
            by_segment={k:report(v) for k,v in groupby(block,"segment").items()},
            gallery=Counter(r["status"] for r in photos[tag]),
            self_query=[int(entry["self_hits"]),int(entry["self_n"])],
            shuffled=[int(entry["random_hits"]),int(entry["random_hits5"])])
        if tag not in PNP:
            continue
        if [p["id"] for p in local[tag]] != list(query):
            raise ValueError("Missing PnP failures")
        solved = []
        attempts = groupby(tries[tag], 'id')
        if set(attempts)-set(query):
            raise ValueError('Unknown PnP request')
        for p in local[tag]:
            validate_attempts(p,order[tag][p['id']],attempts.get(p['id'],[]))
            yes = p["status"] == "SOLVED"
            if yes != bool(p["estimated_c2w"]):
                raise ValueError("Incomplete PnP trace")
            if yes:
                t,a = error(query[p["id"]]["c2w"], json.loads(p["estimated_c2w"]))
                if not (abs(t-float(p["t_m"])) <= 1e-7 and abs(a-float(p["r_deg"])) <= 1e-5):
                    raise ValueError("PnP rotation or translation mismatch")
                solved.append((t,a))
            if int(p["hit"]) != (yes and t <= .50 and a <= 30.):
                raise ValueError("PnP miss dropped or mis-scored")
        successes[tag] = {p["id"] for p in local[tag] if int(p["hit"])}
        summary[tag]["pnp"] = dict(solved=len(solved), hits=len(successes[tag]), n=len(local[tag]),
            by_segment={k:sum(int(p["hit"]) for p in v) for k,v in groupby(local[tag],"segment").items()},
            attempts=Counter(p["status"] for p in tries[tag]), failures=Counter(p["status"] for p in local[tag]),
            translation_m=[quantile((t for t,a in solved),q) for q in (.5,.9)],
            rotation_deg=[quantile((a for t,a in solved),q) for q in (.5,.9)])
    for tag in tags:
        if tag == "A_H_high":
            continue
        anchor = "C_H" if tag.startswith("C_") else "A_H"
        common = prepared[tag] & prepared[anchor]
        left, right = [[score_one(q,low,order[t][k],common,check=False) for k,q in query.items()]
                       for t in (anchor,tag)]
        allowed = [i for i,(a,b) in enumerate(zip(left,right)) if a["query"] == b["query"] == "PASS"]
        eligible = [i for i in allowed if left[i]["available"]]
        summary[tag].update(delta=changes(raw[anchor],raw[tag]), common_n=len(common),
            common=[report([rows[i] for i in allowed]) for rows in (left,right)],
            common_matchable=[report([rows[i] for i in eligible]) for rows in (left,right)])
        if tag in PNP:
            summary[tag]["pnp"].update(shared_solutions=shared_pnp(local[anchor],local[tag]),
                                       gains=sorted(successes[tag]-successes[anchor]),
                                       losses=sorted(successes[anchor]-successes[tag]))
    return summary
