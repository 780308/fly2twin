"""Derive the frozen acquisition, gallery and evaluation lists from geometry-only feasibility."""
from collections import defaultdict, deque
from itertools import combinations
from pathlib import Path
import argparse
import json

import numpy as np

from scripts.phase6.dynamics.safety import MapGuard
from scripts.phase12.runtime import read, write, sha, files
from .acquire import FIRST, HASH
from .poses import camera, spec, PAIR, HEIGHTS


def split(sample, strata, count, rng):
    grouped = defaultdict(list)
    for j in sample:
        grouped[strata[j]].append(j)
    names = sorted(grouped)
    units = {k: (count * len(grouped[k])) // len(sample) for k in names}
    remainder = count - sum(units.values())
    order = sorted(names, key=lambda k: (-((count * len(grouped[k])) % len(sample)), k))
    for k in order[:remainder]:
        units[k] += 1
    result = []
    for k in names:
        ids = sorted(grouped[k])
        rng.shuffle(ids)
        result.extend(ids[:units[k]])
    if len(result) != count or len(set(result)) != count:
        raise ValueError("Unequal budget")
    return sorted(result)


def distance(a, b):
    # Exact 2D segment minima, including intersection and collinearity.
    def cross(x, y):
        return x[0]*y[1] - x[1]*y[0]

    def p_segment(point, line):
        rel, delta = point-line[0], line[1]-line[0]
        t = np.clip((rel@delta)/max(1.e-18, delta@delta), 0, 1)
        return np.linalg.norm(rel-t*delta)
    p, q = np.array(a), np.array(b)
    u, v, w = p[1]-p[0], q[1]-q[0], q[0]-p[0]
    d = cross(u,v)
    if d and 0 <= cross(w,v)/d <= 1 and 0 <= cross(w,u)/d <= 1:
        return 0.
    return float(min(p_segment(p[0],q), p_segment(p[1],q), p_segment(q[0],p), p_segment(q[1],p)))


def transfer(a, b, neighbors):
    q = deque([[a]])
    seen = {a}
    while q:
        track = q.popleft()
        if track[-1] == b:
            return track
        for n in neighbors[track[-1]]:
            if n not in seen:
                seen.add(n)
                q.append([*track,n])
    raise ValueError("No transfer route between allowed cells")


def guarded(cells, selected, guard):
    graph = defaultdict(list)
    clearance = {}
    for i, j in combinations(range(len(cells)), 2):
        a, b = cells[i], cells[j]
        if max(abs(a[k]-b[k]) for k in ("i","j")) == 1 and a["component"] == b["component"]:
            gap = guard.clearance(np.array(a["xy"]), np.array(b["xy"]))
            if gap >= guard.margin:
                graph[i].append(j)
                graph[j].append(i)
                clearance[i,j] = clearance[j,i] = float(gap)
    segments = {}
    for i in selected:
        code = str(cells[i]["component"])
        trail = segments.setdefault(code, [i])
        trail.extend(transfer(trail[-1], i, graph)[1:])
    used = [clearance[a,b] for walk in segments.values() for a,b in zip(walk,walk[1:])]
    return dict(transfers=segments, edges=len(used), min_gap_m=min(used), min_required_m=guard.margin,
                transfer_length_m=float(sum(np.linalg.norm(np.subtract(cells[a]["xy"],cells[b]["xy"]))
                     for walk in segments.values() for a,b in zip(walk,walk[1:]))))


def stations(cells, chosen):
    rows = []
    primary = sum(c["component"] == 1 for c in cells)
    for j, n in enumerate(chosen):
        cell = cells[n]
        axis = (cell["j"]+cell["i"]) % 4
        seg = ("main"+str(n * 4 // primary)) if cell["component"] == 1 else "island"
        for k in (axis,axis+4):
            site = f"b{len(rows)//2:03d}"
            for h in PAIR:
                view = camera(site, seg, cell["xy"], k*45, h, (len(rows)//2)/30)
                rows.append(dict(view, proposal_id=f"b{n:03d}a{k}_h{h:03d}", cell=n, stratum=f"{seg}_a{k}"))
    return rows


def assignments(rows):
    strata = [r["stratum"] for r in rows[::2]]
    random = np.random.default_rng(14001)
    ids = list(range(len(strata)))
    big = split(ids, strata, 90, random)
    small = split(big, strata, 36, random)
    alt = split(ids, strata, 90, np.random.default_rng(14002))
    replacement = dict(H=[], M90=big, M36=small, L=ids, M90_b=alt)
    groups = {group:[rows[2*i+int(i in low)]["id"] for i in ids] for group,low in replacement.items()}
    if not set(small) < set(big) or big == alt:
        raise ValueError("Wrong nested or repeat selections")
    return groups, replacement


def galleries(cells):
    left = list(range(len(cells)))
    chosen = []
    points = np.array([c["xy"] for c in cells])
    for _ in range(12):
        def order(i):
            d = (min(np.linalg.norm(points[i]-points[j]) for j in chosen) if chosen else cells[i]["clearance_m"])
            return -round(float(d),12), cells[i]["i"], cells[i]["j"]
        n = min(left, key=order)
        chosen.append(n)
        left.remove(n)
    for slot, n in enumerate(chosen):
        for axis in range(8):
            for h in PAIR:
                i = 8*slot+axis
                row = camera(f"g{i:03d}", f"anchor{slot:02d}", cells[n]["xy"], axis*45+22.5, h, i/30)
                yield dict(row, cell=n, proposal_id=f"g{n:03d}a{axis}_h{h:03d}")


def signature(row):
    return tuple(np.round([row["c2w"][0][3], row["c2w"][1][3], row["yaw_deg"]],9))


def validate(families, check, guard, routes):
    lookup = {r["id"]: r for r in check["frames"]}
    seen, clips = {}, defaultdict(list)
    for name, rows in families.items():
        members = defaultdict(list)
        for row in rows:
            prior = lookup[row.get("proposal_id",row["id"])]
            if prior["status"] != "PASS" or row["c2w"] != prior["c2w"]:
                raise ValueError("No all-height feasibility certificate")
            members[row["site"]].append(row)
        for site, views in members.items():
            expected = HEIGHTS if name in ("dev","confirm") else (18,) if name=="explore" else PAIR
            if ([round(r["height_m"]*100) for r in views] != list(expected)
                    or len({signature(r) for r in views}) != 1):
                raise ValueError("Invalid pairing")
            for v in views:
                np.testing.assert_array_equal(np.asarray(v["c2w"])[:3,:3], np.asarray(views[0]["c2w"])[:3,:3])
            key = signature(views[0])
            if key in seen:
                raise ValueError(f"Shared pose {name}.{site} and {seen[key]}")
            seen[key] = f"{name}.{site}"
            if name in ("dev","confirm","explore"):
                clips[views[0]["segment"]].append(key[:2])
    sep = []
    for s,t in combinations(routes, 2):
        d = distance([routes[s][k] for k in "ab"], [routes[t][k] for k in "ab"])
        gaps = [distance(a,b) for a in zip(clips[s],clips[s][1:]) for b in zip(clips[t],clips[t][1:])]
        sep.append(dict(first=s, second=t, centerline_m=d, camera_trace_m=min(gaps),
                        footprint_overlap=bool(d < guard.radius*2)))
    main = [r for r in sep if "explore" not in r["first"]+r["second"]]
    pair = [r for r in main if r["first"].startswith("dev") and r["second"].startswith("confirm")]
    if len(pair) != 16 or any(r["footprint_overlap"] for r in main):
        raise ValueError("Clips no longer have the projected separation")
    return dict(unique_stations=len(seen), bottom_gap_m=min(r["centerline_m"] for r in main),
        dev_confirm_gap_m=min(r["centerline_m"] for r in pair),
        dev_confirm_camera_gap_m=min(r["camera_trace_m"] for r in pair), distances=sep)


def freeze(proposal, checked, grid, model, out):
    settings, check = read(proposal/"proposal.json"), read(checked)
    if (settings["protocol"] != HASH or settings["map"] != sha(grid) or settings["model"] != sha(model)
            or check["input_sha256"] != sha(proposal/"candidates.json") or check["mode"] != "camera_check"):
        raise ValueError("Preflight identity mismatch")
    cells = settings["cells"]
    if check["rejected"]:
        raise ValueError("Resolve rejected bundles before assigning groups")
    guard = MapGuard(grid, read(model))
    if any(c["clearance_m"] < guard.margin for c in cells):
        raise ValueError("Cell under map margin")
    chosen = np.rint(np.linspace(0,len(cells)-1,181)).astype(int).tolist()
    walk = guarded(cells, chosen, guard)
    train = stations(cells, chosen)
    groups, replace = assignments(train)
    family = dict(build=train, gallery=list(galleries(cells)))
    candidates = read(proposal/"candidates.json")["frames"]
    for role in ("dev", "confirm", "explore"):
        family[role] = [r for r in candidates if r["id"].startswith(role)]
    assert [len(rows) for rows in family.values()] == [724,192,160,160,20]
    pair = validate(family, check, guard, settings["routes"])
    for name, rows in family.items():
        write(out/(name+".json"), spec(rows))
        if name != "build" and name != "explore":
            write(out/(name+"_low.json"), spec(r for r in rows if r["height_m"] == .18))
        if name == "gallery":
            write(out/"gallery_high.json", spec(r for r in rows if r["height_m"] == 1.4))
    write(out/"groups.json",groups)
    write(out/"replacement.json",replace)
    write(out/"selection.json", dict(cells=cells, selected=chosen,
          unused_for_181_station_budget=sorted(set(range(len(cells)))-set(chosen)),
          segment_lines=settings["routes"], build_transfers=walk))
    report = dict(phase="14", scene="icl", protocol_sha256=HASH, protocol_commit=FIRST,
                  proposal_sha256=sha(proposal/"proposal.json"), geometry_checks_sha256=sha(checked),
                  check_count=len(check["frames"]), rejected=check["rejected"],
                  min_clearance_m=min(r["center_clearance_m"] for r in check["frames"]),
                  counts={k:len(v) for k,v in family.items()}, spatial=pair, build_map=sha(grid),
                  repeat_overlap=len(set(replace["M90"]) & set(replace["M90_b"])), products=files(out))
    write(out/"lock.json",report)
    print(report["counts"], walk["min_gap_m"], pair["dev_confirm_gap_m"], pair["dev_confirm_camera_gap_m"],
          "M90 overlap", report["repeat_overlap"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("proposal","checked","grid","model","out"):
        cli.add_argument(field, type=Path)
    freeze(**vars(cli.parse_args()))
