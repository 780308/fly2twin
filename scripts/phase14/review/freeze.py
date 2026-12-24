"""CPU replay using only camera lists, geometry-only receipts and one published depth pixel."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import platform
from pathlib import Path
import re
import shlex
import subprocess
import sys

import numpy as np
from scipy.spatial.distance import cdist

from scripts.phase14.review.published import ray_check, read


REPO = Path(__file__).resolve().parents[3]
STUDY = REPO / "study/phase14"
BASE = "fc38e431618cecccac3eb1e7c6f0c00439100447"
FROZEN = "ad2e8f1"
# Endpoints transcribed from the protocol committed before the pose lists.
ROUTES = {
    "dev0": [(-2.10,-1.55),(-2.10,-1.43)], "dev1": [(-2.10,-1.13),(-2.10,-1.045)],
    "dev2": [(-1.825,-1.40),(-1.825,-1.30)], "dev3": [(-1.825,-.98),(-1.825,-.89)],
    "confirm0": [(-1.55,-1.075),(-1.475,-1.025)], "confirm1": [(-1.55,-.725),(-1.485,-.725)],
    "confirm2": [(-1.175,-.665),(-1.125,-.585)], "confirm3": [(1.775,-1.165),(1.775,-.99)],
    "explore0": [(-1.36,-.874),(-1.265,-.815)], "explore1": [(-1.75,-1.145),(-1.694,-1.11)],
}


def git(*args):
    return subprocess.check_output(["git", "-C", str(REPO), *args])


def digest(data):
    return hashlib.sha256(data).hexdigest()


def selection(families, locked, group_files, track):
    # Quantities and axes are derived from ground cells, not the production's stratum strings.
    build = families["build"]["frames"][::2]
    strata = [f"{r['segment']}_a{round(r['yaw_deg']/45)}" for r in build]
    ids = range(len(build))

    def lottery(pool, target, rng):
        groups = defaultdict(list)
        for i in pool:
            groups[strata[i]].append(i)
        weights = {k: divmod(len(v)*target, len(pool)) for k,v in groups.items()}
        extra = sorted(groups, key=lambda k: (-weights[k][1], k))[:target - sum(q for q,_ in weights.values())]
        chosen = []
        for k in sorted(groups):
            seq = rng.permutation(sorted(groups[k]))
            chosen.extend(map(int, seq[:weights[k][0] + (k in extra)]))
        return sorted(chosen)

    rng = np.random.Generator(np.random.PCG64(14001))
    a = lottery(ids, 90, rng)
    b = lottery(a, 36, rng)
    c = lottery(ids, 90, np.random.Generator(np.random.PCG64(14002)))
    sets = dict(H=[], M36=b, M90=a, M90_b=c, L=list(ids))
    assert locked == sets
    for group, repl in sets.items():
        keys = [f"{r['site']}_h{18 if i in repl else 140:03d}" for i,r in enumerate(build)]
        assert keys == group_files[group] and len(set(keys)) == 362
    cells = track["cells"]
    selected = np.rint(np.linspace(0, len(cells)-1, 181)).astype(int)
    assert list(selected) == track["selected"]
    for j, row in enumerate(build):
        ix = selected[j//2]
        cell = cells[ix]
        assert cell["xy"] == row["base_xy_m"] and (cell["i"]+cell["j"])%4*45 + (j%2)*180 == row["yaw_deg"]
    # Re-derive FPS anchors from prior map centre positions in order of selection.
    xy = np.array([r["xy"] for r in cells])
    ranked = [r["clearance_m"] for r in cells]
    anchors = []
    for _ in range(12):
        i = min((j for j in range(len(cells)) if j not in anchors),
                key=lambda j: (-round(float(ranked[j]),12), cells[j]["i"], cells[j]["j"]))
        anchors.append(i)
        ranked = cdist(xy, xy[anchors]).min(axis=1)
    gallery = families["gallery"]["frames"][::2]
    for j,row in enumerate(gallery):
        assert row["cell"] == anchors[j//8] and row["yaw_deg"] == 22.5 + 45*(j%8)
    return dict(eligible_cells=len(cells), build_cells=len(selected), sites=len(build), low={k:len(v) for k,v in sets.items()},
                primary_alt_overlap=len(set(a)&set(c)), gallery_anchors=anchors)


def distance(a, b):
    # Closest points of closed segments. Intersecting supporting lines are tested
    # explicitly. The remaining cases attain the minimum at an endpoint.
    p, q = np.asarray(a), np.asarray(b)
    basis = np.column_stack((p[1]-p[0], q[0]-q[1]))
    if abs(np.linalg.det(basis)) > 1e-14:
        pair = np.linalg.solve(basis, q[0]-p[0])
        if np.all((pair >= 0) & (pair <= 1)):
            return 0.
    values = []
    for src, dst in ((p,q), (q,p)):
        d = dst[1]-dst[0]
        t = np.clip((src-dst[0]) @ d / np.dot(d,d), 0., 1.)
        values.extend(np.linalg.norm(src - dst[0] - t[:,None]*d, axis=1))
    return float(min(values))


def mapcheck(track, map_path):
    with np.load(map_path) as m:
        state = m["state_2d"]
        cell = float(m["resolution_m"])
        origin = m["grid_origin_m"][:2]
        footprint, margin = map(float, (m["envelope_radius_m"],m["min_margin_m"]))
        allowed = np.argwhere(m["center_allowed"]).tolist()
        components = m["components"]
    cells = track["cells"]
    expected = sorted(allowed,key=lambda ij: (components[tuple(ij)],ij[1],(-1)**ij[1]*ij[0]))
    points = np.array([c["xy"] for c in cells])
    assert [[c["i"],c["j"]] for c in cells] == expected
    np.testing.assert_allclose(points, origin+(np.array(expected)+.5)*cell,rtol=0,atol=1e-12)
    obstacles = origin+(np.argwhere(state!=0)+.5)*cell
    corners = cell*.5*np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
    boundary = origin+np.array(state.shape)*cell

    def clearance(ends):
        # Sufficient separating axes for a line and each axis-aligned grid square.
        # For disjoint convex sets, compare endpoint-box and corner-segment distances.
        p,q = ends
        delta = q-p
        midpoint = (q+p)/2
        normal = np.array([-delta[1],delta[0]])
        if np.any(np.all(abs(obstacles-midpoint) <= .5*(cell+abs(delta)),axis=1) &
                  (abs((obstacles-midpoint) @ normal) <= .5*cell*abs(normal).sum())):
            return -footprint
        endpoint_gaps = np.maximum(abs(ends[:,None,:]-obstacles)-cell/2,0)
        d = np.linalg.norm(endpoint_gaps,axis=2).min()
        if delta @ delta > 0:
            offsets = (obstacles[:,None,:]+corners-p).reshape(-1,2)
            t = np.clip((offsets @ delta)/(delta @ delta),0.,1.)
            d = min(d,np.linalg.norm(offsets-t[:,None]*delta,axis=1).min())
        return min(d,np.min(ends-origin),np.min(boundary-ends)) - footprint

    site_clearances = np.array([clearance(np.stack([p,p])) for p in points])
    np.testing.assert_allclose(site_clearances,[c["clearance_m"] for c in cells],rtol=0,atol=1e-9)
    edge_gaps = []
    total_length = 0.
    for tag,visit in track["build_transfers"]["transfers"].items():
        assert all(cells[ix]["component"] == int(tag) for ix in visit)
        assert {ix for ix in track["selected"] if cells[ix]["component"]==int(tag)} <= set(visit)
        for a,b in zip(visit,visit[1:]):
            assert max(abs(np.array(expected[a])-expected[b])) == 1
            edge_gaps.append(clearance(points[[a,b]]))
            total_length += np.linalg.norm(points[a]-points[b])
    routes = {name:clearance(np.array(seg)) for name,seg in ROUTES.items()}
    assert min(*edge_gaps,*routes.values()) >= margin
    assert min(edge_gaps) >= track["build_transfers"]["min_gap_m"]-1e-9
    assert abs(total_length-track["build_transfers"]["transfer_length_m"]) < 1e-9
    return dict(grid_sha256=digest(map_path.read_bytes()), footprint_radius_m=footprint, margin_m=margin,
                eligible_cells=len(expected), lowest_cell_clearance_m=site_clearances.min(), transfer_edges=len(edge_gaps),
                transfer_distance_m=total_length, exact_worst_transfer_clearance_m=min(edge_gaps),
                exact_route_clearances_m=routes)


def audit_poses(families, geometry, geometry_lock, selection_doc):
    unique, low = set(), {}
    checks = {r["id"]: r for r in geometry["frames"]}
    # No confirm gallery-opportunity, label or score files enter this function.
    k = [[420.,0.,319.5],[0.,420.,239.5],[0.,0.,1.]]
    lines = selection_doc["segment_lines"]
    groups = defaultdict(list)
    assert set(ROUTES) == set(lines)
    assert all(np.array_equal(ends,[lines[name]["a"],lines[name]["b"]]) for name,ends in ROUTES.items())
    for role, batch in families.items():
        assert (batch["K"], batch["width"], batch["height"], batch["pixel_centres"], batch["unit"]) == (k,640,480,"integer","metre")
        sites = defaultdict(list)
        for r in batch["frames"]:
            sites[r["site"]].append(r)
            pose = np.asarray(r["c2w"])
            yaw = np.deg2rad(r["yaw_deg"])
            c, s = np.cos(yaw), np.sin(yaw)
            x, y = r["base_xy_m"]
            extrinsic = [[s,0,c,x+.055*c],[-c,0,s,y+.055*s],[0,-1,0,r["height_m"]],[0,0,0,1]]
            assert np.max(abs(pose-np.array(extrinsic))) < 1e-12
            assert r["K"] == k and r["width"] == 640 and r["height"] == 480
            check = checks[r.get("proposal_id",r["id"])]
            assert check["c2w"] == r["c2w"] and check["status"] == "PASS"
        heights = [1.4,.18] if role in ("build","gallery") else [.18] if role == "explore" else [1.4,.8,.4,.18]
        for site, views in sites.items():
            assert [v["height_m"] for v in views] == heights
            m = np.array([r["c2w"] for r in views])
            assert np.all(m[:,:3,:3] == m[0,:3,:3]) and np.all(m[:,:2,3] == m[0,:2,3])
            sig = tuple(np.round(m[0,:2,3],10)) + tuple(np.round(m[0,:3,:3].ravel(),10))
            assert sig not in unique
            unique.add(sig)
            if role in ("dev","confirm","explore"):
                group = groups[views[-1]["segment"]]
                i = len(group)
                seg_index = int(views[-1]["segment"][-1])
                assert abs((9+90*seg_index+9*(i-4.5))%360-views[-1]["yaw_deg"]) < 1e-12
                ln = lines[views[-1]["segment"]]
                a,b = np.array(ln["a"]),np.array(ln["b"])
                assert np.linalg.norm(np.array(views[-1]["base_xy_m"]) - (a+(b-a)*(i+.5)/10)) < 1e-12
                group.append(m[-1,:2,3])
        low[role] = [r for r in batch["frames"] if r["height_m"] == .18]
    assert len(unique) == 558 and all(len(v)==10 for v in groups.values())
    distances = []
    for i,j in combinations(lines,2):
        a,b = [[lines[n][field] for field in ("a","b")] for n in (i,j)]
        d = distance(a,b)
        optical = min(distance(c,e) for c in zip(groups[i],groups[i][1:]) for e in zip(groups[j],groups[j][1:]))
        distances.append(dict(first=i,second=j,base_m=d,camera_m=optical,footprint_overlap=d<.268))
    main = [r for r in distances if "explore" not in r["first"]+r["second"]]
    across = [r for r in main if r["first"][:-1] != r["second"][:-1]]
    limits = dict(bottom_gap_m=min(r["base_m"] for r in main), dev_confirm_gap_m=min(r["base_m"] for r in across),
                  dev_confirm_camera_gap_m=min(r["camera_m"] for r in across))
    assert all(abs(v-geometry_lock[k])<1e-9 for k,v in limits.items())
    nearest = {}
    p = np.array([r["c2w"] for r in low["build"]])
    for name in ("dev","confirm"):
        v = np.array([r["c2w"] for r in low[name]])
        distances_xy = cdist(v[:,:2,3],p[:,:2,3])
        near_idx = distances_xy.argmin(axis=1)
        near_dist = distances_xy.min(axis=1)
        angles = np.rad2deg(np.arccos(np.clip((np.einsum("nij,nij->n", v[:,:3,:3], p[near_idx,:3,:3])-1)/2,-1,1)))
        nearest[name] = dict(nearest_build_xy_min_median_max_m=np.quantile(near_dist,[0,.5,1]).tolist(),
                             corresponding_rotation_min_median_max_deg=np.quantile(angles,[0,.5,1]).tolist())
    return dict(**limits, footprints_overlapping_main=sum(r["footprint_overlap"] for r in main), all_main_pairs=len(main),
                across_pairs=len(across), unique_xy_rotation_combinations=len(unique), nearest_build=nearest, by_pair=distances)


def isolation(run, previous):
    grid = previous / "icl/run_001/A/scene"
    source = previous / "icl/reference_001/raw"
    expected = {
        "proposal": [grid/"costmap.npz",grid/"model.json",STUDY/"protocol.md"],
        "check": [source/"living-room.mtl",source/"living-room.obj",previous/"icl/run_001/survey/world.json",
                  previous/"physical/run_001/official_pov_001/living_room_code.tgz",run/"proposal/candidates.json"],
        "lists": [grid/"costmap.npz",grid/"model.json",run/"proposal/candidates.json",
                  run/"proposal/proposal.json",run/"check/data/manifest.json"],
    }
    receipt = {}
    for stage, allowed in expected.items():
        state = read(run/f"_state/{stage}.json")
        assert state["exit"] == 0 and state["status"] == "complete"
        assert "--unshare-all" in state["command"] and "--dev-bind" not in state["command"]
        trace = Path(state["log"]).with_name("open.trace")
        paths = set()
        for line in trace.read_text(errors="replace").splitlines():
            if "O_WRONLY" in line or "O_DIRECTORY" in line:
                continue
            m = re.search(r'= [0-9]+<([^>]+)>$',line)
            if not m:
                continue
            path = Path(m[1])
            if (path.is_relative_to(run) or path.is_relative_to(previous) or path.is_relative_to(STUDY)) and not path.is_relative_to(run/stage):
                paths.add(path)
        assert set(allowed) == paths, (stage, paths.symmetric_difference(allowed))
        source_delta = [f for f,h in state["code"].items() if digest(git("show",f"{FROZEN}:{f}")) != h]
        assert not source_delta
        receipt[stage] = dict(successful_input_opens=[str(p) for p in sorted(paths)],
                              trace_sha256=digest(trace.read_bytes()),opened_code_files=len(state["code"]),
                              started=state["start"],ended=state["end"],matches_frozen_code=True,
                              elapsed_s=state["seconds"],rss_kib=state["peak_rss_kib"])
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    project = REPO.parent
    previous = project/"fly2twin_work/phase13_real2sim"
    scene = project/"fly2twin_work/phase14_robot_view/icl"
    run = scene/"main_001"
    lock = read(STUDY/"lists/lock.json")
    git("merge-base","--is-ancestor",BASE,FROZEN)
    assert lock["protocol_sha256"] == digest(git("show", f"{BASE}:study/phase14/protocol.md")) == digest((STUDY/"protocol.md").read_bytes())
    for name in [*lock["products"],"lock.json"]:
        frozen = git("show", f"{FROZEN}:study/phase14/lists/{name}")
        assert frozen == (STUDY/"lists"/name).read_bytes() == (run/"lists"/name).read_bytes()
        if name!="lock.json":
            assert digest(frozen) == lock["products"][name]
    geometry_path=run/"check/data/manifest.json"
    assert digest(geometry_path.read_bytes()) == lock["geometry_checks_sha256"]
    geometry = read(geometry_path)
    assert geometry["mode"]=="camera_check" and geometry["rejected"]==0 and len(geometry["frames"])==6548
    families = {k:read(STUDY/f"lists/{k}.json") for k in ("build","gallery","dev","confirm","explore")}
    for role in ("gallery","dev","confirm"):
        assert read(STUDY/f"lists/{role}_low.json")["frames"] == [r for r in families[role]["frames"] if r["height_m"]==.18]
    assert read(STUDY/"lists/gallery_high.json")["frames"] == [r for r in families["gallery"]["frames"] if r["height_m"]==1.4]
    track = read(STUDY/"lists/selection.json")
    result = dict(status="PASS", started_utc=datetime.now(timezone.utc).isoformat(), process_python=sys.executable,
                  python_version=platform.python_version(),numpy_version=np.__version__, run="review_freeze_001",
                  command=shlex.join([sys.executable,"-B","-m","scripts.phase14.review.freeze",str(args.out)]),cwd=str(REPO),
                  protocol_commit=BASE,list_commit=git("rev-parse",FROZEN).decode().strip(),protocol_sha256=lock["protocol_sha256"],
                  reviewer_code={n:digest((Path(__file__).parent/n).read_bytes()) for n in ("freeze.py","published.py")},
                  selected=selection(families,read(STUDY/"lists/replacement.json"),read(STUDY/"lists/groups.json"),track),
                  old_map_geometry=mapcheck(track,previous/"icl/run_001/A/scene/costmap.npz"),
                  geometry=audit_poses(families,geometry,lock["spatial"],track),
                  process_reads=isolation(run,previous),
                  ray=ray_check(REPO,previous,scene/"sensor_calibration_002"))
    result["ended_utc"]=datetime.now(timezone.utc).isoformat()
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("PASS",result["selected"]["sites"],result["geometry"]["dev_confirm_gap_m"],result["ray"]["obj_z_m"])


if __name__ == "__main__":
    main()
