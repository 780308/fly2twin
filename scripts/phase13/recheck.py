"""Connect immutable first receipts to independent replays and audit identical physics and frames."""
import argparse
from pathlib import Path
import csv

import numpy as np

from scripts.phase12.runtime import REPO, read, sha, write
from .wheels import both


def compare_wheels(run, a, b):
    with (run/"trajectory_tum_patrol.csv").open() as f:
        rows = list(csv.DictReader(f))
    rot = both(lambda k: np.array([float(r[k]) for r in rows]))
    if rot != b["wheel_rotation"]:
        raise ValueError("Signed angle summary disagrees with raw rotation samples")
    old = a.get("shaft_travel_rad", a.get("wheel_travel_rad"))
    if old != {k: v["raw_readout_span_rad"] for k, v in rot.items()}:
        raise ValueError("Old field was not the wrapped angle span")
    return dict(previous_span_rad=old, corrected=rot, ticks=len(rows))


def replay(w, out):
    run = w/"fr1/run_002"
    refresh = read(run/"state/paired_physics.json")["attempt"]
    previous = run/"superseded"/refresh
    files = ("trajectory_tum_patrol.csv", "contacts_tum_patrol.csv", "rigid_link_poses.jsonl")
    before, after = [read(d/"paired_physics/replay.json") for d in (previous, run)]
    result = dict(archived=str(previous), first_sha256=sha(previous/"paired_physics/replay.json"),
                  latest_sha256=sha(run/"paired_physics/replay.json"),
                  fr1=compare_wheels(run/"dry", before["A"], after["A"]), motion={})
    for key in ("A", "B"):
        for k, v in before[key].items():
            if k != "shaft_travel_rad" and v != after[key][k]:
                raise ValueError("Changed wheel check beyond angle metadata")
    for name in ("fr3", "icl"):
        origins = [w/f"physical/wheel_{i:03d}"/name for i in (1, 2)]
        initial, second = [read(p/"record.json") for p in origins]
        result[name] = compare_wheels(origins[0]/"drive", initial["physical"], second["physical"])
        p, q = [read(d/"drive/physics_validation.json") for d in origins]
        if {k for k in p if p[k] != q[k]} - {"elapsed_wall_s"} or p.keys() != q.keys():
            raise ValueError(f"Physical replay changed for {name}")
        paths = ["drive/"+f for f in (*files, "case_spec.json", "code.sha256")] + ["requests.json"]
        paths += [r["image"] for r in initial["camera"]["samples"]]
        paths += [Path(r["image"]).stem+".npz" for r in initial["camera"]["samples"]]
        for path in paths:
            if sha(origins[0]/path) != sha(origins[1]/path):
                raise ValueError(f"Different replays of {name}/{path}")
        result[name].update(same=paths, final=second, initial_record=sha(origins[0]/"record.json"))
    for arm in "ABC":
        folder = "motion_"+arm
        first, second = [read(p/folder/"render_manifest.json") for p in (previous, run)]
        first_receipt = read(w/f"ops/shaft_correction_001/{folder}.json")
        second_receipt = read(run/f"state/{folder}.json")
        changed = [k for k, v in first_receipt["files"].items() if second_receipt["files"].get(k) != v]
        if changed != ["render_manifest.json"] or first_receipt["files"].keys() != second_receipt["files"].keys():
            raise ValueError(f"Unexpected changed files: {changed[:5]}")
        if first["requests_sha256"] != second["requests_sha256"] or len(first["frames"]) != 602:
            raise ValueError("Different request manifest")
        for x, y in zip(first["frames"], second["frames"], strict=True):
            for k, v in x.items():
                if k not in ("latency_ms", "seconds_from_load_start") and v != y[k]:
                    raise ValueError(f"Replay inequality on {arm}: {k}")
        result["motion"][arm] = dict(first=first["stats"], repeat=second["stats"],
                                     first_manifest=first_receipt["files"]["render_manifest.json"],
                                     repeat_manifest=second_receipt["files"]["render_manifest.json"],
                                     unchanged_rgb=602, unchanged_depth=602)
    for name, scene, requested in (("fr1", run, run/"onboard/views.json"),
                                  ("fr3", w/"fr3/run_001", w/"physical/wheel_001/fr3/requests.json")):
        poses = [np.stack([r["c2w"] for r in read(f)["frames"]])
                 for f in (scene/"poses_gallery/views.json", requested)]
        g, q = poses
        distances = np.linalg.norm(q[:, None, :3, 3]-g[None, :, :3, 3], axis=2)
        result[name]["onboard_vs_gallery"] = dict(n=len(q), gallery=len(g), max_z_m=float(q[:, 2, 3].max()),
            min_gallery_height_m=float(g[:, 2, 3].min()), closest_m=float(distances.min()),
            within_half_m=int(np.sum(np.any(distances <= .5, axis=1))))
    write(out/"wheel_repeat.json", result)


def cold(w, root, out):
    from .ledger import attempts
    results = {}
    for name in ("fr1", "fr3", "icl"):
        old = w/name/("run_002" if name == "fr1" else "run_001")
        new = root/"runs"/name/"run_001"
        role = "run_002" if name == "fr1" else "run_001"
        if read(old/"raw.json") != read(new/"raw.json"):
            raise ValueError(f"Rehydrated {name} raw manifest differs")
        if read(old/"run.json")["raw"] == read(new/"run.json")["raw"]:
            raise ValueError(f"Reused input path for {name}")
        paths = ["A/scene/"+p for p in ("appearance.png", "costmap.npz", "measured_collision.usdc",
                  "route.json", "scene.usda", "survey_visual.usdc", "robot_visual.usdc", "burger_dynamics.usda")]
        paths += ["A/first.png", "A/first_z_m.npy", "queries/paths.json", "survey/frames.csv",
                  "survey/registered_rgbd_tsdf.ply", "navigation/map/observed_free_map.npz"]
        if name == "fr1":
            paths += ["dry/trajectory_tum_patrol.csv", "dry/rigid_link_poses.jsonl",
                      "dry/contacts_tum_patrol.csv", "onboard/views.json"]
        expected = {k: sha(old/k) for k in paths}
        actual = {k: sha(new/k) for k in paths}
        changed = {k: v for k, v in actual.items() if expected[k] != v}
        runs = [a for a in attempts(root/"runs") if Path(a["run"]) == new]
        if len(runs) != 2 or any(r["exit_code"] != 0 for r in runs) or runs[0]["reused"]:
            raise ValueError("Expected a clean build followed by a fresh independent verify")
        traces = []
        for f in sorted(new.glob("logs/*/*.isolation.json")):
            a = read(f)
            if a["forbidden_reads"]:
                raise ValueError(f"Gaussian dependency in {f}")
            traces.append(dict(stage=f.name, sha256=sha(f), forbidden=len(a["forbidden_reads"])))
        results[name] = dict(baseline=role, sha256=expected, changed=changed, match=len(paths)-len(changed),
                             n=len(paths), run=runs, isolation=traces)
        print(name, len(paths), "products, changes:", list(changed), runs[0]["stage_finish_s"])
    write(out/"cold.json", dict(acquisition=read(root/"data/acquisition.json"), scenes=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cold", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cold:
        cold(args.root.resolve(), args.cold.resolve(), args.out)
    else:
        replay(args.root.resolve(), args.out)
