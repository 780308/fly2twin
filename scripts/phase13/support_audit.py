"""Diagnostic only. Reproject low-view surface hypotheses to raw build depth at depth timestamps."""
import argparse
import csv
import os
from pathlib import Path
import time

import cv2
import numpy as np

from scripts.phase12.runtime import read, sha, write

TOLS = (.025, .05, .10)
Y, X = np.mgrid[4:480:8, 4:640:8]
UV = np.c_[X.ravel(), Y.ravel(), np.ones(X.size)]


def samples(root, scene, run, wheel, other):
    if scene == "fr1":
        file = run/"onboard/views.json"
        all_poses = read(file)["frames"]
        selected = [all_poses[i] for i in np.rint(np.linspace(0, len(all_poses)-1, 9)).astype(int)]
        dirs = {"A": run/"motion_A/depth", "C": run/"motion_C/depth"}
    else:
        file = wheel/scene/"requests.json"
        selected = read(file)["frames"]
        dirs = {"A": wheel/scene}
        if scene == "icl":
            dirs["reference"] = other/scene
        else:
            dirs["C"] = other/scene/"pilot_C/depth"
    if len(selected) != 9:
        raise ValueError("Wrong sample size")
    arrays = []
    for r in selected:
        pose = np.array(r["c2w"])
        directions = np.linalg.solve(r["K"], UV.T).T @ pose[:3, :3].T
        frame, masks = {}, {}
        for label, folder in dirs.items():
            path = folder/(r["id"]+".npz")
            with np.load(path, allow_pickle=False) as d:
                mask, z = d["valid"][Y, X].ravel(), d["z"][Y, X].ravel()
                if np.any(mask & ((z <= 0) | ~np.isfinite(z))):
                    raise ValueError(f"Invalid prediction {path}")
                masks[label] = mask
                frame[label] = (pose[:3, 3]+directions*z[:, None], z, sha(path))
        if scene == "icl":
            labels = {"OBJ_mesh_missed": ("reference", masks["reference"] & ~masks["A"]),
                      "OBJ_mesh_hit": ("reference", masks["reference"] & masks["A"])}
        else:
            labels = {"A": ("A", masks["A"]), "C": ("C", masks["C"])}
        for label, (key, mask) in labels.items():
            arrays.append((label, r["id"], frame[key][0][mask], frame[key][1][mask], frame[key][2]))
    return file, arrays


def votes(raw, roster, train, depth_cameras, intrinsics, identity, xyz):
    # 0 = outside the range/frustum or no measurement, 1 = observed within tolerance,
    # 2 = point on the free ray segment before a more distant return, 3 = behind the return.
    n = len(xyz)
    seen, free, occluded = np.zeros((3, len(TOLS), n), dtype="u2")
    ids = []
    for i in train:
        item = roster[i]
        if item["training"] != "True" or item.get("group", "build") != "build":
            raise ValueError("Unexpected split")
        f = (raw/item["depth"]).resolve(strict=True)
        if not f.is_relative_to(raw) or sha(f) != identity[item["depth"]]:
            raise ValueError("Raw depth identity mismatch")
        ids.append(item["depth"])
        image = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if image.shape != (480, 640) or image.dtype != np.uint16:
            raise ValueError(f"Invalid depth map: {f}")
        pose = depth_cameras[i]
        local = (xyz-pose[:3, 3]) @ pose[:3, :3]
        z = local[:, 2]
        ix = np.flatnonzero((z >= .5) & (z <= 6.))
        uv = local[ix] @ intrinsics.T
        u, v = np.rint(uv[:, :2]/uv[:, 2, None]).astype("i4").T
        good = (u >= 0) & (v >= 0) & (u < 640) & (v < 480)
        ids_ok = ix[good]
        actual = image[v[good], u[good]] / 5000.
        keep = (actual >= .5) & (actual <= 6.)
        ids_ok = ids_ok[keep]
        diff = actual[keep]-z[ids_ok]
        for j, tol in enumerate(TOLS):
            seen[j, ids_ok[np.abs(diff) <= tol]] += 1
            free[j, ids_ok[diff > tol]] += 1
            occluded[j, ids_ok[diff < -tol]] += 1
    if len(set(ids)) != 362:
        raise ValueError("Expected exactly 362 unique build depths")
    return seen, free, occluded, ids


def summarize(seen, free, occ):
    if np.any(seen+free+occ > 362):
        raise ValueError("Double counted frames")
    return dict(n=seen.shape[-1], by_tolerance_m={
        str(t): dict(no_test=int(np.sum(s+f+o == 0)), behind_only=int(np.sum((s+f == 0) & (o > 0))),
                     support_any=int(np.sum(s > 0)), support_3=int(np.sum(s >= 3)),
                     free_3_no_support=int(np.sum((f >= 3) & (s == 0))),
                     conflicting_3_both=int(np.sum((s >= 3) & (f >= 3))))
        for t, s, f, o in zip(TOLS, seen, free, occ, strict=True)})


def audit(root, scene, wheel, other, out):
    tic = time.monotonic()
    run = root/scene/("run_002" if scene == "fr1" else "run_001")
    raw = Path(read(run/"run.json")["raw"]).resolve(strict=True)
    identity = read(run/"raw.json")
    file, items = samples(root, scene, run, wheel, other)
    xyz = np.concatenate([x[2] for x in items])
    with (run/"survey/frames.csv").open() as f:
        roster = list(csv.DictReader(f))
    with np.load(run/"survey/survey.npz", allow_pickle=False) as s:
        train, poses, K = s["train"], s["depth_c2w"], s["K"]
        height = s["rgb_c2w"][train, 2, 3]
    seen, free, occ, ids = votes(raw, roster, train, poses, K, identity, xyz)
    log, labels, start = [], [], 0
    arrays = {}
    for label, name, points, z, digest in items:
        end = start+len(points)
        a, b, c = [v[:, start:end] for v in (seen, free, occ)]
        arrays[label+"_"+name] = np.stack([a, b, c])
        log.append(dict(group=label, id=name, source_sha256=digest, **summarize(a, b, c)))
        labels.extend([label]*len(points))
        start = end
    np.savez_compressed(out/(scene+".npz"), **arrays)
    results = dict(train_depth_ids=ids, num_queries=len(xyz), groups={}, frames=log)
    for key in sorted(set(labels)):
        mask = np.array(labels) == key
        results["groups"][key] = summarize(seen[:, mask], free[:, mask], occ[:, mask])
        group = results["groups"][key]
        print(scene, key, group["n"], group["by_tolerance_m"]["0.05"], flush=True)
    write(out/(scene+".json"), results)
    return dict(train=len(train), rgb_camera_z_min_m=float(height.min()), rgb_camera_z_max_m=float(height.max()),
                rgb_camera_z_median_m=float(np.median(height)), camera_sha256=sha(file),
                survey_sha256=sha(run/"survey/survey.npz"), selected=[x[1] for x in items[::2]],
                seconds=time.monotonic()-tic, groups=results["groups"], log_sha256=sha(out/(scene+".json")),
                votes_sha256=sha(out/(scene+".npz")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "wheel", "other", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True)
    record = dict(pid=os.getpid(), code_sha256=sha(Path(__file__)), sampling=[4, 4, 8], scenes={})
    for key in ("fr1", "fr3", "icl"):
        record["scenes"][key] = audit(args.root, key, args.wheel, args.other, args.out)
        write(args.out/"summary.json", record)
