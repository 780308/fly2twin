"""Export compact, traceable summaries after both frozen evaluations are complete.

No reranking or score changes. Pixel subsets, motion transitions and partitions
of the RGB residual are retrospective diagnostics, separate from full-image results.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import time

import numpy as np

from scripts.phase12.runtime import read, sha, write
from .evaluation import errors, rgb

RUNS = {"fr1": "run_002", "fr3": "run_001", "icl": "run_001"}


def table(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def distribution(x):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return {"n": 0}
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite observations")
    return dict(n=len(x), mean=float(x.mean()), min=float(x.min()), max=float(x.max()),
                **{f"p{p}": float(np.percentile(x, p)) for p in (10, 50, 90, 95)})


def compact(obj, omitted):
    return {k: v for k, v in obj.items() if k not in omitted}


def freeze_cameras(scene, run, out):
    # Neither these exported metadata nor these distances feed back into image ranking.
    with np.load(run/"survey/survey.npz") as s:
        train = [{"c2w": pose} for pose in s["rgb_c2w"][s["train"]]]
    groups = ("gallery", "dev") if scene == "fr1" else ("gallery", "dev", "confirm")
    distances = {}
    for split in groups:
        if scene == "icl":
            if split == "gallery":
                continue
            cameras = run/f"survey/{split}.npz"
            with np.load(cameras) as a, cameras.with_suffix(".csv").open() as file:
                frames = [dict(id=f"{split}_{r['frame_id']}", K=a["K"].tolist(), c2w=t.tolist(),
                               timestamp_s=float(r["rgb_s"]), depth_timestamp_s=float(r["depth_s"]))
                          for r, t in zip(csv.DictReader(file), a["rgb_c2w"], strict=True)]
        else:
            cameras = run/f"poses_{split}/views.json"
            frames = read(cameras)["frames"]
        t, deg, _ = errors(frames, train)
        rows = []
        for i, r in enumerate(frames):
            j = int(t[i].argmin())
            rows.append(dict(id=r["id"], rgb_s=r["timestamp_s"], depth_s=r["depth_timestamp_s"],
                             nearest_train_slot=j, distance_m=float(t[i, j]), angle_deg=float(deg[i, j]),
                             min_angle_deg=float(deg[i].min()), c2w=r["c2w"]))
            if r["K"] != frames[0]["K"]:
                raise ValueError("Heterogeneous camera calibrations")
        brief = dict(source_sha256=sha(cameras), K=frames[0]["K"], width=640, height=480,
                     convention="optical x right, y down, z forward, metres, integer pixel centres",
                     purpose="pose bookkeeping only" if scene == "icl" else "scoring only", frames=rows)
        (out/f"cameras_{scene}_{split}.json").write_text(json.dumps(brief, allow_nan=False) + "\n")
        if split != "gallery":
            distances[split] = {k: distribution([row[k] for row in rows])
                                for k in ("distance_m", "angle_deg", "min_angle_deg")}
    return distances


def verify_reports(root, run, split, out):
    key = f"{run.parent.name}_{split}"
    main = run/f"score_{split}/report.json"
    extra = root/f"ops/vr_scores_001/{key}/result/report.json"
    x, y = map(read, (main, extra))
    for file, group in (("gallery_sha256", "gallery"), ("query_sha256", split)):
        if not x[file] == y[file] == sha(run/f"poses_{group}/views.json"):
            raise ValueError(f"Request roster mismatch for {key}")
    for what in ("retrieval", "quality"):
        a, b = [d[what]["arms"] if what == "retrieval" else d[what] for d in (x, y)]
        for arm, data in a.items():
            if data != b[arm]:
                raise ValueError(f"Inconsistent {key}/{what}/{arm}")
    ret = y["retrieval"]
    if ret["common_count"] != 96 or any(a["failures"] for a in y["quality"].values()):
        raise ValueError("The post-hoc pixel analysis requires a complete roster")
    summary = {"main_sha256": sha(main), "with_vr_sha256": sha(extra), "main_recomputed_equal": True,
               "retrieval": dict(compact(ret, ("arms",)), arms={
                   k: compact(v, ("rows", "common_rows")) for k, v in ret["arms"].items()}),
               "quality": {k: compact(v, ("rows",)) for k, v in y["quality"].items()}}
    (out/f"{key}.csv").write_bytes(extra.with_name("scores.csv").read_bytes())
    return x, summary


def psnr(err):
    return -10 * np.log10(max(float(err.mean()) / 255**2, 1e-12))


def residuals(run, split, main, out):
    folders = {"photo": run/f"real_{split}", **{a: run/f"{split}_{a}" for a in "ABC"}}
    batches = {a: read(folder/"render_manifest.json")["frames"] for a, folder in folders.items()}
    logs = []
    for i, spec in enumerate(batches["photo"]):
        images, z, masks = {}, {}, {}
        for a, folder in folders.items():
            row = batches[a][i]
            if row["id"] != spec["id"] or row["status"] != "PASS" or sha(folder/row["image"]) != row["sha256"]:
                raise ValueError(f"Inconsistent pixel source {folder}")
            images[a] = rgb(folder/row["image"]).astype("f4")
            if a == "photo":
                actual = np.load(folder/row["depth"], allow_pickle=False)
            else:
                with np.load(folder/row["depth"], allow_pickle=False) as data:
                    masks[a], z[a] = data["valid"], data["z"]
        if not np.array_equal(masks["A"], masks["B"]) or not np.array_equal(z["A"], z["B"]):
            raise ValueError("A and B did not render the same surface")
        common = masks["A"] & masks["C"]
        paired = common & (actual > 0)
        record = dict(id=spec["id"], pixels=actual.size, measured=int((actual > 0).sum()),
                      mesh=int(masks["A"].sum()), C=int(masks["C"].sum()),
                      both=int(common.sum()), measured_both=int(paired.sum()))
        for a in "ABC":
            err = np.square(images[a] - images["photo"]).mean(axis=2, dtype="f8")
            gold = main["quality"][a]["rows"][i]
            np.testing.assert_allclose(psnr(err), gold["psnr_db"], atol=1e-7)
            if gold["id"] != record["id"] or gold["paired"] != (masks[a] & (actual > 0)).sum():
                raise ValueError("Inconsistent paired depth")
            delta = np.abs(actual[paired] - z[a][paired])
            record.update({f"{a}_rgb_mse_sum": float(err.sum()),
                           f"{a}_mesh_holes_mse_sum": float(err[~masks["A"]].sum()),
                           f"{a}_common_psnr_db": float(psnr(err[common])),
                           f"{a}_common_z_mae_mm": 1000 * float(delta.mean(dtype="f8")),
                           f"{a}_common_z_abs_gt_20cm": int((delta > .2).sum())})
        logs.append(record)
    table(out/f"{main['scene']}_{split}_support.csv", logs)
    def total(k):
        return sum(r[k] for r in logs)
    def mean(k):
        return total(k)/len(logs)
    gain = total("A_rgb_mse_sum") - total("C_rgb_mse_sum")
    holes = total("A_mesh_holes_mse_sum") - total("C_mesh_holes_mse_sum")
    return dict(n=len(logs), pixels=total("pixels"), paired=total("measured_both"),
                fractions={k: total(k)/total("pixels") for k in ("measured", "mesh", "C", "both", "measured_both")},
                A_to_C_mse_reduction_in_mesh_holes=holes/gain if gain else None,
                arms={a: dict(mean_common_psnr_db=mean(f"{a}_common_psnr_db"),
                              mean_common_z_mae_mm=mean(f"{a}_common_z_mae_mm"),
                              pooled_z_error_over_20cm=total(f"{a}_common_z_abs_gt_20cm")/total("measured_both"),
                              pooled_mse_share_in_mesh_holes=total(f"{a}_mesh_holes_mse_sum")/total(f"{a}_rgb_mse_sum"))
                      for a in "ABC"})


def motion(root, out):
    run = root/"fr1"/RUNS["fr1"]
    folders = {**{k: run/f"motion_{k}" for k in "ABC"}, "VR": root/"vr/fr1_001/c_views"}
    requests = run/"onboard/views.json"
    views = read(requests)["frames"]
    if len(views) != 602:
        raise ValueError("Incomplete fr1 sequence")
    records = [dict(id=r["id"], tick=r["tick"], t_s=r["timestamp_s"], phase=r["phase"]) for r in views]
    summary, pixel = {}, {}
    for a, folder in folders.items():
        manifest = read(folder/"render_manifest.json")
        if manifest.get("requests_sha256", manifest.get("views", {}).get("sha256")) != sha(requests):
            raise ValueError(f"Pose provenance mismatch for {folder}")
        last = None
        for n, (s, r) in enumerate(zip(views, manifest["frames"], strict=True)):
            if not (s["id"] == r["id"] and r["tick"] == n*4 and abs(r["timestamp_s"]-n/30) < 1e-9
                    and r["status"] == "PASS" and sha(folder/r["image"]) == r["sha256"]):
                raise ValueError(f"Missing or mistimed frame {a}/{n}")
            for k in ("c2w", "K", "base_c2w"):
                np.testing.assert_allclose(r[k], s[k], rtol=0, atol=1e-8)
            records[n][a+"_ms"] = r["observation_ms" if a == "VR" else "latency_ms"]
            if a == "VR":
                continue
            with np.load(folder/r["depth"], allow_pickle=False) as data:
                valid = data["valid"]
                if r["valid"] != valid.sum():
                    raise ValueError("Inconsistent motion mask")
                records[n][a+"_valid"] = r["coverage"]
                records[n][a+"_mask_flip"] = float((last != valid).mean()) if n else None
                records[n][a+"_adjacent_rgb8_mae"] = r["mean_abs_adjacent_rgb8"]
                last = valid
                if r["tick"] == 412:
                    pixel[a] = dict(uv=[323, 238], z_m=float(data["z"][238, 323]),
                                    valid=bool(valid[238, 323]), alpha8=int(data["alpha"][238, 323]),
                                    rgb8=rgb(folder/r["image"])[238, 323].tolist(), hash=r["sha256"])
        summary[a] = dict(n=len(records), failures=0, camera_sha256=sha(requests),
                          render_sha256=sha(folder/"render_manifest.json"))
        if a == "VR":
            continue
        for key in ("valid", "mask_flip", "adjacent_rgb8_mae"):
            k = a+"_"+key
            samples = [r for r in records if r[k] is not None]
            summary[a][key] = dict(distribution([r[k] for r in samples]),
                                   max_tick=max(samples, key=lambda r: r[k])["tick"],
                                   min_tick=min(samples, key=lambda r: r[k])["tick"])
    if any(r["A_valid"] != r["B_valid"] for r in records):
        raise ValueError("Inconsistent motion coverage")
    table(out/"motion.csv", records)
    return dict(arms=summary, t0412=pixel)


def export(root, out):
    tic = time.monotonic()
    out.mkdir(parents=True)
    results, near = {}, {}
    for scene, name in RUNS.items():
        run = root/scene/name
        near[scene] = freeze_cameras(scene, run, out)
        if scene == "icl":
            continue
        for split in near[scene]:
            main, summary = verify_reports(root, run, split, out)
            summary["exploratory"] = residuals(run, split, main, out)
            results[f"{scene}_{split}"] = summary
    write(out/"summary.json", dict(splits=results, nearest_train=near, motion=motion(root, out)))
    print(json.dumps(dict(pid=os.getpid(), seconds=time.monotonic()-tic,
                          summary_sha256=sha(out/"summary.json"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    export(**vars(parser.parse_args()))
