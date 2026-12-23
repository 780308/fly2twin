"""Export the recorded trials for a portable file:// reader. No network or runtime server."""
import argparse
import base64
import csv
import json
from pathlib import Path
import subprocess

import numpy as np

from scripts.phase12.runtime import REPO, read, sha
from .report import RUNS

STUDY = REPO/"study/phase13"
SETS = ["fr3_confirm", "fr3_dev", "fr1_dev"]
Z_VIEWS = {"fr3_confirm": {"confirm_007", "confirm_008", "confirm_024", "confirm_027",
                           "confirm_018", "confirm_031", "confirm_030"},
           "fr3_dev": {"dev_029", "dev_032", "dev_008"},
           "fr1_dev": {"legacy_257", "extra_070"}}


def rows(rel):
    with (STUDY/rel).open() as f:
        return list(csv.DictReader(f))


def compact(row, fields):
    return {k: row[k] for k in fields.split()}


def depth(data, good):
    # Exact per-sample measurements to nearest mm, not interpolated screen colours.
    sampled = np.where(good & np.isfinite(data) & (data > 0), data, 0)[2::4, 2::4]
    if sampled.shape != (120,160) or sampled.max() >= 65:
        raise ValueError("Unexpected optical depth range")
    return base64.b64encode((sampled*1000).round().astype("<u2").tobytes()).decode()


def bundle_views(root, out, ffmpeg):
    previews = out/"views"
    previews.mkdir(exist_ok=True)
    all_sets, raw, identity = {}, {}, {}
    for key in SETS:
        scene, split = key.split("_")
        run = root/scene/RUNS[scene]
        item = {}
        for r in rows(f"visual/{key}.csv"):
            item.setdefault(r["id"], {})[r["arm"]] = compact(
                r, "matchable eligible_count best first_five translation_m rotation_deg top1 top5 "
                "psnr_db lpips_alex coverage depth_mae_m paired measured")
        if len(item) != (20 if scene == "fr1" else 40):
            raise ValueError("Query roster incomplete")
        all_sets[key] = item
        folders = [run/f"real_{split}"]+[run/f"{split}_{arm}" for arm in "ABC"]
        frames = [{r["id"]: r for r in read(p/"render_manifest.json")["frames"]} for p in folders]
        for name, scores in item.items():
            if set(scores) != {"photo", "A", "B", "C", "VR"} or any(name not in f for f in frames):
                raise ValueError(f"Unpaired query {name}")
            frame_id = scene+"_"+name
            files = []
            rec = []
            for p, rs in zip(folders, frames, strict=True):
                r = rs[name]
                f = p/r["image"]
                if sha(f) != r["sha256"] or r["status"] != "PASS":
                    raise ValueError(f"Rejected image {f}")
                files.extend(["-i", str(f)])
                rec.append(r["sha256"])
            target = previews/(frame_id+".webp")
            # Transcode copies of the four actual images, in the same order for every trial.
            subprocess.run([str(ffmpeg), "-nostdin", "-v", "error", "-y", "-filter_complex_threads", "2",
                            *files, "-filter_complex", "[0:v][1:v]hstack[a];[2:v][3:v]hstack[b];"
                            "[a][b]vstack,scale=720:540:flags=lanczos", "-frames:v", "1",
                            "-c:v", "libwebp", "-quality", "80", "-threads", "2", str(target)], check=True)
            identity[frame_id] = dict(inputs=rec, webp=sha(target))
            if name in Z_VIEWS[key]:
                z = []
                digests = []
                for i, (folder, f) in enumerate(zip(folders, frames, strict=True)):
                    path = folder/f[name]["depth"]
                    digests.append(sha(path))
                    if i == 0:
                        a = np.load(path, allow_pickle=False)
                        valid = (a > 0) & np.isfinite(a)
                        z.append(depth(a, valid))
                    else:
                        with np.load(path, allow_pickle=False) as d:
                            if (valid & d["valid"]).sum() != int(scores["ABC"[i-1]]["paired"]):
                                raise ValueError(f"Depth support drift {path}")
                            z.append(depth(d["z"], d["valid"]))
                if z[1] != z[2]:
                    raise ValueError("A/B require the same first hit")
                raw[frame_id] = [z[0], z[1], z[3]]
                identity[frame_id]["depths"] = digests
    if len(raw) != sum(map(len,Z_VIEWS.values())):
        raise ValueError("Missing depth records")
    return all_sets, raw, identity


def bundle_paths(root):
    pathdir = root/"physical/admission_001"
    docs = {}
    for scene in RUNS:
        for split, count in (("dev", 44), ("confirm", 20)):
            key = f"{scene}_{split}"
            ref = {r["id"]: r for r in read(pathdir/f"conventional/{scene}/{split}/paths.json")["paths"]}
            passes = [{r["id"]: r for r in read(pathdir/f"pass_0{n}/{scene}/{split}/admission/admission.json")["paths"]}
                      for n in (1, 2)]
            records = []
            for r in rows(f"physical/{key}_paths.csv"):
                name = r["id"]
                d, other = [a[name] for a in passes]
                if compact(d, "waypoints original admission") != compact(other, "waypoints original admission"):
                    raise ValueError("D replay drift")
                q = ref[name]
                guard = q["fixed_segment"]["grid"]["body"]
                grid = q["connectivity"]["grid"]["body"]
                if guard["status"] != r["grid_body_status"] or grid["status"] != r["grid_connectivity"]:
                    raise ValueError("Path labels differ")
                coords = lambda a: [[round(x,7), round(y,7)] for x,y,*_ in (a or [])]
                detail = compact(r, "id grid_body_status usd_body_status gt_body_status "
                                 "grid_with_margin_status usd_with_margin_status gt_with_margin_status "
                                 "grid_path_length_m grid_path_usd_body grid_connectivity D_path_length_anchored_xy_m "
                                 "D_body_anchor_sweep_usd D_margin_anchor_sweep_usd D_body_anchor_sweep_gt "
                                 "D_margin_anchor_sweep_gt D_direct_segment_reachable "
                                 "usd_body_nearest_obstacle_distance_lower_m gt_body_nearest_obstacle_distance_lower_m")
                detail.update(segment=coords([d["start"],d["goal"]]), grid=coords(grid.get("waypoints")),
                              D=coords(d.get("waypoints")), decision=d["admission"], unknown=guard["unknown_cells"])
                records.append(detail)
            if len(records) != count:
                raise ValueError("Path count drift")
            docs[key] = records
    return docs


def export(root, out):
    out.mkdir(parents=True, exist_ok=True)
    ffmpeg = REPO/read(REPO/"scripts/phase12/server.json")["ffmpeg"]
    clock = [compact(r, "tick phase path_m map_gap_m mesh_coverage gaussian_coverage") for r in rows("media/clock.csv")]
    if [int(r["tick"]) for r in clock] != list(range(0,2408,4)):
        raise ValueError("Video clock drift")
    paths = bundle_paths(root)
    visuals, probes, identity = bundle_views(root, out, ffmpeg)
    values = dict(clock=clock, paths=paths, visuals=visuals, depths=probes)
    (out/"data.js").write_text("window.EXPERIMENT="+json.dumps(values, ensure_ascii=False, separators=(",",":"),
                                                               allow_nan=False)+";\n")
    (out/"sources.json").write_text(json.dumps(dict(
        order=["real","A","B","C"], media="media/fr1_onboard.mp4", video_sha256=sha(STUDY/"media/fr1_onboard.mp4"),
        data_sha256=sha(out/"data.js"), sources=identity), indent=2)+"\n")
    print("ticks", len(clock), "path queries", sum(map(len,paths.values())), "visual queries", len(identity),
          "depth samples", len(probes), "data SHA", sha(out/"data.js"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.root.resolve(), args.out.resolve())
