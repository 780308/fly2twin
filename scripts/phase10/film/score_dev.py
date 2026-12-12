"""Score matching unwarped native Isaac views against the unchanged TUM photographs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torchmetrics
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from scripts.phase9.visual.input_data import digest
from scripts.phase10.film.geometry import camera_from_hydra


def read(path):
    return json.loads(path.read_text())


def score(metric, a, b):
    s = np.mean((a.astype("f4") - b.astype("f4"))**2, dtype=np.float64) / 255**2
    tensors = [torch.from_numpy(p.copy()).permute(2, 0, 1)[None].float() / 255. for p in (a, b)]
    with torch.inference_mode():
        distance = float(metric(*tensors))
        metric.reset()
    return {"psnr_db": float(-10*np.log10(max(s, 1e-12))), "lpips_alex": distance,
            "rmse_8bit": float(np.sqrt(s)*255), "pixels": int(a.shape[0]*a.shape[1])}


def mean(rows):
    return {"n": len(rows),
            **{k: float(np.mean([r[k] for r in rows])) for k in ("psnr_db", "lpips_alex", "rmse_8bit")}}


def compare(base, candidate):
    psnr = candidate["psnr_db"] - base["psnr_db"]
    lpips = candidate["lpips_alex"] - base["lpips_alex"]
    relative = -lpips / base["lpips_alex"]
    return {"psnr_gain_db": psnr, "lpips_change": lpips, "lpips_relative_improvement": relative,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": (relative >= .10 and psnr >= -.2) or (psnr >= 1. and relative >= -.02)}


def image(path):
    with Image.open(path) as handle:
        return np.asarray(handle.convert("RGB"))


def montages(plan, images, arms, out):
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 21)
    small = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 17)
    names = ("原始照片", *arms)
    for frame in plan["frames"]:
        label = frame["label"]
        if not frame["diagnostic_roi"]:
            continue
        w, h = 320, 240
        group = Image.new("RGB", (w*len(names), 286+146*len(frame["diagnostic_roi"])), "#0c1821")
        draw = ImageDraw.Draw(group)
        for i, (name, data) in enumerate(zip(names, images[label])):
            draw.text((w*i+14, 10), name, font=font, fill="#e8f5f9")
            im = Image.fromarray(data)
            group.paste(im.resize((w, h), Image.Resampling.LANCZOS), (i*w, 38))
            for j, region in enumerate(frame["diagnostic_roi"]):
                bounds = [v*plan["roi_scale"] for v in region["xyxy"]]
                crop = im.crop(bounds)
                crop.thumbnail((w-16, 116), Image.Resampling.LANCZOS)
                y = 287 + j*146
                if i == 0:
                    draw.text((8, y), region["label"], font=small, fill="#bbdce3")
                group.paste(crop, (i*w+(w-crop.width)//2, y+26))
        group.save(out/f"{label}_comparison.webp", quality=91)


def run(plan_file, raw, out, source):
    plan = read(plan_file)
    out.mkdir()
    roots = dict(part.split("=", 1) for part in source)
    capture = {}
    for name, path in roots.items():
        roots[name] = Path(path)
        receipt = read(roots[name]/"development_capture.json")
        if receipt["dev_plan_sha256"] != digest(plan_file):
            raise ValueError(f"Development camera protocol differs for {name}")
        capture[name] = receipt
    if any(capture[a]["render_configuration"] != capture[next(iter(capture))]["render_configuration"] for a in capture):
        raise ValueError("Native render configurations do not match")
    width, height = plan["resolution"]
    torch.set_num_threads(2)
    metric = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).eval()
    results, images = [], {}
    shot_receipt = {name: {r["label"]: r for r in rec["frames"]} for name, rec in capture.items()}
    for frame in plan["frames"]:
        label = frame["label"]
        gt_path = raw/frame["rgb"]
        gt = image(gt_path)
        if gt.shape != (height, width, 3):
            raise ValueError(f"Original photo dimensions differ at {label}")
        images[label] = [gt]
        view_rows = [{"name": "full", "xyxy": [0,0,width,height]},
                     {"name": "center", "xyxy": plan["common_center_native_xyxy"]}]
        for region in frame["diagnostic_roi"]:
            view_rows.append({"name": region["label"], "xyxy": [plan["roi_scale"]*v for v in region["xyxy"]]})
        for arm, root in roots.items():
            stamp = shot_receipt[arm][label]
            optical, K = camera_from_hydra(stamp["hydra_view_matrix"], stamp["hydra_projection_matrix"], width, height)
            if (np.max(abs(optical - frame["pose_camera_to_world_optical"])) > 1e-5
                    or np.max(abs(K - frame["intrinsic"])) > 1e-3):
                raise ValueError(f"Native camera optics differ from real reference at {label}, {arm}")
            path = root/stamp["file"]
            if digest(path) != stamp["sha256"] or not stamp["robot_hidden"]:
                raise ValueError(f"Native photograph identity or hidden-robot control differs at {label}, {arm}")
            pred = image(path)
            if pred.shape != gt.shape:
                raise ValueError(f"Native photograph dimensions differ at {label}, {arm}")
            images[label].append(pred)
            for roi in view_rows:
                x0, y0, x1, y1 = roi["xyxy"]
                crop = np.s_[y0:y1, x0:x1]
                results.append({"arm": arm, "split": frame["split"], "frame": frame["frame"], "label": label,
                                "region": roi["name"], "xyxy": roi["xyxy"], "raw_image": str(gt_path),
                                "native_image": str(path), "raw_image_sha256": digest(gt_path),
                                "native_image_sha256": stamp["sha256"], **score(metric, gt[crop], pred[crop])})
        print("Scored", label, flush=True)
    with (out/"per_view_roi.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    averages = {}
    for name in roots:
        arm_rows = [r for r in results if r["arm"] == name]
        full = [r for r in arm_rows if r["region"] == "full"]
        averages[name] = {split: mean([r for r in full if r["split"] == split]) for split in ("train", "extra", "legacy") if any(r["split"] == split for r in full)}
        averages[name]["known_dev_full"] = mean([r for r in full if r["split"] in ("extra", "legacy")])
        averages[name]["known_dev_center"] = mean([r for r in arm_rows if r["split"] in ("extra", "legacy") and r["region"] == "center"])
        crops = [r for r in arm_rows if r["region"] not in ("full", "center") and r["split"] != "train"]
        averages[name]["known_dev_named_roi"] = mean(crops)
        averages[name]["train_named_roi"] = mean([r for r in arm_rows if r["region"] not in ("full", "center") and r["split"] == "train"])
    base = averages.get("M-GS-old")
    pairs = {name: {region: compare(base[region], value)
                    for region, value in stats.items() if region in ("known_dev_full", "known_dev_center", "known_dev_named_roi")}
             for name, stats in averages.items() if name != "M-GS-old"} if base else {}
    if pairs:
        old = {(r["label"],r["region"]): r for r in results if r["arm"] == "M-GS-old"}
        for name, pair in pairs.items():
            candidates = [r for r in results if r["arm"] == name and r["split"] in ("extra", "legacy")]
            deltas = [{"label": row["label"], "region": row["region"],
                       **compare(old[row["label"],row["region"]], row)} for row in candidates]
            full = [r for r in deltas if r["region"] == "full"]
            named = [r for r in deltas if r["region"] not in ("full","center")]
            pair["full_psnr_worst_delta"] = min(full, key=lambda r: r["psnr_gain_db"])
            pair["full_lpips_worst_delta"] = max(full, key=lambda r: r["lpips_change"])
            pair["named_roi_psnr_worst_delta"] = min(named, key=lambda r: r["psnr_gain_db"])
            pair["named_roi_lpips_worst_delta"] = max(named, key=lambda r: r["lpips_change"])
            pair["full_frames_passing_paired_threshold"] = sum(row["pass"] for row in full)
            pair["full_frames_n"] = len(full)
            old_full = [r for r in old.values() if r["split"] in ("extra", "legacy") and r["region"] == "full"]
            new_full = [r for r in candidates if r["region"] == "full"]
            old_full.sort(key=lambda row: row["lpips_alex"], reverse=True)
            new_full.sort(key=lambda row: row["lpips_alex"], reverse=True)
            n_tail = max(1, (len(old_full)+4)//5)
            tail_labels = {r["label"] for r in old_full[:n_tail]}
            old_tail = mean(old_full[:n_tail])
            same_tail = mean([r for r in new_full if r["label"] in tail_labels])
            own_tail = mean(new_full[:n_tail])
            pair["worst_lpips_fifth"] = {"old_labels": [r["label"] for r in old_full[:n_tail]],
                                       "candidate_labels": [r["label"] for r in new_full[:n_tail]],
                                       "old": old_tail, "candidate_same_old_views": same_tail,
                                       "candidate_own": own_tail, "paired_change": compare(old_tail, same_tail)}
    checkpoint = Path(torch.hub.get_dir())/"checkpoints/alexnet-owt-7be5be79.pth"
    learned = Path(torchmetrics.__file__).parent/"functional/image/lpips_models/alex.pth"
    result = {"arms": averages, "native_appearance_pairs_vs_M_GS_old": pairs,
              "acceptance_metric": "Known development full image means. Training, center and named ROI metrics are diagnostic.",
              "protocol_sha256": digest(plan_file), "alexnet_sha256": digest(checkpoint),
              "lpips_calibration_sha256": digest(learned), "torchmetrics_version": torchmetrics.__version__,
              "resolution": [width,height], "robot": "hidden in every scored native render", "means": "equal-weight per image or named ROI"}
    (out/"appearance.json").write_text(json.dumps(result, indent=2) + "\n")
    montages(plan, images, list(roots), out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan_file", "raw", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("source", nargs="+", help="Each entry is ARM=/path/to/native/run")
    run(**vars(p.parse_args()))
