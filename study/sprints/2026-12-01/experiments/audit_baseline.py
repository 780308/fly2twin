"""Recheck Truck identities, fixed-view scores and adjacent optical axes from saved artifacts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def csv_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def show_jumps(prepared, edges, out):
    """Place the original image pair beside its B and D optical-axis measurements."""
    from PIL import Image, ImageDraw, ImageFont

    d = prepared / "D"
    images = {r["frame_id"]: d / r["path"] for r in load(d / "manifest.json")["frames"]}
    lookup = {(r["arm"], r["to_id"]): r for r in edges}
    jumps = [r for r in edges if r["arm"] == "B" and r["flagged"]]
    if not jumps:
        return
    font = ImageFont.truetype("DejaVuSans.ttf", 23)
    small = ImageFont.truetype("DejaVuSans.ttf", 19)
    canvas = Image.new("RGB", (1056, 82 + 225 * len(jumps)), "#f7f6f1")
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 14), "Truck   /   Adjacent views at the three trajectory breaks", font=font, fill="#152e36")
    draw.text((16, 49), "Original RGB in capture order", font=small, fill="#35464a")
    draw.text((705, 49), "Optical-axis angle", font=small, fill="#35464a")
    for i, row in enumerate(jumps):
        y = 82 + 225 * i
        for x, key in [(16, "from_id"), (359, "to_id")]:
            fid = int(row[key])
            with Image.open(images[fid]) as im:
                canvas.paste(im.convert("RGB").resize((330, 184), Image.Resampling.LANCZOS), (x, y))
            draw.text((x, y + 187), f"Frame {fid}", font=small, fill="#263e43")
        for j, arm in enumerate(("B", "D")):
            angle = lookup[arm, row["to_id"]]["axis_turn_deg"]
            draw.text((705, y + 42 + 52 * j), f"{arm}    {angle:.2f} deg", font=font,
                      fill="#984c36" if arm == "B" else "#126666")
    canvas.save(out / "jump_pairs.jpg", quality=91)


def verify_work(work, out):
    prep = work / "data/prepared"
    truck = work / "truck"
    identities, scores, edges = [], [], []

    def record(path, expected=None):
        digest = sha(path)
        if expected is not None and digest != expected:
            raise ValueError(f"Fingerprint mismatch: {path}")
        identities.append(dict(path=str(path.relative_to(work)), bytes=path.stat().st_size,
                               sha256=digest, matched_record=expected is not None))

    d = prep / "D"
    depth = truck / "D/depth/vggt-1b"
    windows = load(depth / "windows.json")
    split = load(d / "selection.json")
    train, dev = split["train_frame_ids"], split["holdout_frame_ids"]
    owners = [frame for win in windows["windows"] for frame in win["new"]]
    if owners != train or set(train) & set(dev) or len(set(train + dev)) != 251:
        raise ValueError("D input split or window ownership changed")
    for name, digest in windows["input_identity"].items():
        record(d / name, digest)
    rgb_hashes = {int(r["frame_id"]): r["image_sha256"] for r in csv_rows(d / "frame_map.csv")}
    for row in load(d / "manifest.json")["frames"]:
        record((d / row["path"]).resolve(), rgb_hashes[row["frame_id"]])
    if any(windows["image_sha256"][str(frame)] != rgb_hashes[frame] for frame in train):
        raise ValueError("Training RGB fingerprints disagree with depth provenance")
    record(depth / "windows.json")
    record(work / "models/vggt-1b-860abec/model.safetensors", windows["weight_sha256"])
    for win in windows["windows"]:
        folder = depth / win["id"]
        record(folder / "prediction.npz", load(folder / "report.json")["prediction_sha256"])
        with np.load(folder / "prediction.npz", allow_pickle=False) as prediction:
            if prediction["frame_ids"].tolist() != win["idx"] or set(win["idx"]) & set(dev):
                raise ValueError(f"Depth frame IDs changed: {win['id']}")
    run = truck / "runs/D-vggt-15000"
    record(truck / "D/fuse/vggt-1b/initial.npz", load(run / "train/identity.json")["initial_sha256"])
    package = load(truck / "packages/truck-vggt.json")
    record(truck / "packages/truck-vggt.zip", package["sha256"])
    record(run / "export/gaussians.ply", package["original_gaussians_sha256"])
    record(run / "surface/collision.obj", load(run / "surface/asset.json")["sha256"])
    record(run / "export/cloud.ply")
    record(run / "video/walkthrough.mp4", load(run / "video/report.json")["video_sha256"])

    for arm in ("A", "B", "C-stills", "D"):
        for backend in ("vggt", "da3"):
            name = f"{arm}-{backend}-15000"
            result = truck / "runs" / name / "evaluation/final"
            views = csv_rows(result / "views.csv")
            perceptual = csv_rows(result / "lpips.csv")
            frozen = load(prep / arm / "selection.json")["holdout_frame_ids"]
            for rows in (views, perceptual):
                if [int(r["frame_id"]) for r in rows] != frozen:
                    raise ValueError(f"Fixed evaluation identities changed: {name}")
            worst = min(views, key=lambda r: float(r["psnr"]))
            scores.append(dict(run=name, views=len(views),
                               psnr=np.mean([float(r["psnr"]) for r in views]),
                               ssim=np.mean([float(r["ssim"]) for r in views]),
                               lpips=np.mean([float(r["lpips_alex"]) for r in perceptual]),
                               valid_pixels_per_view="|".join(sorted({r["valid_pixels"] for r in views})),
                               ssim_centers_per_view="|".join(sorted({r["ssim_centers"] for r in views})),
                               worst_frame=worst["frame_id"], worst_psnr=worst["psnr"]))
            record(result / "views.csv")
            record(result / "lpips.csv")
    for arm in ("A", "B", "D"):
        directory = prep / arm
        with np.load(directory / "cameras.npz", allow_pickle=False) as data:
            ids, poses = data["frame_ids"], data["c2w"]
        z = poses[:, :3, 2]
        angles = np.rad2deg(np.arccos(np.clip((z[:-1] * z[1:]).sum(1), -1, 1)))
        steps = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
        ratio = steps / np.median(steps)
        per_frame = {int(Path(r["name"]).stem): r for r in
                     load(directory / "observation_reprojection.json")["per_image"]}
        for prev, frame, angle, step, rel in zip(ids[:-1], ids[1:], angles, steps, ratio):
            # The historical reprojection audit covers training observations only.
            observation = per_frame.get(frame, {})
            errors = observation.get("work_image_reprojection_px", {})
            edges.append(dict(arm=arm, from_id=prev, to_id=frame, axis_turn_deg=angle,
                              step_work=step, step_over_median=rel, flagged=angle > 60 or rel > 5,
                              split_to="dev" if frame in dev else "train",
                              observations_to=observation.get("observations"),
                              reprojection_p50_px=errors.get("p50"), reprojection_p90_px=errors.get("p90")))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "input_and_result_hashes.csv", identities)
    write_csv(out / "historical_scores.csv", scores)
    write_csv(out / "camera_edges.csv", edges)
    show_jumps(prep, edges, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify_work(args.work.resolve(), args.output)
