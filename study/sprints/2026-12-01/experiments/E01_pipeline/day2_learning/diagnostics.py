"""Measure and illustrate fixed-camera E01 dev defects from archived RGB and PNG."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np


# Pixel rectangles use [u0,u1) × [v0,v1). These examples were chosen by inspecting the views.
REGIONS = {
    8: {
        "A": ("Canopy and sky", (94, 9)),
        "B": ("Rear edge and background", (500, 180)),
        "C": ("Wooden truck side", (303, 129)),
    },
    16: {
        "A": ("Canopy and sky", (24, 10)),
        "B": ("Cab window and frame", (142, 110)),
        "C": ("Wooden truck side", (303, 143)),
    },
}
ROI_WH = (112, 64)
COLORS = {"A": (244, 219, 93), "B": (87, 161, 253), "C": (145, 214, 137)}
BG = (30, 26, 22)
FG = (239, 238, 234)


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def score_rows(path):
    with path.open(newline="") as stream:
        return {int(row["frame_id"]): row for row in csv.DictReader(stream)}


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def quantized_difference(target, rendered):
    if rendered.shape != target.shape or target.dtype != np.uint8 or rendered.dtype != np.uint8:
        raise ValueError("Saved RGB must share the same uint8 grid as the resized target")
    return np.abs(rendered.astype(np.int16) - target.astype(np.int16))


def metrics(difference):
    e = difference.astype(np.float64)
    mse = float(np.mean(e**2))
    return dict(n_pixels=e.shape[0]*e.shape[1], n_channels=e.size, mae=float(e.mean()), mse=mse,
                psnr_db=None if mse == 0 else 20*math.log10(255/math.sqrt(mse)),
                count_pixel_mae_ge_32=int((e.mean(axis=2) >= 32).sum()))


def region(difference, bounds, whole_mse):
    u0, v0, u1, v1 = bounds
    scores = metrics(difference[v0:v1, u0:u1])
    squares = scores["mse"] * scores["n_channels"]
    return dict(bounds_uv=list(bounds), **scores, squared_error_share=squares / (whole_mse*difference.size))


def annotate(image, regions):
    out = image.copy()
    for name, info in regions.items():
        u0, v0, u1, v1 = info["bounds_uv"]
        cv2.rectangle(out, (u0, v0), (u1-1, v1-1), (12, 12, 12), 4, cv2.LINE_AA)
        cv2.rectangle(out, (u0, v0), (u1-1, v1-1), COLORS[name], 2, cv2.LINE_AA)
        cv2.rectangle(out, (u0+1, v0+1), (u0+23, v0+20), (12, 12, 12), -1)
        text(out, name, (u0+5, v0+16), .48, COLORS[name])
    return out


def text(target, label, origin, scale=.55, color=FG):
    cv2.putText(target, label, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def panels(images, labels):
    gap = 10
    h, w, _ = images[0].shape
    canvas = np.full((h+41, gap+(w+gap)*len(images), 3), BG, np.uint8)
    for i, (img, label) in enumerate(zip(images, labels)):
        x = gap+i*(w+gap)
        text(canvas, label, (x, 24), .58)
        canvas[35:h+35, x:x+w] = img
    return canvas


def defect_image(frame, target, pred, difference, zones):
    pixel_mae = difference.mean(axis=2)
    heat_values = np.rint(np.clip(pixel_mae, 0, 128)*255/128).astype(np.uint8)
    heat = cv2.applyColorMap(heat_values, cv2.COLORMAP_INFERNO)
    labeled = [annotate(picture, zones) for picture in (target, pred, heat)]
    top = panels(labeled, (f"Frame {frame:02d} | fixed-camera target", "500 steps | independent SH3 PLY",
                           "Per-pixel mean absolute RGB error (0-255 levels)"))
    bottom = np.full((57, top.shape[1], 3), BG, np.uint8)
    for i, (name, info) in enumerate(zones.items()):
        text(bottom, f"{name}  {info['label']}  {info['mae']:.1f} MAE",
             (10+i*385, 28), .51, COLORS[name])
    left, bar_width = 1322, 470
    ramp = np.rint(np.linspace(0, 255, bar_width)).astype(np.uint8)[None]
    bar = cv2.applyColorMap(np.repeat(ramp, 10, axis=0), cv2.COLORMAP_INFERNO)
    bottom[6:16, left:left+bar_width] = bar
    for i, label in enumerate(("0", "32", "64", "96", "128+")):
        x = left + round(i*(bar_width-1)/4)
        cv2.line(bottom, (x, 16), (x, 21), FG, 1)
        text(bottom, label, (x-4, 38), .43)
    return np.vstack([top, bottom])


def save(path, image):
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 88]):
        raise IOError(path)


def analyze(run, initial, out):
    cv2.setNumThreads(1)
    selection = read_json(run / "prepared/selection.json")
    manifest = read_json(run / "prepared/manifest.json")
    run_identity = read_json(run / "identity.json")
    initial_identity = read_json(initial / "identity.json")
    archived = read_json(run / "teaching/checks.json")["artifacts"]
    scene = read_json(run / "export/scene.json")
    score = score_rows(run / "evaluation/ply/views.csv")
    zero_score = score_rows(initial / "evaluation/step-zero/views.csv")
    split = selection["holdout_frame_ids"]
    if split != list(REGIONS) or split != initial_identity["original_views"] or set(score) != set(zero_score):
        raise ValueError("Comparison needs the same frozen E01 dev frames at both snapshots")
    if Path(initial_identity["source_run"]).resolve() != run:
        raise ValueError("Initialization renders belong to a different run")
    if initial_identity["optimizer_updates_in_this_render"] != 0 or scene["units"] != "arbitrary":
        raise ValueError("Unexpected step-zero or scene identity")
    w, h = read_json(run / "evaluation/ply/summary.json")["resolution"]
    if [w, h] != [640, 357] or [w, h] != initial_identity["resolution"]:
        raise ValueError("The 4 × 3 equal-area grid requires the native evaluation raster 640 × 357")
    source_paths = ["prepared/manifest.json", "prepared/selection.json", "export/cameras.npz",
                    "export/scene.json", "export/gaussians.ply"]
    source_hashes = {name: sha256(run / name) for name in source_paths}
    for name, digest in source_hashes.items():
        if digest != archived[name]["sha256"]:
            raise ValueError(f"Archive identity mismatch: {name}")
    if source_hashes["export/gaussians.ply"] != initial_identity["source_artifacts"]["export/gaussians.ply"]:
        raise ValueError("Initialization and archival evaluation refer to different exported Gaussian models")
    source_rows = {row["frame_id"]: row for row in manifest["frames"]}
    rgb_hashes = {row["frame_id"]: row["sha256"] for row in run_identity["image_fingerprints"]}
    out.mkdir()
    training_panels, findings = [], {}
    for fid in split:
        path = (run / "prepared" / source_rows[fid]["path"]).resolve(strict=True)
        source_hash = sha256(path)
        if source_hash != rgb_hashes[fid] or source_hash != initial_identity["source_rgb_sha256"][str(fid)]:
            raise ValueError(f"Target JPG fingerprint mismatch: frame {fid}")
        native = read_rgb(path)
        if list(native.shape[:2][::-1]) != manifest["resolution"]:
            raise ValueError("Target source grid differs from its manifest")
        target = cv2.resize(native, (w, h), interpolation=cv2.INTER_AREA)
        saved = run / f"evaluation/ply/{fid}.png"
        zero = initial / f"evaluation/step-zero/{fid}.png"
        pred_hash, zero_hash = sha256(saved), sha256(zero)
        if pred_hash != initial_identity["source_artifacts"][f"evaluation/ply/{fid}.png"]:
            raise ValueError(f"Saved 500-step render fingerprint differs for frame {fid}")
        if zero_hash != initial_identity["step_zero_pngs_sha256"][str(fid)]:
            raise ValueError(f"Saved step-zero render fingerprint differs for frame {fid}")
        pred, before = read_rgb(saved), read_rgb(zero)
        errors = quantized_difference(target, pred)
        whole = metrics(errors)
        grid = []
        for row in range(3):
            for col in range(4):
                bounds = (col*160, row*119, (col+1)*160, (row+1)*119)
                grid.append(dict(row=row+1, col=col+1, **region(errors, bounds, whole["mse"])))
        squares_share = sum(tile["squared_error_share"] for tile in grid)
        np.testing.assert_allclose(squares_share, 1, atol=1e-12)
        zones = {}
        for name, (label, (u0, v0)) in REGIONS[fid].items():
            zones[name] = dict(label=label, **region(errors, (u0, v0, u0+ROI_WH[0], v0+ROI_WH[1]), whole["mse"]))
        save(out / f"frame-{fid:02d}-defects.jpg", defect_image(fid, target, pred, errors, zones))
        training_panels.append(panels([target, before, pred], (
            f"Frame {fid:02d} | fixed-camera target",
            f"0 updates | {initial_identity['initial_gaussians']:,} initial Gaussian splats",
            f"500 updates | {scene['gaussian_count']:,} Gaussian splats from SH3 PLY")))
        findings[str(fid)] = dict(target_jpg=str(path), target_sha256=source_hash,
                                  step_zero_png_sha256=zero_hash, step_500_png_sha256=pred_hash,
                                  float_scores_step_zero=zero_score[fid], float_scores_step_500_ply=score[fid],
                                  png_scores_step_zero=metrics(quantized_difference(target, before)),
                                  png_scores_step_500=whole,
                                  tile_grid=grid, annotation_rois=zones)
    save(out / "training-before-after.jpg", np.vstack(training_panels))
    report = {
        "source_run": str(run), "new_step_zero_run": str(initial), "new_step_zero_optimizer_updates": 0,
        "source_e01_train_commit": initial_identity["train_git"], "source_artifact_sha256": source_hashes,
        "camera": "Fixed D K and c2w; shared gsplat integer-index resize then +0.5 principal point",
        "target": "Manifest JPG decoded with OpenCV IMREAD_COLOR, resized using INTER_AREA, no alignment or RGB mask",
        "prediction": "Existing 500-step independent PLY u8 evaluation PNG; step-zero recreated using the same inputs and seed",
        "raster_width_height": [w, h], "error": "Difference is per-channel |u8 prediction - u8 target|; PNG PSNR uses MSE across all 3 channels",
        "high_error_definition": "Mean of the 3 absolute channel differences at a pixel is at least 32",
        "tile_grid_definition": "4 columns × 3 rows, all same size 160 × 119, one-based rows and columns",
        "rois_definition": "Visually selected descriptive boxes of 112 × 64 pixels; pixel bounds are u0,v0,u1,v1 half-open",
        "frames": findings,
    }
    (out / "diagnostics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("initial", type=Path)
    parser.add_argument("out", type=Path, help="New directory for figures and diagnostics.json")
    args = parser.parse_args()
    source = args.run.resolve(strict=True)
    init = args.initial.resolve(strict=True)
    dest = args.out.resolve()
    if dest.is_relative_to(source) or dest.is_relative_to(init):
        parser.error("Keep both source runs read-only")
    analyze(source, init, dest)
