"""Package S20's two fixed-camera evaluations for offline and loopback review."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
from urllib.parse import urlencode

import cv2
import numpy as np

from presentation import SOURCE, WORK, dump, parse_manifest, resolve_media, write
from presentation_video import verify


FRAME_IDS = (955, 956, 957, 958, 1049, 1050, 1051, 1052)
METRICS = ("psnr", "ssim")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_run(root):
    records = read_json(root / "input/views.json")
    if isinstance(records, dict):
        records = records["views"]
    views = {int(row["id"]): row for row in records}
    require(len(records) == len(views), f"{root}: duplicate camera IDs")
    tests = {fid for fid, view in views.items() if view["split"] == "test"}
    require(tests == set(FRAME_IDS), f"{root}: unexpected test split {sorted(tests)}")

    evaluation = root / "evaluation"
    summary = read_json(evaluation / "summary.json")
    with (evaluation / "per_view.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    scores = {int(row["id"]): row for row in rows}
    require(set(scores) == tests and len(rows) == len(tests) == summary["views"],
            f"{root}: evaluation does not contain all frozen views")
    require(summary["fixed_cameras"], f"{root}: camera alignment changed during evaluation")
    for key in METRICS:
        mean = sum(float(row[key]) for row in rows) / len(rows)
        require(math.isclose(mean, summary[f"mean_{key}"], abs_tol=1e-7),
                f"{root}: {key} average differs from per-view CSV")

    export = parse_manifest(root)
    require(export and export["sh_degree"] == 3, f"{root}: complete SH3 and point-cloud export required")
    model = root / "export" / export["model"]
    require(summary["rendered_from"] == str(model.relative_to(root)) and sha256(model) == summary["ply_sha256"],
            f"{root}: evaluation PLY differs from the viewer export")
    support_file = evaluation / "support.json"
    support = {}
    if support_file.is_file():
        support = {int(row["id"]): row for row in read_json(support_file)["views"]}

    identity = read_json(root / "train/run_identity.json")
    train = {fid: view for fid, view in views.items() if view["split"] == "train"}
    require(train, f"{root}: no training cameras")
    route = f"/fly2twin_work/s20/{root.name}/export/scene.json"
    viewer_query = urlencode({"manifest": route, "quality": "high", "guided": 1}, safe="/")
    return {
        "root": root, "views": views, "train": train, "summary": summary, "scores": scores, "support": support,
        "display": {
            "id": root.name, "train_count": len(train),
            "depth_count": sum(has_depth(view) for view in train.values()), "steps": identity["steps"],
            "gaussians": summary["model_points"], "mean": {key: summary[f"mean_{key}"] for key in METRICS},
            "sha256": summary["ply_sha256"], "manifest": route,
            "viewer": f"/fly2twin/viewer/?{viewer_query}", "sh_degree": export["sh_degree"],
        },
    }


def has_depth(camera):
    return bool(camera.get("depth") or camera.get("depth_path"))


def shared_camera(old, new):
    for key in ("K", "c2w"):
        if not np.array_equal(old[key], new[key]):
            return False
    return all(old[key] == new[key] for key in ("width", "height"))


def source_pixels(root, row, resolution):
    image_path = resolve_media(root, row["image"])
    if image_path is None:
        raise FileNotFoundError(row["image"])
    rgb = read_image(image_path)
    if row.get("mask"):
        mask_path = resolve_media(root, row["mask"])
        if mask_path is None:
            raise FileNotFoundError(row["mask"])
        mask = cv2.resize(read_image(mask_path, cv2.IMREAD_GRAYSCALE), resolution,
                          interpolation=cv2.INTER_NEAREST) > 0
    else:
        mask = np.ones(resolution[::-1], dtype=bool)
    return cv2.resize(rgb, resolution, interpolation=cv2.INTER_AREA), mask


def read_image(path, mode=cv2.IMREAD_COLOR):
    if not path.is_file():
        raise FileNotFoundError(path)
    image = cv2.imread(str(path), mode)
    require(image is not None, f"{path}: invalid image")
    return image


def write_image(path, image):
    require(cv2.imwrite(str(path), image), f"{path}: failed to write image")


def media_for_frame(old, new, fid, resolution, destination):
    before, after = old["views"][fid], new["views"][fid]
    require(shared_camera(before, after) and before["name"] == after["name"],
            f"Frame {fid}: frozen camera differs")
    rgb, valid = source_pixels(old["root"], before, resolution)
    new_rgb, new_valid = source_pixels(new["root"], after, resolution)
    require(np.array_equal(rgb, new_rgb) and np.array_equal(valid, new_valid),
            f"Frame {fid}: evaluation RGB or valid domain differs")
    images = {"rgb": f"media/{fid}-rgb.png"}
    write_image(destination / images["rgb"], rgb)
    result = {"id": fid, "name": before["name"], "images": images, "scores": {},
              "valid_pixels": int(valid.sum()), "eval_pixels": valid.size}
    for key, run in (("baseline", old), ("coverage", new)):
        row = run["scores"][fid]
        require(int(row["valid_pixels"]) == valid.sum() and int(row["eval_pixels"]) == valid.size,
                f"{run['root']} frame {fid}: valid pixel counts differ")
        render = read_image(run["root"] / "evaluation" / "render" / f"{fid}.png")
        require(render.shape == rgb.shape, f"{run['root']} frame {fid}: render resolution differs")
        delta = np.abs(rgb.astype(np.int16) - render.astype(np.int16)).mean(axis=2)
        heat = cv2.applyColorMap(np.minimum(delta * 3, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        heat[~valid] = 0
        images[key] = f"media/{fid}-{key}.png"
        images[f"{key}_error"] = f"media/{fid}-{key}-error.png"
        write_image(destination / images[key], render)
        write_image(destination / images[f"{key}_error"], heat)
        score = {metric: float(row[metric]) for metric in METRICS}
        support = run["support"].get(fid)
        if support and "alpha_above_half" in support:
            require(int(support["valid_pixels"]) == valid.sum()
                    and all(math.isclose(support[metric], score[metric], abs_tol=1e-6) for metric in METRICS),
                    f"{run['root']} frame {fid}: support metrics differ from fixed evaluation")
            score["alpha"] = float(support["alpha_above_half"])
        result["scores"][key] = score
    return result


def coverage_route(old, new):
    first, second = old["train"], new["train"]
    points = []
    for fid in sorted(set(first) | set(second) | set(FRAME_IDS)):
        before, after = old["views"].get(fid), new["views"].get(fid)
        if before and after:
            require(shared_camera(before, after), f"Frame {fid}: camera coordinate system differs")
        camera = after or before
        xyz = np.asarray(camera["c2w"], dtype=float)[:3, 3]
        require(np.isfinite(xyz).all(), f"Frame {fid}: invalid camera center")
        category = ("test" if fid in FRAME_IDS else
                    "shared" if before and after else "added" if after else "removed")
        points.append({"id": fid, "xyz": xyz.tolist(), "category": category,
                       "depth": camera["split"] == "train" and has_depth(camera)})
    extent = np.ptp([point["xyz"] for point in points], axis=0)
    axes = sorted(np.argsort(extent)[-2:].tolist())
    return {
        "points": points, "axes": axes, "shared": len(first.keys() & second.keys()),
        "added": len(second.keys() - first.keys()), "removed": len(first.keys() - second.keys()),
        "added_depth": sum(has_depth(second[fid]) for fid in second.keys() - first.keys()),
    }


def write_csv(destination, frames, has_alpha):
    buffer = io.StringIO(newline="")
    metrics = METRICS + ("alpha",) if has_alpha else METRICS
    keys = ["id", "name", "valid_pixels", "eval_pixels"]
    keys.extend(f"{key}_{metric}" for metric in metrics for key in ("baseline", "coverage", "delta"))
    writer = csv.DictWriter(buffer, fieldnames=keys, lineterminator="\n")
    writer.writeheader()
    for frame in frames:
        row = {key: frame[key] for key in keys[:4]}
        for metric in metrics:
            before, after = (frame["scores"][key][metric] for key in ("baseline", "coverage"))
            row.update({f"baseline_{metric}": before, f"coverage_{metric}": after, f"delta_{metric}": after - before})
        writer.writerow(row)
    write(destination / "comparison.csv", buffer.getvalue())


def build(workspace, first, second, destination, ffmpeg, viewer_origin):
    cv2.setNumThreads(1)
    old, new = (read_run(workspace / "s20" / run) for run in (first, second))
    resolution = tuple(old["summary"]["resolution"])
    require(resolution == tuple(new["summary"]["resolution"]), "Evaluation resolutions differ")
    route = coverage_route(old, new)
    (destination / "media").mkdir(parents=True, exist_ok=True)
    frames = [media_for_frame(old, new, fid, resolution, destination) for fid in FRAME_IDS]
    has_alpha = all("alpha" in scores for frame in frames for scores in frame["scores"].values())
    for key, run in (("baseline", old), ("coverage", new)):
        if has_alpha:
            run["display"]["mean"]["alpha"] = sum(frame["scores"][key]["alpha"] for frame in frames) / len(frames)
        dump(destination / f"{key}-evaluation.json", run["summary"])
    data = {"baseline": old["display"], "coverage": new["display"], "frames": frames,
            "route": route, "resolution": resolution, "has_alpha": has_alpha, "viewer_origin": viewer_origin}

    write_csv(destination, frames, has_alpha)
    from coverage_presentation_video import render_video
    video = render_video(data, destination, ffmpeg)
    dump(destination / "video-check.json", verify(video, ffmpeg))
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = (SOURCE / "coverage_presentation.html").read_text(encoding="utf-8")
    css = (SOURCE / "coverage_presentation.css").read_text(encoding="utf-8")
    js = (SOURCE / "coverage_presentation.js").read_text(encoding="utf-8")
    page = template.replace("{{STYLE}}", css).replace("{{DATA}}", payload).replace("{{SCRIPT}}", js)
    write(destination / "index.html", page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=WORK)
    parser.add_argument("--baseline", default="20261128_v1")
    parser.add_argument("--coverage", default="20261128_coverage")
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--ffmpeg")
    parser.add_argument("--viewer-origin", default="http://127.0.0.1:8765")
    args = parser.parse_args()
    if not all(re.fullmatch(r"[\w-]+", run) for run in (args.baseline, args.coverage)):
        parser.error("Run IDs must contain only letters, numbers, underscores or hyphens")
    workspace = args.workspace.resolve()
    destination = (args.destination or workspace / "progress/coverage").resolve()
    build(workspace, args.baseline, args.coverage, destination, args.ffmpeg, args.viewer_origin.rstrip("/"))
    print(destination / "index.html")


if __name__ == "__main__":
    main()
