"""Build and serve the run's local, evidence-backed Fly2Twin review pages."""
import argparse
import base64
import csv
from datetime import datetime
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import shutil
from urllib.parse import quote, unquote, urlsplit
from zoneinfo import ZoneInfo


REPO = Path(__file__).resolve().parents[2]
WORK = REPO.parent / "fly2twin_work"
SOURCE = Path(__file__).resolve().parent
SCENES = {"counter": "Counter", "s20": "S20 · outdoor1"}
DEFAULT_RUN = "20261128_v1"


def dump(path, data):
    write(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(data, encoding="utf-8")
    temporary.replace(path)


def load(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def first(paths):
    return next((p for p in paths if p.is_file()), None)


def relative(path, base):
    if path is None:
        return None
    from os.path import relpath
    return quote(relpath(path, base), safe="/._-")


def resolve_media(run, path):
    if not path:
        return None
    path = Path(path)
    return first([path] if path.is_absolute() else [run / "input" / path, run / path])


def thumb(path, destination):
    from PIL import Image, ImageOps
    if path and (not destination.is_file() or destination.stat().st_mtime_ns < path.stat().st_mtime_ns):
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((920, 650), Image.Resampling.LANCZOS)
            temporary = destination.with_suffix(".tmp")
            image.save(temporary, "JPEG", quality=88)
            temporary.replace(destination)
    return path and destination


def cloud_sample(archive, cap):
    import numpy as np
    if archive.suffix == ".ply":
        dtype = np.dtype([("xyz", "<f4", 3), ("rgb", "u1", 3)])
        with archive.open("rb") as file:
            header = []
            for line in file:
                header.append(line.strip())
                if line.strip() == b"end_header":
                    break
            declared = next(int(line.split()[-1]) for line in header if line.startswith(b"element vertex "))
            if b"format binary_little_endian 1.0" not in header:
                raise ValueError(f"Unsupported point cloud format: {archive}")
            cloud = np.fromfile(file, dtype=dtype, count=declared)
            if cloud.size != declared:
                raise ValueError(f"Incomplete point cloud: {archive}")
        points, colors = cloud["xyz"], cloud["rgb"]
    else:
        with np.load(archive) as cloud:
            points, colors = cloud["points"], cloud["colors"]
    finite = np.isfinite(points).all(axis=1) & np.isfinite(colors).all(axis=1)
    indices = np.flatnonzero(finite)
    rng = np.random.default_rng(3003)
    sample = rng.choice(indices, min(cap, len(indices)), replace=False)
    xyz, rgb = points[sample], colors[sample]
    if rgb.size and np.issubdtype(rgb.dtype, np.floating) and np.max(rgb) <= 1.01:
        rgb = rgb * 255
    return len(indices), xyz, rgb.clip(0, 255).astype("u1")


def pack_cloud(sample, center, radius):
    import numpy as np
    count, xyz, rgb = sample
    payload = np.c_[((xyz - center) / radius).astype("<f4"), rgb.astype("<f4")]
    return {"total": count, "sample": len(xyz),
            "payload": base64.b64encode(payload.tobytes()).decode("ascii")}


def point_data(run):
    import numpy as np
    sources = {}
    for mode in ("off", "on"):
        archive = run / "geometry" / mode / "initial.npz"
        if not archive.is_file():
            continue
        sample = cloud_sample(archive, 25000)
        if sample[0]:
            sources[mode] = sample
    if not sources:
        return None
    xyz = np.concatenate([value[1] for value in sources.values()])
    minimum, maximum = np.percentile(xyz, [1, 99], axis=0)
    center = (maximum + minimum) / 2
    radius = max(float(np.linalg.norm(maximum - minimum)) / 2, 1e-7)
    return {"center": center.tolist(), "radius": radius,
            "variants": {mode: pack_cloud(sample, center, radius)
                         for mode, sample in sources.items()}}


def number(value):
    import math
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def as_value(row, fields):
    return next((row[key] for key in fields if row.get(key) not in ("", None)), None)


def load_scores(run):
    csv_path = run / "evaluation" / "per_view.csv"
    if not csv_path.is_file():
        return {}, None
    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    scores = {}
    for row in rows:
        identifier = as_value(row, ("id", "frame_id", "image_id", "frame", "view_id", "name"))
        if identifier is None:
            continue
        metrics = {}
        for metric in ("psnr", "ssim", "lpips"):
            raw = as_value(row, (metric, f"{metric}_db", metric.upper()))
            parsed = number(raw)
            if parsed is not None:
                metrics[metric] = parsed
        if metrics:
            scores[str(identifier)] = metrics
    return scores, csv_path


def camera_record(view):
    out = {key: view.get(key) for key in ("id", "name", "split", "c2w", "K", "width", "height")}
    out["id"] = str(out["id"])
    return out


def media_record(view, run, media, depths, prepared, scores):
    view_id = str(view["id"])
    name = Path(str(view.get("name") or view_id)).stem
    keys = tuple(dict.fromkeys((view_id, name, str(view.get("name") or view_id))))
    token = quote(view_id, safe="-_.").replace("%", "_")
    result = camera_record(view)
    source = resolve_media(run, view.get("image"))
    original = thumb(source, media / f"{token}-image.jpg")
    result["image"] = relative(original, media.parent)
    depth = next((depths[key] for key in keys if key in depths), None)
    preview = prepared.get(view_id) or thumb(depth, media / f"{token}-depth.jpg")
    if not preview:
        preview = depth_thumbnail(run, keys, resolve_media(run, view.get("depth")),
                                  media / f"{token}-depth.jpg")
    result["depth"] = relative(preview, media.parent)
    raw_pair = first(run / "evaluation" / "pairs" / f"{key}{suffix}"
                     for key in keys for suffix in (".jpg", ".png", ".jpeg"))
    pair = copy_asset(raw_pair, media / f"{token}-evaluation{raw_pair.suffix}") if raw_pair else None
    result["pair"] = relative(pair, media.parent)
    result["scores"] = next((scores[key] for key in keys if key in scores), {})
    return result


def depth_thumbnail(run, keys, source, destination):
    import numpy as np
    array = first(folder / f"{name}{suffix}"
                  for folder in (run / "depth" / "selected", run / "depth" / "frames",
                                 run / "depth", run / "input" / "depth")
                  for name in keys for suffix in (".npy", ".npz")) or source
    if array is None:
        return None
    if destination.is_file() and destination.stat().st_mtime_ns >= array.stat().st_mtime_ns:
        return destination
    if array.suffix == ".npz":
        with np.load(array) as archive:
            depth_key = next(key for key in ("depth", "camera_z", "depth_z") if key in archive)
            values = archive[depth_key]
            for mask_key in ("valid", "image_domain_mask", "alpha"):
                if mask_key in archive:
                    mask = np.squeeze(archive[mask_key])
                    depth = np.squeeze(values)
                    if mask.shape == depth.shape:
                        values = np.where(mask > 0.5, depth, np.nan)
    else:
        values = np.load(array)
    return paint_depth(values, destination)


def paint_depth(values, destination):
    import numpy as np
    from PIL import Image
    values = np.squeeze(values)
    if values.ndim != 2:
        return None
    valid = np.isfinite(values) & (values > 0)
    if not valid.any():
        return None
    low, high = np.percentile(values[valid], [5, 95])
    steps = np.array([0, .23, .47, .7, 1])
    colors = np.array([[255, 224, 133], [238, 126, 80], [160, 61, 127],
                       [71, 55, 124], [27, 47, 79]])
    scaled = np.clip((np.where(valid, values, low) - low) / max(float(high - low), 1e-8), 0, 1)
    rgb = np.stack([np.interp(scaled, steps, colors[:, channel]) for channel in range(3)], axis=-1)
    rgb[~valid] = [11, 20, 29]
    image = Image.fromarray(rgb.astype("u1"))
    image.thumbnail((920, 650), Image.Resampling.LANCZOS)
    temporary = destination.with_suffix(".tmp")
    image.save(temporary, "JPEG", quality=91)
    temporary.replace(destination)
    return destination


def prepared_depth(run, media):
    import numpy as np
    source = run / "input" / "prepared_camera_z.npz"
    if not source.is_file():
        return {}
    result = {}
    with np.load(source) as bundle:
        identifiers = bundle["ids"]
        if not all((media / f"{frame_id}-depth.jpg").is_file()
                   and (media / f"{frame_id}-depth.jpg").stat().st_mtime_ns >= source.stat().st_mtime_ns
                   for frame_id in identifiers):
            depths, validity = bundle["depth"], bundle["good"]
            for index, frame_id in enumerate(identifiers):
                destination = media / f"{frame_id}-depth.jpg"
                if not destination.is_file() or destination.stat().st_mtime_ns < source.stat().st_mtime_ns:
                    paint_depth(np.where(validity[index], depths[index], np.nan), destination)
        for frame_id in identifiers:
            destination = media / f"{frame_id}-depth.jpg"
            if destination.is_file():
                result[str(frame_id)] = destination
    return result


def depth_assets(run, media):
    existing = {}
    for folder in (run / "depth" / "selected", run / "depth" / "frames", run / "depth" / "previews",
                   run / "depth", run / "input" / "depth"):
        for path in folder.glob("*"):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                existing[path.stem] = path
    return existing


def parse_manifest(run):
    path = run / "export" / "scene.json"
    manifest = load(path, {})
    if not isinstance(manifest, dict):
        return None
    preferred = manifest.get("preferred_model") or {}
    cloud = manifest.get("cloud")
    model = preferred.get("path") if preferred.get("full_sh") else None
    if not all(name and (path.parent / name).is_file() for name in (model, cloud)):
        return None
    return {"manifest": path.name, "model": model, "point_cloud": cloud,
            "sh_degree": preferred.get("sh_degree"), "units": manifest.get("units"),
            "id": manifest.get("id"), "cameras": len(manifest.get("capture_cameras", []))}


def preparation_info(run):
    for name in ("manifest.json", "summary.json", "identity.json", "input_manifest.json"):
        data = load(run / "input" / name)
        if isinstance(data, dict):
            return data
    return {}


def available_paths(run, names):
    return [p for folder in names for p in sorted((run / folder).glob("*.json")) if p.is_file()]


def score_summary(frames):
    from statistics import mean
    evaluated = [frame for frame in frames if frame["scores"]]
    metrics = {key: [frame["scores"][key] for frame in evaluated if key in frame["scores"]]
               for key in ("psnr", "ssim", "lpips")}
    return {
        "count": len(evaluated),
        "averages": {key: mean(values) for key, values in metrics.items() if values},
        "paired_count": sum(bool(frame["pair"]) for frame in evaluated),
        "worst_ids": [frame["id"] for frame in sorted(
            (frame for frame in evaluated if "psnr" in frame["scores"]),
            key=lambda frame: frame["scores"]["psnr"])[:5]],
    }


def evidence_records(run, presentation):
    manifests = {
        "输入": available_paths(run, ["input"]),
        "深度": available_paths(run, ["depth"]),
        "融合": available_paths(run, ["geometry", "geometry/off", "geometry/on"]),
        "训练": available_paths(run, ["train", "training"]),
        "评价": available_paths(run, ["evaluation"]),
    }
    result = {}
    for category, paths in manifests.items():
        copied = []
        for path in paths:
            if path.name == "views.json" or path.stat().st_size > 512_000:
                continue
            data = load(path)
            if data is None:
                continue
            name = "-".join(path.relative_to(run).parts)
            target = presentation / "records" / name
            dump(target, data)
            copied.append({"name": str(path.relative_to(run)), "url": relative(target, presentation)})
        if copied:
            result[category] = copied
    return result


def stage(name, ready, status, description):
    return {"name": name, "ready": bool(ready), "value": status, "detail": description}


def copy_asset(source, destination):
    if not destination.is_file() or source.stat().st_mtime_ns > destination.stat().st_mtime_ns:
        temporary = destination.with_suffix(".tmp")
        shutil.copyfile(source, temporary)
        temporary.replace(destination)
    return destination


def review_assets(run, presentation):
    result = {}
    for stage, filenames in {
        "input": ("input/review.png", "input/fixed_input_views.jpg"),
        "geometry": ("geometry/review.png", "geometry/diagnostics/fixed_geometry_comparison.jpg"),
    }.items():
        source = first(run / name for name in filenames)
        if source:
            destination = presentation / "media" / f"{stage}-review{source.suffix}"
            result[stage] = relative(copy_asset(source, destination), presentation)
    return result


def growth_data(run, geometry):
    if not geometry:
        return []
    path = run / "geometry" / "growth" / "index.json"
    index = load(path, {})
    if not index:
        alternatives = load(run / "geometry" / "windows.json", {}).get("variants", {})
        return [{
            "label": f"窗口 {entry['window_id']} · 累计 {entry['frames']} 帧",
            "points": {mode: groups[index]["points"] for mode, groups in alternatives.items()},
            "cloud": pack_cloud(cloud_sample(Path(entry["cloud"]["path"]), 12500),
                                geometry["center"], geometry["radius"]),
        } for index, entry in enumerate(alternatives.get("off", []))]
    rows = []
    for entry in index.get("windows", []):
        mode = entry.get("mode", "off")
        if mode not in ("off", "on"):
            continue
        archive = first([run / entry["cloud"], path.parent / entry["cloud"]]) if entry.get("cloud") else None
        row = {"label": f"窗口 {entry['window']} · 累计 {entry['until_frame_count']} 帧",
               "points": {mode: entry["point_count"]}}
        if archive and archive.suffix.lower() == ".npz":
            row["cloud"] = pack_cloud(cloud_sample(archive, 12500), geometry["center"], geometry["radius"])
        rows.append(row)
    return rows


def training_data(run):
    file = run / "train" / "train.log"
    rows = []
    if file.is_file():
        for line in file.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
                step, count = int(record["step"]), int(record["gaussians"])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
            rows.append({"step": step, "count": count})
    return rows


def scene_data(run, key, root):
    presentation = run / "presentation"
    media = presentation / "media"
    media.mkdir(parents=True, exist_ok=True)
    raw_views = load(run / "input" / "views.json", [])
    if isinstance(raw_views, dict):
        raw_views = raw_views.get("views", [])
    scores, score_path = load_scores(run)
    depth_previews = depth_assets(run, media)
    prepared = prepared_depth(run, media)
    frames = [media_record(view, run, media, depth_previews, prepared, scores)
              for view in raw_views if "id" in view]
    counts = {split: sum(frame["split"] == split for frame in frames)
              for split in dict.fromkeys([frame["split"] for frame in frames])}
    with_depth = sum(bool(frame["depth"]) for frame in frames)
    geometry = point_data(run)
    export = parse_manifest(run)
    review = score_summary(frames)
    review["source"] = load(run / "evaluation" / "summary.json", {})
    input_info = preparation_info(run)
    poster_frames = [f for f in frames if f["image"]]
    poster = poster_frames[len(poster_frames) // 2]["image"] if poster_frames else None
    variants = geometry["variants"] if geometry else {}
    score_copy = None
    if score_path:
        score_copy = presentation / "per_view.csv"
        write(score_copy, score_path.read_text(encoding="utf-8"))
    records = evidence_records(run, presentation)
    support = load(run / "evaluation" / "support.json", {}).get("views", [])
    support_by_id = {str(item["id"]): item for item in support}
    diagnosis = None
    if key == "s20" and {"992", "1051"}.issubset(support_by_id):
        diagnosis = {"train": support_by_id["992"], "test": support_by_id["1051"]}
    training = training_data(run)
    return {
        "type": "scene", "key": key, "name": SCENES[key], "run": run.name, "built": timestamp(),
        "stages": [
            stage("输入与相机", frames, f"{len(frames)} 帧", "按输入清单保留相机矩阵与划分。"),
            stage("深度", with_depth, f"{with_depth} 帧可查看", "历史 PGSR 推理深度，本轮筛选后用于融合。"),
            stage("回访融合", variants, " / ".join(f"{mode.upper()} {data['total']:,}" for mode, data in variants.items()),
                  "两种设置共享画布视角。"),
            stage("高斯训练", training, f"{training[-1]['step']:,} 步 · {training[-1]['count']:,} 高斯" if training else "",
                  "完整高斯导出后可打开原生查看器。"),
            stage("固定视角评价", review["count"], f"{review['count']} 帧", "读取本轮逐帧评价。"),
            stage("可重开导出", export, f"SH{export['sh_degree']} + 点云" if export else "", "使用原生 Fly2Twin 查看器。"),
        ],
        "counts": counts, "depth_count": with_depth, "poster": poster, "frames": frames, "geometry": geometry,
        "evaluation": review, "export": export, "records": records, "input": input_info,
        "depth_source": "历史 PGSR 推理深度 · 本轮筛选" + ("与对齐" if prepared else "") if with_depth else None,
        "diagnosis": diagnosis,
        "reviews": review_assets(run, presentation), "growth": growth_data(run, geometry),
        "training": training,
        "metrics_csv": relative(score_copy, presentation),
        "video": "progress.mp4" if (presentation / "progress.mp4").is_file() else None,
        "home": relative(root / "progress" / "index.html", presentation),
        "viewer_path": f"/fly2twin/viewer/?manifest=/fly2twin_work/{key}/{run.name}/export/scene.json&quality=high&guided=1",
    }


def timestamp():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="minutes")


def output_page(data, destination):
    from html import escape
    if data["type"] == "home":
        reports = (("round2/index.html", "S20 连续漫游与仿真"), ("coverage/index.html", "S20 补覆盖前后"),
                   ("revisit/index.html", "三组回访校正对照"))
        data = dict(data, comparisons=[{"url": url, "name": name} for url, name in reports
                                       if (destination / url).is_file()])
        if (destination / "final-progress.mp4").is_file():
            data["video"] = "final-progress.mp4"
    title = escape(f"{data['name']} · Fly2Twin")
    template = (SOURCE / "presentation.html").read_text(encoding="utf-8")
    css = (SOURCE / "presentation.css").read_text(encoding="utf-8")
    js = (SOURCE / "presentation.js").read_text(encoding="utf-8")
    write(destination / "index.html", template.replace("{{TITLE}}", title)
          .replace("{{STYLE}}", css).replace("{{SCRIPT}}", js))
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    write(destination / "data.js", f"window.fly2twinProgress = {payload};\n")


def build(root, run_id, videos=False, ffmpeg=None):
    scenes = []
    for key in SCENES:
        run = root / key / run_id
        data = scene_data(run, key, root)
        destination = run / "presentation"
        if videos and data["poster"]:
            from presentation_video import video
            video(data, destination, ffmpeg)
            data["video"] = "progress.mp4"
        output_page(data, destination)
        scenes.append(data)
    progress = root / "progress"
    progress.mkdir(parents=True, exist_ok=True)
    combined = progress / "fly2twin-progress.mp4"
    if videos and all(scene["video"] for scene in scenes):
        from presentation_video import concatenate, verify
        videos_by_path = [root / scene["key"] / run_id / "presentation" / scene["video"] for scene in scenes]
        combined_probe = concatenate(videos_by_path, combined, ffmpeg)
        probes = {scene["key"]: verify(path, ffmpeg) for scene, path in zip(scenes, videos_by_path)}
        dump(progress / "video-check.json", {"scenes": probes, "combined": combined_probe})
    cards = []
    for scene in scenes:
        assets = root / scene["key"] / run_id / "presentation"
        cards.append({key: scene[key] for key in ("key", "name", "stages", "evaluation", "counts", "export")} | {
            "url": relative(assets / "index.html", progress),
            "poster": relative(assets / scene["poster"], progress) if scene["poster"] else None,
            "video": relative(assets / scene["video"], progress) if scene["video"] else None,
        })
    output_page({
        "type": "home", "name": "场景重建进度", "run": run_id, "built": timestamp(), "scenes": cards,
        "video": combined.name if combined.is_file() else None,
    }, progress)


class LocalHandler(SimpleHTTPRequestHandler):
    """Expose the review pages, viewer assets and model exports on loopback."""

    def __init__(self, *args, workspace, **kwargs):
        self.workspace = workspace
        super().__init__(*args, directory=str(workspace.parent), **kwargs)

    def translate_path(self, path):
        path = unquote(urlsplit(path).path)
        components = Path(path).parts
        if ".." in components or any(segment.startswith(".") for segment in components[1:]):
            return str(self.workspace / ".unavailable")
        if path.startswith("/fly2twin/viewer/"):
            base = REPO / "viewer"
            target = base / path[len("/fly2twin/viewer/"):]
        elif path.startswith("/fly2twin_work/progress/"):
            base = self.workspace / "progress"
            target = base / path[len("/fly2twin_work/progress/"):]
        else:
            match = re.fullmatch(r"/fly2twin_work/(counter|s20)/([\w-]+)/(presentation|export)/(.*)", path)
            if not match:
                return str(self.workspace / ".unavailable")
            scene, run, folder, remainder = match.groups()
            base = self.workspace / scene / run / folder
            target = base / remainder
        target = target.resolve()
        return str(target) if target.is_relative_to(base.resolve()) else str(self.workspace / ".unavailable")

    def list_directory(self, path):
        self.send_error(404)
        return None

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        if urlsplit(self.path).path == "/":
            self.send_response(302)
            self.send_header("Location", "/fly2twin_work/progress/index.html")
            self.end_headers()
        else:
            super().do_GET()

    def send_head(self):
        self.byte_range = None
        range_header = self.headers.get("Range")
        if not range_header:
            return super().send_head()
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            return super().send_head()
        matched = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header)
        size = path.stat().st_size
        if matched and any(matched.groups()):
            start, end = matched.groups()
            if start:
                start = int(start)
                end = min(int(end), size - 1) if end else size - 1
            else:
                start, end = max(0, size - int(end)), size - 1
            if 0 <= start <= end < size:
                file = path.open("rb")
                file.seek(start)
                self.byte_range = end - start + 1
                self.send_response(206)
                self.send_header("Content-Type", self.guess_type(str(path)))
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(self.byte_range))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                return file
        self.send_response(416)
        self.send_header("Content-Range", f"bytes */{size}")
        self.end_headers()
        return None

    def copyfile(self, source, outputfile):
        if self.byte_range is None:
            super().copyfile(source, outputfile)
            return
        remaining = self.byte_range
        while remaining:
            chunk = source.read(min(remaining, 1024 * 1024))
            if not chunk:
                break
            outputfile.write(chunk)
            remaining -= len(chunk)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=WORK)
    parser.add_argument("--run", default=DEFAULT_RUN)
    parser.add_argument("--videos", action="store_true")
    parser.add_argument("--ffmpeg")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    root = args.workspace.resolve()
    if not args.serve:
        build(root, args.run, args.videos, args.ffmpeg)
        print(root / "progress" / "index.html")
        return
    handler = partial(LocalHandler, workspace=root)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"http://127.0.0.1:{args.port}/fly2twin_work/progress/index.html", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
