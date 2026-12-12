"""Read back floor 9 geometry, test optical support and prepare local review media."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np

from common import S20, pct, sha256, write_csv, write_json
from floor9_capture import WINDOW_REPLAY, WINDOWS, SIZE, polynomial_model, calibration
from floor9_compare import BANDS, csv_rows, load_window, xy_slots, pose, score, status_summary

FFMPEG = S20 / "method_baselines/tools/ffmpeg_imageio_0_6_0/ffmpeg-linux-x86_64-v7.0.2"
FFPROBE = S20 / "calibration_environment/li_init_ros1/bin/ffprobe"
EXAMPLES = {"high": 32, "low": 37}


def field_of_view(path, replay):
    raw, _, settings = calibration(replay / "high")
    camera_z = (.5, .75, 1., 1.5, 2., 3., 4.5, 6., 20., 1000.)
    model = {n: polynomial_model(raw, n) for n in ("left", "right")}
    t = {n: np.asarray(settings[f"T_mid_from_{n}"]) for n in model}
    v, u = np.indices(SIZE[::-1], dtype="f8")
    rays = np.stack((u, v, np.ones_like(u)), axis=-1).reshape(-1, 3) @ np.linalg.inv(settings["K_cam0"]).T
    center = ((u >= .3*SIZE[0]) & (u < .7*SIZE[0])).ravel()
    rows = []
    sheet = []
    for z in camera_z:
        points = rays*z
        visible = {n: m.project((points-t[n][:3, 3]) @ t[n][:3, :3])[1] for n, m in model.items()}
        shared = visible["left"] & visible["right"]
        columns = np.nonzero(shared.reshape(SIZE[::-1]))[1]
        rows.append({"cam0_z_m": z, "cam0_px": len(rays), "center_px": int(center.sum()),
                     "outer_px": int((~center).sum()), "left_px": int(visible["left"].sum()),
                     "right_px": int(visible["right"].sum()), "both_px": int(shared.sum()),
                     "both_center_px": int((shared & center).sum()),
                     "both_outer_px": int((shared & ~center).sum()),
                     "both_min_u": int(columns.min()) if len(columns) else None,
                     "both_max_u": int(columns.max()) if len(columns) else None})
        if z in (.5, 1.5, 3., 6.):
            panels = np.full((*SIZE[::-1], 3), (24, 24, 24), dtype="u1")
            panels[(visible["left"] & ~shared).reshape(SIZE[::-1])] = (163, 78, 41)
            panels[(visible["right"] & ~shared).reshape(SIZE[::-1])] = (53, 100, 155)
            panels[shared.reshape(SIZE[::-1])] = (129, 211, 75)
            for col in (.3, .7):
                cv2.line(panels, (int(col*SIZE[0]), 0), (int(col*SIZE[0]), SIZE[1]-1), (255,255,255), 1)
            legend = f"cam0 Z={z:g}m; both: {int(shared.sum())} px; outer: {int((shared & ~center).sum())} px"
            cv2.putText(panels, legend, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .53, (255, 255, 255), 1, cv2.LINE_AA)
            sheet.append(panels)
    write_csv(path / "vendor_optical_support.csv", rows)
    cv2.imwrite(str(path / "vendor_optical_support.png"),
                np.vstack((np.hstack(sheet[:2]), np.hstack(sheet[2:]))))


def ply(path, points, label):
    values = np.empty(len(points), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                          ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    for i, key in enumerate(("x", "y", "z")):
        values[key] = points[:, i]
    for key, channel in zip(("red", "green", "blue"), label):
        values[key] = channel
    with path.open("wb") as stream:
        stream.write(("\n".join(("ply", "format binary_little_endian 1.0",
                      "comment cam0 optical axes at left device header, metres",
                      f"element vertex {len(points)}", "property float x", "property float y",
                      "property float z", "property uchar red", "property uchar green",
                      "property uchar blue", "end_header")) + "\n").encode())
        values.tofile(stream)
    return {"path": path.name, "points": len(points), "sha256": sha256(path)}


def sparse_eval(capture, path, replay):
    fit_path = capture / "score/train_fit.json"
    fitted = json.loads(fit_path.read_text())
    frames, segments, assets = [], {}, []
    zero = np.zeros(7)
    for name in WINDOWS:
        for f in load_window(capture, name, replay):
            i = f["pair"]
            model, body, t, k = f["model"], f["cam0_body"], f["time"], f["k"]
            sparse = np.load(capture / name / "frames" / f"{i:02d}.npz")
            xyz = sparse["sift_xyz_cam0"]
            xyz = xyz[(xyz[:, 2] >= .5) & (xyz[:, 2] < 6.)]
            uv, inside = xy_slots(xyz, k)
            bins = np.searchsorted([b[2] for b in BANDS], xyz[:, 2], side="right")
            _, one = np.unique(uv[inside], axis=0, return_index=True)
            unique = np.sort(np.r_[np.flatnonzero(inside)[one], np.flatnonzero(~inside)])
            xyz, uv, inside, bins = xyz[unique], uv[unique], inside[unique], bins[unique]
            if f["row"]["supports_common_pose_shift_grid"] != "True":
                frames.append({"window": name, "pair": i, "arm": "no_pose", "group": "all",
                               "stereo_candidates": len(xyz), "valid_depth": 0, "no_pose": len(xyz),
                               "outside_cam0": int((~inside).sum()), "no_lidar_support": 0,
                               "sparse_lidar_support": 0, "occlusion_candidates": 0,
                               "abs_z_m_P50_P95": None, "signed_z_m_median": None})
                continue
            outer = (uv[:, 0] < .3*SIZE[0]) | (uv[:, 0] >= .7*SIZE[0])
            local_joint = np.array(fitted[name]["candidates"]["joint"]["selected"]["x_scaled"])
            for arm, model_x in (("vendor", zero), ("local_dense_joint", local_joint)):
                r, p = pose(model, body, t, model_x)
                zs = score(xyz, uv, inside, f["world"], k, r[0], p[0])
                if i == EXAMPLES[name] and arm == "vendor":
                    assets.extend([ply(path / f"{name}_{i}_raw_lidar.ply", (f["world"] - p[0]) @ r[0], (72, 166, 237)),
                                   ply(path / f"{name}_{i}_stereo.ply", f["stereo"], (245, 173, 50))])
                selections = {"all": np.ones(len(xyz), bool), "outer": inside & outer,
                              "central": inside & ~outer, "out_of_view": ~inside}
                selections.update({band[0]: inside & (bins == idx) for idx, band in enumerate(BANDS)})
                for key, keep in selections.items():
                    stats = status_summary(zs, keep)
                    frames.append({"window": name, "pair": i, "arm": arm, "group": key, **stats})
                    segment = "time_holdout" if i >= 30 else "time_fit"
                    dst = segments.setdefault(name, {}).setdefault(arm, {}).setdefault(segment, {}).setdefault(key, {
                        "abs_values": [], "signed_values": [], "stereo_candidates": 0, "frames": [], "no_lidar_support": 0,
                        "sparse_lidar_support": 0, "occlusion_candidates": 0, "outside_cam0": 0,
                    })
                    vals = zs["signed_stereo_minus_lidar_m"][keep & (zs["state"] == "ok")]
                    if len(vals):
                        dst["frames"].append(i)
                    dst["abs_values"].extend(abs(vals).tolist())
                    dst["signed_values"].extend(vals.tolist())
                    for field in ("stereo_candidates", "no_lidar_support", "sparse_lidar_support",
                                  "occlusion_candidates", "outside_cam0"):
                        dst[field] += stats[field]
    for arms in segments.values():
        for arm in arms.values():
            for segment in arm.values():
                for group in segment.values():
                    absolute = group.pop("abs_values")
                    signed = group.pop("signed_values")
                    group["valid_px"] = len(absolute)
                    group["abs_z_p50_p95"] = pct(absolute)
                    group["signed_z_m_median"] = float(np.median(signed)) if len(signed) else None
    write_csv(path / "sparse_frame_scores.csv", frames)
    write_json(path / "sparse_geometry.json", segments)
    write_json(path / "example_clouds.json", assets)


def video_and_page(capture, path, ffmpeg, ffprobe):
    baseline = {(row["window"], int(row["pair"])): {"abs": row["abs_z_m_P50_P95"], "valid": row["valid_depth"],
                "total": row["stereo_candidates"]} for row in csv_rows(capture / "score/per_frame.csv")
                if row["arm"] == "vendor_deskew" and row["group"] in ("fit", "time")}
    files = {}
    for name in WINDOWS:
        for row in csv_rows(capture / name / "frame_binding.csv"):
            i = int(row["pair"])
            overlay = capture / "score/overlays" / f"{name}_{i:02d}.jpg"
            if overlay.exists():
                img = f"../score/overlays/{overlay.name}"
            else:
                img = f"../{name}/frames/{i:02d}_stereo.jpg"
            files.setdefault(name, []).append({"i": i, "seq": row["stereo_sequence"], "img": img,
                "rect": f"../{name}/frames/{i:02d}_stereo.jpg", "pose": row["supports_common_pose_shift_grid"] == "True",
                "left": row["left_device_ns"], **baseline[name, i]})
    template = Path(__file__).with_name("floor9_gallery.html")
    (path / "index.html").write_text(template.read_text().replace("__FRAME_JSON__", json.dumps(files, ensure_ascii=False)))
    inputs = [row["img"] for window in WINDOWS for row in files[window] if row["pose"]]
    frames_out = path / "video_frames"
    frames_out.mkdir()
    for i, relative in enumerate(inputs):
        (frames_out / f"{i:03d}.jpg").symlink_to((path / relative).resolve())
    movie = path / "progress.mp4"
    subprocess.run([str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error", "-framerate", "6",
                    "-i", str(frames_out / "%03d.jpg"), "-c:v", "libx264", "-vf", "fps=24,scale=1280:1012",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie)], check=True)
    subprocess.run([str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(movie),
                    "-f", "null", "-"], check=True)
    check = json.loads(subprocess.check_output([str(ffprobe), "-v", "error", "-select_streams", "v:0",
                       "-count_frames", "-show_entries", "stream=codec_name,width,height,pix_fmt,duration,nb_read_frames",
                       "-of", "json", str(movie)]))
    check.update({"source_overlays": len(inputs), "frozen_stereo_pairs": 90, "video_sha256": sha256(movie),
                  "gallery_sha256": sha256(path / "index.html"),
                  "diagnostics_source_sha256": sha256(Path(__file__).resolve()),
                  "template_sha256": sha256(template)})
    write_json(path / "media_receipt.json", check)
    shutil.rmtree(frames_out)


def run(capture, out, replay, ffmpeg, ffprobe):
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    field_of_view(out, replay)
    sparse_eval(capture, out, replay)
    video_and_page(capture, out, ffmpeg, ffprobe)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--replay", type=Path, default=WINDOW_REPLAY)
    p.add_argument("--ffmpeg", type=Path, default=FFMPEG)
    p.add_argument("--ffprobe", type=Path, default=FFPROBE)
    args = p.parse_args()
    run(args.capture, args.out, args.replay, args.ffmpeg, args.ffprobe)
