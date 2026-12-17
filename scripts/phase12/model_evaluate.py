"""Reopen the new full SH3 scene and score the two frozen development groups."""

from operator import ge, le
from pathlib import Path
from time import perf_counter

import cv2
import gsplat
import numpy as np
import torch
import torchmetrics
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from recon.gaussian.render import render as rasterize
from recon.io.common import dump
from recon.io.ply import read_ply
from scripts.phase9.visual.input_data import digest
from scripts.phase9.visual.render_views import gaussian_renderer
from scripts.phase10.training.inputs import HEIGHT, REPO, WIDTH, read
from scripts.phase10.training.score_dev import RGB_FIELDS, mean, native_rgb_meter, roi_result, scalar_depth, write
from .model_survey import open_surveys
from .model_training import END_TRAIN, verify_export, verify_raw_observations

ALPHA_MIN = .6
METRICS = (*RGB_FIELDS, "coverage", "own_z_p50_m", "own_z_p90_m")
GATES = {
    "psnr_db": (ge, 21.93),
    "lpips_alex": (le, .2430),
    "coverage": (ge, .9900),
    "own_z_p50_m": (le, .0217),
    "own_z_p90_m": (le, .1002),
}
ROI_CONFIG = REPO / "scripts/phase10/audit/diagnostics.json"
VIEW_ROSTER = REPO / "study/phase11/protocol.json"


def write_png(path, rgb):
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise IOError(f"Could not write {path}")


def u8(rgb):
    return np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def depth_color(values, valid, low, high):
    level = (values - low) / (high - low)
    color = cv2.cvtColor(cv2.applyColorMap(u8(level), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    color[~valid] = 0
    return color


def plate(output, survey, frame, render_path):
    truth = survey.rgb(frame, WIDTH, HEIGHT)
    sensor_z, measured = survey.registered_depth(frame, WIDTH, HEIGHT)
    with np.load(render_path, allow_pickle=False) as data:
        rgb, z, alpha = (data[channel] for channel in ("rgb", "depth", "alpha"))
    projected = (z > 0) & (alpha >= ALPHA_MIN)
    own = measured & projected
    depth_range = (.5, 6.)
    error_range = (0., .15)
    images = [
        ("Raw RGB", truth),
        ("Full SH3, classic", u8(rgb)),
        ("Measured optical z (0.5 to 6 m)", depth_color(sensor_z, measured, *depth_range)),
        ("Gaussian optical z (0.5 to 6 m)", depth_color(z, projected, *depth_range)),
        ("Coverage (green), measured-only (orange)", np.where(
            own[..., None], [56, 161, 105], np.where(measured[..., None], [238, 150, 47], 0)).astype(np.uint8)),
        ("Absolute z error (0 to 150 mm)", depth_color(np.abs(z - sensor_z), own, *error_range)),
    ]
    labeled = []
    for title, image in images:
        band = np.full((32, WIDTH, 3), 24, dtype=np.uint8)
        cv2.putText(band, title, (9, 23), cv2.FONT_HERSHEY_SIMPLEX, .60, (246, 246, 246), 1, cv2.LINE_AA)
        labeled.append(np.concatenate((band, image)))
    rows = [np.concatenate(labeled[i:i + 2], axis=1) for i in range(0, len(labeled), 2)]
    write_png(output, np.concatenate(rows))


def readback_checkpoint(checkpoint, export, surveys, renders, witnesses):
    scene = read(export / "scene.json")
    with np.load(export / "cameras.npz", allow_pickle=False) as cams:
        survey = surveys["legacy"]
        timestamps = np.array([round(float(r["rgb_s"]) * 1e9) for r in survey.rows], dtype=np.int64)
        np.testing.assert_array_equal(cams["timestamp_ns"], timestamps)
    if scene["checkpoint"] != "../train/final.pt":
        raise ValueError("Model scene does not use the relocatable checkpoint reference")
    cloud = read_ply(export / scene["cloud"])
    with np.load(export.parent / "fuse/initial.npz", allow_pickle=False) as initial:
        np.testing.assert_array_equal(np.column_stack([cloud[name] for name in "xyz"]), initial["points"])
        colors = np.rint(initial["colors"] * 255).astype(np.uint8)
        np.testing.assert_array_equal(np.column_stack([cloud[name] for name in ("red", "green", "blue")]), colors)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    tensors = saved["splats"]
    if (saved["iteration"] != END_TRAIN or saved["active_sh_degree"] != 3
            or len(tensors["means"]) != scene["gaussian_count"]):
        raise ValueError("Reopened checkpoint differs from the expected H2 export")
    # Require exact coefficient readback. Export normalizes the rotation quaternions.
    points = read_ply(export / "gaussians.ply")
    values = {name: tensor.detach().numpy() for name, tensor in tensors.items()}
    for key, columns in (
        ("means", tuple("xyz")),
        ("scales", tuple(f"scale_{n}" for n in range(3))),
        ("sh0", tuple(f"f_dc_{n}" for n in range(3))),
        ("shN", tuple(f"f_rest_{n}" for n in range(45))),
    ):
        array = values[key].reshape(-1, 3) if key == "sh0" else values[key]
        if key == "shN":
            array = array.transpose(0, 2, 1).reshape(len(points), -1)
        for column, source in zip(columns, array.T, strict=True):
            np.testing.assert_array_equal(points[column], source)
    np.testing.assert_array_equal(points["opacity"], values["opacities"])
    expected_q = values["quats"] / np.linalg.norm(values["quats"], axis=1, keepdims=True)
    for n in range(4):
        np.testing.assert_array_equal(points[f"rot_{n}"], expected_q[:, n])
    del points, values
    splats = {name: tensor.cuda() for name, tensor in tensors.items()}
    intrinsics = surveys["legacy"].K.astype(np.float32)
    intrinsics[:2, 2] += .5
    intrinsics = torch.from_numpy(intrinsics[None]).cuda()
    rows = []
    for key in witnesses:
        split, frame = parse_view(key)
        pose = torch.from_numpy(surveys[split].rgb_poses[frame][None].astype(np.float32)).cuda()
        rgbd, alpha, _ = rasterize(splats, pose, intrinsics, WIDTH, HEIGHT, degree=3, depth=True)
        image = rgbd[0].cpu().numpy()
        with np.load(renders / split / f"{frame:03d}.npz", allow_pickle=False) as archive:
            frames = zip(("rgb", "depth", "alpha"),
                         (np.clip(image[..., :3], 0, 1), image[..., 3], alpha[0, ..., 0].cpu().numpy()),
                         strict=True)
            row = {"split": split, "frame_id": frame}
            for name, pixels in frames:
                error = np.abs(pixels - archive[name])
                row[f"{name}_mae"] = float(error.mean())
                row[f"{name}_max"] = float(error.max())
            rows.append(row)
    maxima = {key: max(row[key] for row in rows) for key in rows[0] if key.endswith(("_mae", "_max"))}
    return {
        "cloud_points": len(cloud),
        "gaussians": scene["gaussian_count"],
        "full_sh_coefficients_per_channel": 16,
        "checked_exact_checkpoint_fields": True,
        "paired_frames": len(rows),
        "matches_checkpoint": all(np.isfinite(value) for value in maxima.values()) and
                              all(maxima[f"{name}_mae"] <= 1e-4 for name in ("rgb", "depth", "alpha")),
        "maxima": maxima,
        "rows": rows,
    }


def parse_view(key):
    split, frame = key.split("_")
    return split, int(frame)


def group_summary(rows, errors):
    measured = sum(row["measured_pixels"] for row in rows)
    valid = sum(row["own_z_pixels"] for row in rows)
    if measured < 1 or valid < 1:
        raise ValueError("A development group has no valid measured/predicted depth pair")
    tail = sorted(rows, key=lambda row: row["lpips_alex"], reverse=True)[:19]
    return {
        "frames": len(rows),
        "rgb_pixels": len(rows) * WIDTH * HEIGHT,
        "measured_pixels": measured,
        "coverage": valid / measured,
        **{metric: mean(rows, metric) for metric in (*RGB_FIELDS, *(f"center_{name}" for name in RGB_FIELDS))},
        **scalar_depth("own_z", np.concatenate(errors)),
        "worst_psnr_frame": min(rows, key=lambda row: row["psnr_db"])["frame_id"],
        "worst_lpips_frame": tail[0]["frame_id"],
        "worst_depth_p90_frame": max(rows, key=lambda row: row["own_z_p90_m"] or -1)["frame_id"],
        "worst_fifth_lpips": mean(tail, "lpips_alex"),
        "worst_fifth_frames": [row["frame_id"] for row in tail],
    }


@torch.inference_mode()
def evaluate(run, raw):
    start = perf_counter()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    surveys = open_surveys(run, raw)
    old = surveys["legacy"]
    verify_raw_observations(old)
    checkpoint = run / "train/fit/restart.pt"
    model = run / "train/model"
    verify_export(model, checkpoint)
    export = model / "export"
    render, identity = gaussian_renderer(export, old, WIDTH, HEIGHT, old.K)
    torch.cuda.reset_peak_memory_stats()
    meter = native_rgb_meter(LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).eval().cpu(), "cpu")
    weights_dir = Path(torch.hub.get_dir()) / "checkpoints"
    weights = Path(torchmetrics.__file__).parent / "functional/image/lpips_models"
    output = run / "evaluate"
    output.mkdir()
    renders = output / "render"
    fixed = read(VIEW_ROSTER)["diagnostic"]["default_views"]
    roi = read(ROI_CONFIG)

    per_view, per_roi, cameras = [], [], {}
    summaries, checksums = {}, {}
    for split, survey in surveys.items():
        if len(survey.holdout) != 91:
            raise ValueError(f"{split} must contain exactly 91 development cameras")
        folder = renders / split
        folder.mkdir(parents=True)
        rows, errors = [], []
        camera_rows = {}
        for frame in map(int, survey.holdout):
            pose = survey.rgb_poses[frame]
            rgb, z, alpha = render(pose)
            if not all(np.isfinite(value).all() for value in (rgb, z, alpha)):
                raise ValueError(f"Non-finite render at {split}/{frame}")
            path = folder / f"{frame:03d}.npz"
            np.savez(path, rgb=rgb, depth=z, alpha=alpha)
            checksums[str(path.relative_to(output))] = digest(path)
            truth = survey.rgb(frame, WIDTH, HEIGHT).astype(np.float32) / 255
            sensor_z, measured = survey.registered_depth(frame, WIDTH, HEIGHT)
            own = measured & (z > 0) & (alpha >= ALPHA_MIN)
            error = np.abs(z[own] - sensor_z[own])
            full = meter(truth, [rgb])[0]
            rois = []
            roi_result(rois, meter, truth, [rgb], split, frame, roi)
            for name, box, scores in rois:
                per_roi.append({"split": split, "frame_id": frame, "label": name,
                                "xyxy": " ".join(map(str, box)), **scores[0]})
            row = {
                "split": split, "frame_id": frame, **full,
                **{f"center_{key}": value for key, value in rois[0][2][0].items()},
                "measured_pixels": int(measured.sum()),
                "coverage": float(own.sum() / measured.sum()) if measured.any() else None,
                **scalar_depth("own_z", error),
            }
            rows.append(row)
            errors.append(error)
            source = survey.rows[frame]
            camera_rows[str(frame)] = {"c2w": pose.tolist(), "rgb": source["rgb"], "depth": source["depth"],
                                       "rgb_s": float(source["rgb_s"]), "depth_s": float(source["depth_s"])}
        cameras[split] = camera_rows
        per_view.extend(rows)
        summaries[split] = group_summary(rows, errors)
        print(f"H2 {split}: {len(rows)} views, {perf_counter() - start:.1f}s", flush=True)
    write(output / "per_frame.csv", per_view)
    write(output / "roi.csv", per_roi)
    dump(output / "camera_ledger.json", cameras)
    with (output / "render.sha256").open("w") as stream:
        for path, sha in checksums.items():
            stream.write(f"{sha}  {path}\n")
    del render
    torch.cuda.empty_cache()
    reopen = readback_checkpoint(checkpoint, export, surveys, renders, fixed)
    dump(output / "reopen.json", reopen)
    review = set(fixed)
    for split, summary in summaries.items():
        for field in ("worst_psnr_frame", "worst_lpips_frame", "worst_depth_p90_frame"):
            review.add(f"{split}_{summary[field]:03d}")
    plates = output / "key_views"
    plates.mkdir()
    for key in sorted(review):
        split, frame = parse_view(key)
        plate(plates / f"{key}.png", surveys[split], frame, renders / split / f"{frame:03d}.npz")

    split_values = list(summaries.values())
    joint = {key: mean(split_values, key) for key in METRICS}
    gates = {name: {"status": "PASS" if op(joint[name], limit) else "FAILED", "threshold": limit,
                    "operator": ">=" if op is ge else "<=", "value": joint[name]}
             for name, (op, limit) in GATES.items()}
    passed = all(row["status"] == "PASS" for row in gates.values()) and reopen["matches_checkpoint"]
    receipt = {
        "status": "PASS" if passed else "FAILED",
        "arm": "H2",
        "iteration": END_TRAIN,
        "frames": len(per_view),
        "groups": summaries,
        "equal_weight_joint": {"weights": {"legacy": .5, "extra": .5}, **joint},
        "gates": gates,
        "projection": "640×480 fixed original RGB cameras, no image alignment; black background",
        "depth": "Absolute optical z in metres, measured with predicted z > 0 and alpha >= 0.6. Pixels pooled per group; groups equally weighted.",
        "resolution": [WIDTH, HEIGHT],
        "K_opencv": old.K.tolist(),
        "rasterize_mode": "classic",
        "gsplat": gsplat.__version__,
        "torch": torch.__version__,
        "torchmetrics": torchmetrics.__version__,
        "weights_sha256": {
            "alexnet": digest(weights_dir / "alexnet-owt-7be5be79.pth"),
            "lpips_alex": digest(weights / "alex.pth"),
        },
        "inputs_sha256": {
            "checkpoint": digest(checkpoint),
            "camera_archives": {split: digest(survey.path / "survey.npz") for split, survey in surveys.items()},
            "survey_protocol": digest(old.path / "protocol.json"),
            "tsdf": digest(old.path / "registered_rgbd_tsdf.ply"),
        },
        "render_sha256": digest(output / "render.sha256"),
        "per_frame_sha256": digest(output / "per_frame.csv"),
        "camera_ledger_sha256": digest(output / "camera_ledger.json"),
        "reopen_sha256": digest(output / "reopen.json"),
        "key_views": sorted(review),
        "peak_allocated_gpu_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_gpu_mib": torch.cuda.max_memory_reserved() / 2**20,
        "seconds": perf_counter() - start,
        **identity,
    }
    dump(output / "evaluation.json", receipt)
    print(f"H2 development gate {receipt['status']}: {joint}", flush=True)
