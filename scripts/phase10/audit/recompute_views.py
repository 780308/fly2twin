"""Independently recompute fixed-camera RGB and optical-depth evaluation on CPU."""

import argparse
import csv
import hashlib
import json
from math import ceil
from pathlib import Path

import cv2
import numpy as np


REPO = Path(__file__).resolve().parents[3]
BASE_PROTOCOL = REPO / "study/phase9/2026-12-11/P0_tum_3dgs/configs/protocol.json"
LOCKED_FILES = (
    "scripts/phase10/audit/decision_lock.py",
    "scripts/phase10/audit/recompute_views.py",
    "scripts/phase10/audit/render_blind.py",
    "scripts/phase9/visual/render_views.py",
    "scripts/phase9/visual/input_data.py",
    "scripts/phase9/visual/cpu_gaussian_plate.py",
    "recon/gaussian/render.py",
    "recon/io/ply.py",
    "study/phase9/2026-12-11/P0_tum_3dgs/configs/protocol.json",
    "study/phase10/protocol.json",
)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def require_hash(path, digest):
    if sha256(path) != digest:
        raise ValueError(f"Frozen input changed: {path}")


def lpips_weight_files():
    import torch
    import torchmetrics

    return (
        Path(torch.hub.get_dir()) / "checkpoints/alexnet-owt-7be5be79.pth",
        Path(torchmetrics.__file__).parent / "functional/image/lpips_models/alex.pth",
    )


def read_decision(audit, lock):
    if lock is None:
        raise ValueError("A decision lock is required before reading blind pixels.")
    decision = read_json(lock)
    if (decision["schema_version"] != 1 or decision["selected_model"] == "R0"
            or set(decision["models"]) != {"R0", decision["selected_model"]}
            or any(entry["kind"] != "gaussian_ply" for entry in decision["models"].values())
            or len({entry["backend"] for entry in decision["models"].values()}) != 1):
        raise ValueError("Blind evaluation requires exactly R0 and one selected Gaussian on the same backend.")
    require_hash(audit / "split.json", decision["split_sha256"])
    for relative in LOCKED_FILES:
        require_hash(REPO / relative, decision["implementation_sha256"][relative])
    return decision


def read_camera_list(audit, protocol, role, lock):
    if role == "blind":
        read_decision(audit, lock)
        folder = audit / "blind"
        table = folder / "frames.csv"
        for path in (table, folder / "survey.npz"):
            require_hash(path, protocol["frozen_output_sha256"][str(path.relative_to(audit))])
        grouping = protocol["blind_time_blocks"]
    else:
        key = "historical_survey" if role == "legacy" else "extra_survey"
        folder = Path(protocol[key])
        table = audit / f"{role}.csv"
        require_hash(table, protocol["frozen_output_sha256"][table.name])
        require_hash(folder / "survey.npz", protocol["source_metadata_sha256"][str(folder / "survey.npz")])
        grouping = protocol["dev"][role]
    with table.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    groups = {int(frame): int(group) for group, frames in grouping["frame_ids"].items() for frame in frames}
    if groups.keys() != {int(row["frame_id"]) for row in rows}:
        raise ValueError("Frame IDs disagree with frozen blocks")
    return rows, folder / "survey.npz", groups


def registered_native_depth(path, rgb_pose, depth_pose, K):
    original = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if original is None or original.dtype != np.uint16 or original.shape != (480, 640):
        raise ValueError(f"Invalid Kinect depth image: {path}")
    y, x = np.where((original >= 2500) & (original <= 30000))
    ray = np.column_stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones_like(x)])
    depth_point = ray.astype(np.float32) * (original[y, x].astype(np.float32) / 5000)[:, None]
    alignment = np.linalg.solve(rgb_pose, depth_pose).astype(np.float32)
    color_point = depth_point @ alignment[:3, :3].T + alignment[:3, 3]
    z = color_point[:, 2]
    keep = (z >= 0.5) & (z <= 6.0)
    z = z[keep]
    uv = color_point[keep] @ K.astype(np.float32).T
    u, v = np.rint(uv[:, :2] / z[:, None]).astype(np.int32).T
    in_image = (u >= 0) & (u < 640) & (v >= 0) & (v < 480)
    registered = np.full((480, 640), np.inf, dtype=np.float32)
    np.minimum.at(registered, (v[in_image], u[in_image]), z[in_image])
    return registered


def arrays(path, width, height):
    with np.load(path, allow_pickle=False) as frame:
        rgb, z, alpha = (frame[key] for key in ("rgb", "depth", "alpha"))
    if rgb.shape != (height, width, 3) or z.shape != (height, width) or alpha.shape != z.shape:
        raise ValueError(f"Incorrect raster shape: {path}")
    if not all(np.isfinite(a).all() for a in (rgb, z, alpha)):
        raise ValueError(f"Non-finite render pixels: {path}")
    if rgb.min() < -1e-5 or rgb.max() > 1.00001 or alpha.min() < -1e-5 or alpha.max() > 1.00001:
        raise ValueError(f"RGB or alpha outside [0,1]: {path}")
    return rgb, z, alpha


def rgb_metrics(predicted, reference, lpips=None):
    mse = float(np.square(predicted - reference, dtype=np.float64).mean())
    metrics = {"psnr_db": -10 * np.log10(mse) if mse else None}
    if lpips is not None:
        import torch
        from torchmetrics.functional.image import structural_similarity_index_measure

        with torch.inference_mode():
            tensors = [torch.from_numpy(rgb.astype(np.float32)).permute(2, 0, 1)[None]
                       for rgb in (predicted, reference)]
            metrics["lpips_alex"] = float(lpips(*tensors))
            metrics["ssim"] = float(structural_similarity_index_measure(*tensors, data_range=1.0))
            lpips.reset()
    return metrics


def percentiles(values):
    return np.percentile(values, [50, 90]).tolist() if len(values) else [None, None]


def score(audit, role, render_groups, output, lock, use_lpips):
    if output.exists():
        raise FileExistsError(f"Score into a new immutable location: {output}")
    cv2.setNumThreads(1)
    protocol = read_json(audit / "split.json")
    raw = Path(protocol["dataset_root"])
    rows, camera_path, block_map = read_camera_list(audit, protocol, role, lock)
    camera_hash = sha256(camera_path)
    with np.load(camera_path, allow_pickle=False) as cameras:
        K, rgb_pose, depth_pose = (cameras[key] for key in ("K", "rgb_c2w", "depth_c2w"))
    require_hash(audit / "diagnostics.json", protocol["diagnostics_sha256"])
    diagnostics = read_json(audit / "diagnostics.json")

    authorized = read_json(lock) if role == "blind" else None
    if authorized:
        if set(render_groups) != set(authorized["models"]) or not use_lpips:
            raise ValueError("Blind scoring requires both locked renderers and AlexNet LPIPS.")
    model_receipts = {}
    for label, group in render_groups.items():
        receipt = read_json(group / "render_receipt.json")
        if authorized:
            authorized_model = authorized["models"][label]
            if (receipt["lock_sha256"] != sha256(lock) or receipt["model_sha256"] != authorized_model["sha256"]
                    or receipt["arm"] != label or receipt["role"] != "blind" or receipt["raw_pixel_loads"] != 0
                    or receipt["locked_display_representation"] != authorized["representation"]):
                raise ValueError(f"{label} blind render does not match the decision lock")
            if authorized_model["kind"] == "gaussian_ply" and receipt["backend"] != authorized_model.get("backend", "cuda"):
                raise ValueError(f"{label} used a Gaussian rasterizer different from the decision lock")
            asset = Path(authorized_model["asset"])
            require_hash(asset, authorized_model["sha256"])
            require_hash(asset.parent.parent / "identity.json", authorized_model["identity_sha256"])
            actual_render_files = {file.name: sha256(file) for file in (group / role).glob("*.npz")}
            if actual_render_files != receipt["rendered_artifact_sha256"]:
                raise ValueError(f"{label} blind render bytes differ from the recorded roster")
        if receipt["camera_sha256"][role] != camera_hash or receipt["fit_to_images"]:
            raise ValueError(f"{label} did not use fixed cameras")
        if not np.array_equal(receipt["K_opencv"], K):
            raise ValueError(f"{label} did not use the frozen camera intrinsics")
        actual_ids = {int(path.stem) for path in (group / role).glob("*.npz")}
        if actual_ids != set(receipt["frames"][role]) or not actual_ids <= block_map.keys():
            raise ValueError(f"{label} live render files disagree with its receipt/frozen frame list")
        model_receipts[label] = receipt
    width, height = model_receipts[next(iter(render_groups))]["resolution"]
    if (width, height) not in {(320, 240), (640, 480)} or any(
        r["resolution"] != [width, height] for r in model_receipts.values()
    ):
        raise ValueError("Paired renders require one matching frozen image grid")
    ids = set.intersection(*(set(receipt["frames"][role]) for receipt in model_receipts.values()))
    if not ids:
        raise ValueError("No shared cameras across compared models")
    if role == "blind" and (ids != block_map.keys() or (width, height) != (640, 480)):
        raise ValueError("Blind evaluation must use the full roster at 640x480.")
    lpips = None
    weight_hashes = None
    if use_lpips:
        import torch
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        paths = lpips_weight_files()
        if authorized:
            for path in paths:
                require_hash(path, authorized["lpips_weight_sha256"][path.name])
        torch.set_num_threads(2)
        lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).cpu().eval()
        weight_hashes = {path.name: sha256(path) for path in paths}

    denominator = {block: 0 for block in range(1, 6)}
    pooled = {label: {block: [] for block in range(1, 6)} for label in render_groups}
    frame_scores = []
    raw_pixel_hashes = {}
    for row in rows:
        ident = int(row["frame_id"])
        if ident not in ids:
            continue
        block = block_map[ident]
        if role == "blind":
            raw_pixel_hashes.update({row[key]: sha256(raw / row[key]) for key in ("rgb", "depth")})
        reference = cv2.imread(str(raw / row["rgb"]), cv2.IMREAD_COLOR)
        if reference is None or reference.shape != (480, 640, 3):
            raise ValueError(f"Invalid reference RGB at frame {ident}")
        reference = cv2.cvtColor(reference, cv2.COLOR_BGR2RGB)
        depth = registered_native_depth(raw / row["depth"], rgb_pose[ident], depth_pose[ident], K)
        if width == 320:
            reference = cv2.resize(reference, (width, height), interpolation=cv2.INTER_AREA)
            # INTER_NEAREST_EXACT at this integer ratio selects native indices 2k+1.
            depth = depth[1::2, 1::2]
        reference = reference.astype(np.float32) / 255
        valid = np.isfinite(depth)
        denominator[block] += int(valid.sum())
        estimates = {arm: arrays(root / role / f"{ident:03d}.npz", width, height)
                     for arm, root in render_groups.items()}
        own = {arm: (a >= .6) & (z > 0) & valid for arm, (_, z, a) in estimates.items()}
        common = np.logical_and.reduce(list(own.values()))
        special = diagnostics["known_views"].get(role, {}).get(f"{ident:03d}", {}).get("crops", [])
        crops = [{"label": "中心", "xyxy": diagnostics["common_center_crop_xyxy"]}, *special]
        for arm, (rgb, z, _) in estimates.items():
            error = np.abs(z[common] - depth[common])
            pooled[arm][block].append(error)
            metrics = rgb_metrics(rgb, reference, lpips)
            crop_stats = []
            for crop in crops:
                box = [coordinate * (width // 320) for coordinate in crop["xyxy"]]
                x0, y0, x1, y1 = box
                cy, cx = slice(y0, y1), slice(x0, x1)
                sub = common[cy, cx]
                roi_error = np.abs(z[cy, cx][sub] - depth[cy, cx][sub])
                crop_stats.append(dict(label=crop["label"], xyxy=box, pixels=(x1-x0)*(y1-y0),
                                       measured_n=int(valid[cy, cx].sum()), own_n=int(own[arm][cy, cx].sum()),
                                       common_n=int(sub.sum()), depth_p50_p90_m=percentiles(roi_error),
                                       **rgb_metrics(rgb[cy, cx], reference[cy, cx])))
            frame_scores.append(dict(arm=arm, frame_id=ident, block=block, **metrics,
                                     measured_n=int(valid.sum()), own_n=int(own[arm].sum()),
                                     common_n=int(common.sum()), depth_p50_p90_m=percentiles(error),
                                     rgb_pixels=width*height, crops=crop_stats))
    summary = {}
    for arm in render_groups:
        groups = summary[arm] = {}
        selected = [frame for frame in frame_scores if frame["arm"] == arm]
        for block in range(6):
            items = [frame for frame in selected if not block or frame["block"] == block]
            if not items:
                continue
            errors = pooled[arm][block] if block else [e for values in pooled[arm].values() for e in values]
            measured = sum(denominator.values()) if not block else denominator[block]
            groups[str(block or "all")] = dict(frames=len(items), measured_n=measured,
                                                own_n=sum(frame["own_n"] for frame in items),
                                                common_n=sum(frame["common_n"] for frame in items),
                                                depth_p50_p90_m=percentiles(np.concatenate(errors)),
                                                psnr_db=float(np.mean([frame["psnr_db"] for frame in items])))
            if lpips is not None:
                tail = sorted(items, key=lambda row: row["lpips_alex"], reverse=True)[:ceil(len(items) * .2)]
                groups[str(block or "all")].update(
                    lpips_alex=float(np.mean([frame["lpips_alex"] for frame in items])),
                    ssim=float(np.mean([frame["ssim"] for frame in items])),
                    own_worst_fifth_lpips=float(np.mean([frame["lpips_alex"] for frame in tail])),
                    own_worst_fifth_ids=[frame["frame_id"] for frame in tail],
                )
    paired = {}
    if "R0" in summary:
        comparison = {arm: {row["frame_id"]: row for row in frame_scores if row["arm"] == arm}
                      for arm in render_groups}
        for arm, groups in summary.items():
            if arm == "R0":
                continue
            paired[arm] = {}
            for name, child in groups.items():
                base = summary["R0"][name]
                pair = dict(psnr_delta_db=child["psnr_db"]-base["psnr_db"],
                            own_coverage_change_pp=100*(child["own_n"]-base["own_n"])/base["measured_n"],
                            common_depth_percent_change=[100*(after/before-1) for before, after in zip(
                                base["depth_p50_p90_m"], child["depth_p50_p90_m"], strict=True
                            )] if all(base["depth_p50_p90_m"]) else None)
                if lpips is not None:
                    tail_ids = base["own_worst_fifth_ids"]
                    tail = float(np.mean([comparison[arm][frame]["lpips_alex"] for frame in tail_ids]))
                    pair.update(lpips_percent_change=100*(child["lpips_alex"]/base["lpips_alex"]-1),
                                ssim_delta=child["ssim"]-base["ssim"], baseline_worst_fifth_ids=tail_ids,
                                paired_baseline_tail_lpips=tail,
                                paired_baseline_tail_lpips_percent_change=100*(tail/base["own_worst_fifth_lpips"]-1))
                paired[arm][name] = pair
    evidence = dict(role=role, fixed_camera_sha256=camera_hash, resolution=[width, height],
                    evaluated_ids=sorted(ids), frozen_role_count=len(rows), render_directories=render_groups,
                    common_mask_models=list(render_groups), score=summary, change_against_R0=paired,
                    per_frame=frame_scores, lpips_weight_sha256=weight_hashes)
    if role == "blind":
        evidence.update(lock_sha256=sha256(lock), source_pixel_sha256=raw_pixel_hashes)
    with output.open("x") as handle:
        json.dump(evidence, handle, ensure_ascii=False, indent=2, default=str, allow_nan=False)
        handle.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("role", choices=("legacy", "extra", "blind"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--render", required=True, nargs=2, action="append", metavar=("NAME", "FOLDER"))
    parser.add_argument("--decision-lock", type=Path)
    parser.add_argument("--lpips", action="store_true")
    args = parser.parse_args()
    group = {name: Path(folder).resolve() for name, folder in args.render}
    if len(group) != len(args.render):
        parser.error("Render labels must be unique")
    score(args.audit.resolve(), args.role, group, args.output, args.decision_lock, args.lpips)
