"""S20 Omega 1B-512. Frozen 80 training inputs, official forward, window fit and OFF SH3."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter, minimum_filter
import torch

from omega_round2_access import OUT, REPO, WORK
from recon.depth.backends import plan_windows
from recon.geometry.transforms import resize_K
from recon_core import fusion, scale
from recon_core.ply import write_ply
from s20_coverage_geometry import verify_split
from s20_prepare import checked, identity, read_json, write_json

BASE = WORK / "s20/20261128_coverage"
RUN = OUT / "run"
NATIVE = REPO / "third_party/vggt-omega"
DEV_IDS = [955, 956, 957, 958, 1049, 1050, 1051, 1052]
SIZE = 512
sys.path.insert(0, str(NATIVE))
import reconstruct_omega as omega


def save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def save_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, content)


def prepare():
    audit = verify_split(BASE)
    views = read_json(BASE / "input/views.json")
    selection = read_json(BASE / "input/selection.json")
    selected = {r["name"]: r for r in selection["frames"]}
    keep = ("id", "name", "split", "image", "mask", "c2w", "K", "width", "height", "record_ns")
    train, evaluation = [], []
    for src in views:
        view = {k: src[k] for k in keep}
        record = selected[view["name"]]
        if src["split"] == "test":
            evaluation.append({**view, "source_rgb": record["rgb"], "source_mask": record["mask"]})
            continue
        if src["split"] != "train" or src["width"] != 1024 or src["height"] != 1024:
            raise ValueError("Expected square 1024px frozen training RGB")
        rgb, mask = checked(record["rgb"]), checked(record["mask"])
        if rgb["path"] != src["image"] or mask["path"] != src["mask"]:
            raise ValueError("Selection and actual image paths differ")
        tensor = omega.load_and_preprocess_images(
            [rgb["path"]], mode="max_size", image_resolution=SIZE
        )[0]
        if tuple(tensor.shape) != (3, SIZE, SIZE):
            raise ValueError("Unexpected Omega preprocessing grid")
        pixels = torch.round(tensor.permute(1, 2, 0) * 255).byte().numpy()
        with Image.open(mask["path"]) as source:
            domain = (
                np.asarray(source.convert("L").resize((SIZE, SIZE), Image.Resampling.NEAREST)) > 0
            )
        path = OUT / "input/preprocessed" / f"{view['id']}.npz"
        save_npz(path, rgb=pixels, domain=domain)
        train.append(
            {
                **view,
                "source_rgb": rgb,
                "source_mask": mask,
                "model_input": identity(path),
                "domain_pixels": int(domain.sum()),
                "K_model": resize_K(np.asarray(src["K"]), SIZE, SIZE, 1024, 1024).tolist(),
            }
        )
    ids = [r["id"] for r in train]
    if (
        len(ids) != 80
        or ids != sorted(set(ids))
        or [r["id"] for r in evaluation] != DEV_IDS
        or set(ids) & set(DEV_IDS)
    ):
        raise ValueError("Frozen S20 split changed")
    windows = plan_windows(ids, first=24, new=16, overlap=8)
    if [i for w in windows for i in w["new"]] != ids:
        raise ValueError("Training frames need exactly one depth owner")
    working = read_json(BASE / "input/depth_alignment.json")
    scene_to_work = working["working_units_per_scene_unit"]
    origin = working["working_origin_scene_unit"]
    positions = {v["id"]: np.asarray(v["c2w"])[:3, 3] for v in train}
    extents = []
    for window in windows:
        pts = np.asarray([positions[i] for i in window["idx"]])
        extents.append(float(np.linalg.norm(pts - pts.mean(0), axis=1).max() * scene_to_work))
    plan = {
        "resolution": [SIZE, SIZE],
        "source_view_manifest": identity(BASE / "input/views.json"),
        "split_evidence": audit,
        "coordinate_unit": "historical SfM scene_unit; no metric or gravity authority",
        "revisit": False,
        "working_units_per_scene_unit": scene_to_work,
        "working_origin_scene_unit": origin,
        "camera": "fixed OpenCV c2w; integer pixel centers; K_model=(K_index+half-pixel resize offsets); no crop for square S20",
        "model_input": "repository Omega max_size bicubic; RGB8 storage gives the same float32 /255 tensor",
        "mask": "nearest to the same pixel-center grid; used after network prediction",
        "smoke_ids": [windows[0]["idx"][i] for i in np.linspace(0, 23, 8, dtype=int)],
        "windows": windows,
        "prior_extent_working_units": extents,
        "prior_extent_threshold_working_units": scale.MIN_EXTENT_M,
        "training": train,
    }
    save_json(OUT / "input/train.json", plan)
    save_json(
        OUT / "input/evaluation.json",
        {"views": evaluation, "usage": "fixed development evaluation after export only"},
    )
    print(
        "Prepared 80 train-only Omega tensors, 8 fixed evaluation records and 5 windows.",
        flush=True,
    )


def load_prepared(view):
    with np.load(checked(view["model_input"])["path"], allow_pickle=False) as z:
        return z["rgb"], z["domain"]


def forward_batch(train, ids):
    pixels = np.stack([load_prepared(train[i])[0] for i in ids])
    return torch.from_numpy(pixels).permute(0, 3, 1, 2).float().div_(255.0)


def validate_prediction(pred, ids):
    n = len(ids)
    shapes = {
        "depth": (n, SIZE, SIZE, 1),
        "depth_conf": (n, SIZE, SIZE),
        "extrinsic": (n, 3, 4),
        "intrinsic": (n, 3, 3),
    }
    for key, shape in shapes.items():
        if pred[key].shape != shape or not np.isfinite(pred[key]).all():
            raise ValueError(f"Invalid Omega {key} values or shape {pred[key].shape}")
    E = pred["extrinsic"][:, :, :3].astype(np.float64)
    if not np.allclose(E @ E.transpose(0, 2, 1), np.eye(3), atol=2e-3) or not np.allclose(
        np.linalg.det(E), 1, atol=2e-3
    ):
        raise ValueError("Omega extrinsics have invalid rotations")
    if not np.array_equal(pred["frame_ids"], ids) or np.any(
        pred["intrinsic"][:, [0, 1], [0, 1]] <= 0
    ):
        raise ValueError("Invalid intrinsic or mismatched Omega frame order")


def infer():
    plan = read_json(OUT / "input/train.json")
    train = {v["id"]: v for v in plan["training"]}
    weights = read_json(OUT / "weights.json")
    path = Path(weights["path"]).resolve(strict=True)
    frozen = {
        "checkpoint_sha256": weights["sha256"],
        "train_plan": identity(OUT / "input/train.json")["sha256"],
        "engine_files": {
            str(p.relative_to(REPO)): identity(p)["sha256"]
            for p in (
                Path(__file__),
                NATIVE / "reconstruct_omega.py",
                *sorted((NATIVE / "vggt_omega").rglob("*.py")),
            )
        },
    }
    model = None
    for label, ids in [("smoke", plan["smoke_ids"])] + [
        (w["id"], w["idx"]) for w in plan["windows"]
    ]:
        folder = RUN / "predictions" / label
        dst = folder / "prediction.npz"
        metadata = folder / "record.json"
        contract = {**frozen, "frame_ids": ids}
        if dst.exists() and metadata.exists() and read_json(metadata)["contract"] == contract:
            checked(read_json(metadata)["prediction"])
            continue
        print("GPU free / total bytes before", label, torch.cuda.mem_get_info(), flush=True)
        if model is None:
            model = omega.load_model(
                str(path), "cuda", expected_sha256=weights["sha256"], aggregator_frame_chunk_size=10
            )
        images = forward_batch(train, ids)
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        pred = omega.run_inference(model, images, "cuda")
        pred["frame_ids"] = np.asarray(ids)
        validate_prediction(pred, ids)
        stats = []
        for k, i in enumerate(ids):
            domain = load_prepared(train[i])[1]
            depth = pred["depth"][k, :, :, 0][domain]
            conf = pred["depth_conf"][k][domain]
            if not np.any(depth > 0) or not np.any(conf > np.median(conf)):
                raise ValueError(f"No positive depth or meaningful above-median confidence on {i}")
            stats.append(
                {
                    "id": i,
                    "domain_pixels": int(domain.sum()),
                    "positive_pixels": int((depth > 0).sum()),
                    "depth_p10_p50_p90": np.percentile(depth, [10, 50, 90]).tolist(),
                    "conf_p10_p50_p90": np.percentile(conf, [10, 50, 90]).tolist(),
                }
            )
        save_npz(dst, **pred)
        save_json(
            metadata,
            {
                "contract": contract,
                "prediction": identity(dst),
                "frames": stats,
                "wall_s": time.monotonic() - start,
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            },
        )
        del images, pred


def usable(depth, conf, domain):
    positive = domain & (depth > 0) & np.isfinite(depth) & np.isfinite(conf)
    if not positive.any():
        return positive
    cutoff = np.median(conf[positive])
    extent = maximum_filter(depth, 3) - minimum_filter(depth, 3)
    return minimum_filter(positive, size=3) & (conf > cutoff) & (extent <= fusion.EDGE_REL * depth)


def geometry():
    plan = read_json(OUT / "input/train.json")
    train = plan["training"]
    by_id = {v["id"]: v for v in train}
    ids = np.array(list(by_id))
    poses = np.array([v["c2w"] for v in train])
    K = np.array([v["K_model"] for v in train])
    factor = plan["working_units_per_scene_unit"]
    origin = np.array(plan["working_origin_scene_unit"])
    poses[:, :3, 3] = (poses[:, :3, 3] - origin) * factor
    domains = {i: load_prepared(v)[1] for i, v in by_id.items()}
    windows = []
    priors = {}
    links = []
    edges = []
    for w in plan["windows"]:
        record = read_json(RUN / "predictions" / w["id"] / "record.json")
        if (
            record["contract"]["train_plan"] != identity(OUT / "input/train.json")["sha256"]
            or record["contract"]["checkpoint_sha256"] != read_json(OUT / "weights.json")["sha256"]
        ):
            raise ValueError("Cached prediction belongs to another input or checkpoint")
        with np.load(checked(record["prediction"])["path"], allow_pickle=False) as z:
            pred = {k: z[k] for k in z.files}
        validate_prediction(pred, w["idx"])
        E = pred["extrinsic"].astype(np.float64)
        R = E[:, :, :3].transpose(0, 2, 1)
        ref = poses[np.searchsorted(ids, w["idx"])]
        centers = -np.einsum("nij,nj->ni", R, E[:, :, 3])
        priors[w["id"]] = scale.trajectory_prior(centers, R, ref[:, :3, 3], ref[:, :3, :3])
        windows.append({**w, "d": pred["depth"][..., 0], "c": pred["depth_conf"]})
    for a, b in zip(windows, windows[1:]):
        rows = []
        ratios = []
        for i in sorted(set(a["idx"]) & set(b["idx"])):
            ia, ib = a["idx"].index(i), b["idx"].index(i)
            domain = domains[i]
            da, ca = a["d"][ia][domain], a["c"][ia][domain]
            db, cb = b["d"][ib][domain], b["c"][ib][domain]
            ratio = scale.frame_depth_ratio(da, ca, db, cb)
            if ratio is not None:
                ratios.append(float(ratio))
            rows.append(
                {
                    "id": i,
                    "ratio": float(ratio) if ratio is not None else None,
                    "joint_reliable_pixels": int(
                        ((ca > np.median(ca)) & (cb > np.median(cb)) & (da > 0) & (db > 0)).sum()
                    ),
                }
            )
        if len(ratios) < scale.MIN_SHARED_FRAMES:
            raise ValueError(f"Too few supported shared frames {a['id']} to {b['id']}")
        r = float(np.median(ratios))
        links.append((a["id"], b["id"], r))
        edges.append({"a": a["id"], "b": b["id"], "ratio": r, "frames": rows})
    window_ids = [w["id"] for w in windows]
    prefix_solutions = []
    for count in range(1, len(window_ids) + 1):
        active = window_ids[:count]
        scales, constrained, diag = scale.solve_window_scales(active, priors, links[: count - 1])
        prefix_solutions.append(
            {
                "through": active[-1],
                "constrained": sorted(constrained),
                "scene_units_per_local": {k: v / factor for k, v in scales.items()},
            }
        )
    if len(constrained) != len(windows) or not np.isfinite(list(scales.values())).all():
        raise ValueError("Omega window scales are not fully constrained by the SfM trajectory")
    for e in edges:
        e["solved_minus_observed_log_ratio"] = float(
            np.log(scales[e["b"]] / (scales[e["a"]] * e["ratio"]))
        )
    for v in diag.values():
        for key in ("trajectory_extent_m", "trajectory_residual_rms_m"):
            x = v.pop(key)
            v[key[:-2] + "_scene_unit"] = x / factor if x is not None and np.isfinite(x) else None
        v["scale_scene_per_local"] = v["scale"] / factor
    save_json(
        RUN / "geometry/scales.json",
        {
            "working_units_per_scene_unit": factor,
            "metric_scale": "unknown",
            "windows": diag,
            "shared_edges": edges,
            "prefix_solutions": prefix_solutions,
        },
    )
    depths = []
    masks = []
    rgb = []
    frames = []
    for w in windows:
        for i in w["new"]:
            k = w["idx"].index(i)
            depth = w["d"][k] * np.float32(scales[w["id"]])
            good = usable(depth, w["c"][k], domains[i])
            near, far = fusion.DEPTH_RANGE_M
            good &= (depth > near) & (depth < far)
            # Absent measurements must not vote as a neighbor in the multiview support test.
            depths.append(np.where(good, depth, 0))
            masks.append(good)
            rgb.append(load_prepared(by_id[i])[0])
            frames.append(
                {
                    "id": i,
                    "window": w["id"],
                    "valid_pixels": int(good.sum()),
                    "domain_pixels": int(domains[i].sum()),
                }
            )
    depths, masks = np.stack(depths), np.stack(masks)
    neighbors = fusion.partners(poses)
    points = []
    colors = []
    for j, frame in enumerate(frames):
        xyz, keep = fusion.frame_points(j, poses, K, depths, masks, neighbors)
        points.append(xyz)
        colors.append(rgb[j][::2, ::2][keep] / 255.0)
        frame["supported_samples"] = int(keep.sum())
        frame["neighbor_ids"] = ids[neighbors[j]].tolist()
    xyz, color, info = fusion.cloud_from_frames(points, colors, 300000)
    xyz = xyz / factor + origin
    if len(xyz) < 4 or not np.isfinite(xyz).all() or not np.isfinite(color).all():
        raise ValueError("Degenerate Omega cloud")
    cloud = RUN / "geometry/off"
    cloud.mkdir(parents=True, exist_ok=True)
    save_npz(cloud / "initial.npz", points=xyz.astype("float32"), colors=color.astype("float32"))
    write_ply(cloud / "cloud.ply", xyz, color, "S20 Omega in historical SfM scene units")
    save_npz(RUN / "depth/owner_prior.npz", ids=ids, depth_scene=depths / factor, good=masks)
    save_json(
        cloud / "report.json",
        {
            "revisit": False,
            "owner_frames": frames,
            "points": len(xyz),
            "base_points": info["points_2cm"],
            "voxel_scene_unit": info["voxel_m"] / factor,
            "initial": identity(cloud / "initial.npz"),
        },
    )


def train_sh3():
    import fit_scene as fit
    from inspect_support import inspect
    from recon.gaussian.train import train as gs_train
    from recon.io.export import export_scene
    import shutil

    plan = read_json(OUT / "input/train.json")
    dev = read_json(OUT / "input/evaluation.json")["views"]
    views = sorted(plan["training"] + dev, key=lambda v: v["id"])
    train_ids = [v["id"] for v in plan["training"]]
    for view in plan["training"]:
        checked(view["source_rgb"])
        checked(view["source_mask"])
    save_json(RUN / "input/views.json", views)
    fixed = read_json(BASE / "train/config.json")
    data, image, domain, geom = fit.inputs(RUN, views, SIZE, "off", 40000, fixed)
    with np.load(RUN / "depth/owner_prior.npz", allow_pickle=False) as prior:
        if not np.array_equal(prior["ids"], train_ids):
            raise ValueError("Depth owner order changed")
        depth, good = prior["depth_scene"], prior["good"]
    id_to_prior = {fid: j for j, fid in enumerate(train_ids)}

    def external(index, w, h):
        if (w, h) != (SIZE, SIZE):
            raise ValueError("Fixed SH3 grid required")
        j = id_to_prior[views[index]["id"]]
        return depth[j], good[j] & domain(index, w, h)

    def train_rgb(fid, w, h):
        if fid not in id_to_prior:
            raise ValueError("Held-out frame requested during training")
        return image(fid, w, h)

    data["external_prior"] = external
    data["depth_source"] = (
        "VGGT-Omega 1B-512 owner camera-z, confidence + mask, trajectory/shared-depth scaled in SfM scene units"
    )
    for name in ("export", "train", "fuse"):
        (RUN / name).mkdir(exist_ok=True)
    shutil.copyfile(geom, RUN / "fuse/initial.npz")
    settings = {
        "steps": 2000,
        "seed": 42,
        "scale_densification": True,
        "depth_lambda": 0.1,
        "aniso_lambda": 0.1,
    }
    contract = {
        "input_sha256": identity(RUN / "input/views.json")["sha256"],
        "geometry_sha256": identity(geom)["sha256"],
        "prior_sha256": identity(RUN / "depth/owner_prior.npz")["sha256"],
        "width": SIZE,
        "steps": 2000,
        "arm": "off",
        "seed_cap": 40000,
        "normalization": identity(BASE / "train/config.json"),
        "checkpoint_sha256": read_json(OUT / "weights.json")["sha256"],
    }
    done = RUN / "train/completed.json"
    checkpoint = RUN / "train/final.pt"
    if done.exists():
        record = read_json(done)
        if record["contract"] != contract:
            raise ValueError("Existing SH3 checkpoint has a different training contract")
        checked(record["checkpoint"])
    else:
        save_json(
            RUN / "train/run_identity.json",
            {**contract, "actual_seeds": len(data["points"]), "resolution": [SIZE, SIZE]},
        )
        gs_train(data, RUN / "train", None, train_rgb, settings)
        save_json(done, {"contract": contract, "checkpoint": identity(checkpoint)})
    config = read_json(RUN / "train/config.json")
    if (
        config["sh_degree"] != 3
        or config["steps"] != 2000
        or config["pose_opt"]
        or config["seed"] != 42
    ):
        raise ValueError("Training protocol changed")
    for view in dev:
        checked(view["source_rgb"])
        checked(view["source_mask"])
    export_scene(
        RUN,
        RUN / "export",
        data,
        name="S20 outdoor1",
        subtitle="VGGT-Omega 1B-512 · 固定相机 · 回访 OFF",
    )
    fit.evaluate(RUN, data, image, domain, views)
    inspect(RUN)


def paired_evaluation():
    from s20_diagnostics import render_points

    dev = read_json(OUT / "input/evaluation.json")["views"]
    reports = {}
    for name, root in [("pgsr", BASE), ("omega", RUN)]:
        summary = read_json(root / "evaluation/summary.json")
        if (
            identity(root / "export/gaussians.ply")["sha256"] != summary["ply_sha256"]
            or not summary["fixed_cameras"]
            or summary["resolution"] != [SIZE, SIZE]
        ):
            raise ValueError("Published SH3 or evaluation configuration mismatch")
        with (root / "evaluation/per_view.csv").open() as f:
            metrics = {int(r["id"]): r for r in csv.DictReader(f)}
        opacity = {
            v["id"]: v
            for v in read_json(root / "evaluation/support.json")["views"]
            if v["split"] == "test"
        }
        if sorted(metrics) != DEV_IDS or sorted(opacity) != DEV_IDS:
            raise ValueError("Eight identical development view IDs required")
        reports[name] = (metrics, opacity)
    old = {v["id"]: v for v in read_json(BASE / "geometry/coverage/report.json")["views"]}
    with np.load(RUN / "geometry/off/initial.npz", allow_pickle=False) as f:
        xyz, rgb = f["points"], f["colors"]
    results = []
    for v in dev:
        fid = v["id"]
        K = np.asarray(v["K"])
        K[:2] /= 2
        with Image.open(v["mask"]) as im:
            mask = np.asarray(im.convert("L"))[::2, ::2] != 0
        z, _ = render_points(xyz, rgb, np.asarray(v["c2w"]), K, mask.shape)
        if int(mask.sum()) != old[fid]["image_domain_pixels"]:
            raise ValueError("Geometry comparison mask differs")
        row = {"id": fid, "valid_pixels": int(mask.sum())}
        for name, (ms, al) in reports.items():
            m = ms[fid]
            alpha = al[fid]
            if (
                int(m["valid_pixels"]) != row["valid_pixels"]
                or alpha["valid_pixels"] != row["valid_pixels"]
            ):
                raise ValueError("SH3 comparison mask differs")
            row[name] = {
                "psnr": float(m["psnr"]),
                "ssim": float(m["ssim"]),
                "alpha_gt_0_5": alpha["alpha_above_half"],
            }
        row["pgsr"]["point_coverage"] = old[fid]["runs"]["coverage"]["off"]["hit_fraction"]
        row["omega"]["point_coverage"] = float(np.isfinite(z)[mask].mean())
        row["omega_minus_pgsr"] = {
            key: row["omega"][key] - row["pgsr"][key] for key in row["omega"]
        }
        results.append(row)
    averages = {
        k: {m: float(np.mean([r[k][m] for r in results])) for m in results[0][k]}
        for k in ("pgsr", "omega", "omega_minus_pgsr")
    }
    save_json(
        RUN / "evaluation/paired.json",
        {
            "views": results,
            "eight_view_arithmetic_mean": averages,
            "reference": str(BASE),
            "locked_test_access": False,
            "units": "SfM scene units; independent metric geometry unknown",
        },
    )


def preflight():
    from recon.gaussian.schedule import schedule
    from recon.gaussian.train import train
    from fit_scene import evaluate, inputs
    from s20_diagnostics import render_points
    from inspect_support import inspect
    from recon.io.export import export_scene
    from s20_diagnostics import publish_sheet
    import gsplat

    plan = read_json(OUT / "input/train.json")
    dev = read_json(OUT / "input/evaluation.json")["views"]
    train_rows = plan["training"]
    checked(plan["source_view_manifest"])
    original = read_json(BASE / "input/views.json")
    frozen = {r["id"]: r for r in original}
    if [v["id"] for v in dev] != DEV_IDS or [v["id"] for v in train_rows] != [
        r["id"] for r in original if r["split"] == "train"
    ]:
        raise ValueError("Omega input IDs differ from the frozen train/development assignments")
    if plan["windows"] != plan_windows([v["id"] for v in train_rows], first=24, new=16, overlap=8):
        raise ValueError("Chronological window ownership changed")
    for v in train_rows + dev:
        if any(
            v[k] != frozen[v["id"]][k]
            for k in ("id", "name", "split", "image", "mask", "width", "height", "c2w", "K")
        ):
            raise ValueError("Frozen camera or RGB/mask path changed")
    exact = 0
    support = []
    smoke = []
    for v in train_rows:
        checked(v["source_rgb"])
        checked(v["source_mask"])
        pixels, domain = load_prepared(v)
        ref = omega.load_and_preprocess_images(
            [v["image"]], mode="max_size", image_resolution=SIZE
        )[0]
        roundtrip = torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255)
        if not torch.equal(ref, roundtrip):
            raise ValueError("Prepared tensor differs from Fly2Twin Omega input")
        exact += 1
        source = np.asarray(v["K"])
        native = np.asarray(v["K_model"])
        ray = np.array([0.125, -0.082, 1])
        np.testing.assert_allclose(
            native @ ray, (source @ ray) * [0.5, 0.5, 1] + [-0.25, -0.25, 0], rtol=0, atol=1e-9
        )
        # A scalar analytic depth is used only to exercise the mask predicate.
        d = np.ones(domain.shape, dtype=np.float32)
        c = np.indices(domain.shape)[0]
        m = usable(d, c, domain)
        if np.any(m & ~domain) or not m.any():
            raise ValueError("Depth mask admits outside-domain pixels or is empty")
        support.append(int(domain.sum()))
        if v["id"] in plan["smoke_ids"]:
            overlay = pixels.copy()
            overlay[domain ^ minimum_filter(domain, size=7)] = (29, 219, 155)
            smoke.append(
                (
                    f"Train {v['id']} | RGB + domain",
                    Image.fromarray(overlay).resize((230, 230), Image.Resampling.LANCZOS),
                )
            )
    if len(dev) != 8 or set(plan["smoke_ids"]) - set(v["id"] for v in train_rows):
        raise ValueError("Smoke split changed")
    publish_sheet(OUT / "smoke_inputs.jpg", [smoke[:4], smoke[4:]])
    by_id = {v["id"]: v for v in train_rows}
    actual_batches = {}
    for label, ids in [("smoke", plan["smoke_ids"])] + [
        (w["id"], w["idx"]) for w in plan["windows"]
    ]:
        batch = forward_batch(by_id, ids)
        if list(batch.shape) != [len(ids), 3, SIZE, SIZE]:
            raise ValueError("Prepared forward batch is on the wrong grid")
        actual_batches[label] = {
            "shape": list(batch.shape),
            "sha256_float32_nchw": hashlib.sha256(batch.contiguous().numpy()).hexdigest(),
        }
    schedule_params = schedule(80, 2000)
    with torch.device("meta"):
        model = omega.VGGTOmega().eval()
    report = {
        "actual_model_forward": False,
        "checkpoint_read": False,
        "source_preprocessed_tensor_bitwise_equal": exact,
        "source_frame_count": len(train_rows),
        "development_records_only": len(dev),
        "domain_pixels_min_max": [min(support), max(support)],
        "tensor_shape": [3, SIZE, SIZE],
        "smoke_tensor_shape": [len(plan["smoke_ids"]), 3, SIZE, SIZE],
        "materialized_forward_batches": actual_batches,
        "windows": [
            {
                "id": w["id"],
                "members": len(w["idx"]),
                "new": len(w["new"]),
                "context": len(w["idx"]) - len(w["new"]),
            }
            for w in plan["windows"]
        ],
        "camera_projection_checks": len(train_rows),
        "analytic_source_mask_checks": len(support),
        "native_meta_model_parameters": sum(p.numel() for p in model.parameters()),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gsplat": gsplat.__version__,
        "training_schedule": schedule_params,
        "imported_integration_functions": [
            f.__module__ + "." + f.__name__
            for f in (inputs, train, evaluate, export_scene, inspect, render_points)
        ],
        "source_files": {
            str(p.relative_to(REPO)): identity(p)["sha256"]
            for p in [
                Path(__file__),
                Path(__file__).with_name("omega_round2_access.py"),
                Path(__file__).with_name("omega_round2_verify.py"),
                Path(__file__).with_name("omega_round2_run.sh"),
                NATIVE / "reconstruct_omega.py",
                NATIVE / "vggt_omega/utils/load_fn.py",
            ]
        },
    }
    save_json(OUT / "preflight.json", report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in [
                    "source_preprocessed_tensor_bitwise_equal",
                    "windows",
                    "native_meta_model_parameters",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {
        "prepare": prepare,
        "preflight": preflight,
        "infer": infer,
        "geometry": geometry,
        "train": train_sh3,
        "compare": paired_evaluation,
    }
    parser.add_argument("stage", choices=stages)
    args = parser.parse_args()
    torch.set_num_threads(2)
    stages[args.stage]()
