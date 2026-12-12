"""Reopen the Phase X TUM originals, models, shared USD, images and wheel-run references on CPU."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.phase10.audit.reopen_assets import compare_usd, scene_manifest
from scripts.phase10.film.geometry import camera_from_hydra

ARMS = ("M-GS-old", "M-GS-new", "M-RGB")
MOVIES = dict(zip(ARMS, ("tum_patrol_gs_old.mp4", "tum_patrol_gs_new.mp4", "tum_patrol_best_native.mp4")))


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def digest(path, expected=None):
    with path.open("rb") as handle:
        result = hashlib.file_digest(handle, "sha256").hexdigest()
    if expected is not None and result != expected:
        raise ValueError(f"SHA-256 differs for {path}")
    return result


def identify(path, root, expected=None):
    return dict(path=str(path.relative_to(root)), bytes=path.stat().st_size, sha256=digest(path, expected))


def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def read_image(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(-10 * np.log10(max(mse, 1e-12)))


def run(work, run_dir, ffmpeg):
    repo = Path(__file__).resolve().parents[2]
    protocol = read(repo / "study/phase11/protocol.json")
    if run_dir != (work / protocol["run"]).resolve():
        raise ValueError("Output must be the isolated protocol run")
    old = work / Path(protocol["sources"]["split"]["path"]).parents[1]
    out = run_dir / "baseline"
    print(f"read-only inputs={old}, {work}, {repo}; outputs={out}, {repo/'study/phase11/baseline.json'}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    split = read(old / "audit/split.json")
    # Interpret archived absolute locators under the caller-supplied work root.
    archive_work = Path(split["historical_survey"]).parents[2]

    def relocated(path):
        return work / Path(path).relative_to(archive_work)

    for entry in protocol["sources"].values():
        path = (repo if entry["path"].startswith(("study/", "scripts/")) else work) / entry["path"]
        digest(path, entry["sha256"])
    survey = relocated(split["historical_survey"])
    raw = relocated(split["dataset_root"])
    extra = relocated(split["extra_survey"])
    models = read(repo / "study/phase10/evidence/decision_lock.json")["models"]
    data = protocol["data"]
    print(f"survey={survey}, raw={raw}, extra={extra}, locked models={models.keys()}", flush=True)
    inputs = {name: identify(survey / name, work, h) for name, h in data["survey_sha256"].items()}
    inputs["archive"] = identify(survey.parent / "room_from_validated_ranges.tgz", work, data["archive_sha256"])
    for name in ("legacy.csv", "extra.csv", "train.csv"):
        inputs[name] = identify(old / "audit" / name, work, split["frozen_output_sha256"][name])
    training_receipt = old / "training/input_cache/receipt.json"
    train_raw = read(training_receipt)["raw_inputs_sha256"]
    raw_ledger = []
    for role in ("train", "legacy", "extra"):
        for row in rows(old / "audit" / f"{role}.csv"):
            hashes = {}
            for kind in ("rgb", "depth"):
                hashes[kind + "_sha256"] = digest(raw / row[kind], (train_raw[row["frame_id"]][kind]
                                                                    if role == "train" else None))
            raw_ledger.append(dict(role=role, frame=row["frame_id"], rgb=row["rgb"], depth=row["depth"], **hashes))
    with (out / "input_files.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=raw_ledger[0]); writer.writeheader(); writer.writerows(raw_ledger)
    if len(train_raw) != 362 or len(raw_ledger) != 544 or len({r["rgb"] for r in raw_ledger}) != 544:
        raise ValueError("Unexpected number of distinct appearance observations")
    inputs["all_544_rgbd"] = identify(out / "input_files.csv", work)
    inputs["train_cache_receipt"] = identify(training_receipt, work)
    with np.load(survey / "survey.npz") as z:
        inputs.update(K=z["K"].tolist(), world_from_mocap=z["T_world_from_mocap"].tolist())
    inputs["gravity_registration"] = read(survey / "survey.json")["metric_registration_gate"]

    model_ids = {}
    for name, locked in models.items():
        asset = relocated(locked["asset"])
        ident = identify(asset, work, locked["sha256"])
        report = scene_manifest(asset.parent / "scene.json", survey / "survey.npz", None)
        write(out / f"{name}_ply.json", report)
        model_ids[name] = dict(model=ident, full_gaussian=report["full_gaussian"], camera_n=report["cameras"],
                              scene=identify(asset.parent / "scene.json", work),
                              current_reopen=identify(out / f"{name}_ply.json", work))
    h2 = old / "training/H2-seed42"
    h2_renders = h2 / "dev_050000"
    r0_renders = old / "training/references/R0"
    full_ply_renders = old / "training/verification/050000/ply_dev"
    hr = read(h2_renders / "render_receipt.json")
    model_ids["H2-50k"]["checkpoint"] = identify(relocated(hr["model"]), work, hr["checkpoint_sha256"])
    expected_cameras = {"legacy": digest(survey / "survey.npz"), "extra": digest(extra / "survey.npz")}
    for name, folder in (("H2-50k", h2_renders), ("R0", r0_renders), ("H2_ply", full_ply_renders)):
        receipt = read(folder / "render_receipt.json")
        if (hr["K_opencv"] != receipt["K_opencv"] or receipt["camera_sha256"] != expected_cameras
                or receipt["sh_degree"] != 3 or receipt["small"]):
            raise ValueError(f"Direct camera or SH mismatch in {name}")
        if any(len(receipt["frames"][s]) != 91 for s in ("extra", "legacy")):
            raise ValueError("Unexpected direct evaluation population")
        if name in ("R0","H2_ply"):
            key = "H2-50k" if name == "H2_ply" else "R0"
            if receipt["reopened_sha256"]["gaussians.ply"] != model_ids[key]["model"]["sha256"]:
                raise ValueError("Render receipt is for another PLY")

    film = old / "film/formal"
    display = old / "display"
    layout = display / "atlas_final/layout.npz"
    li = read(display / "atlas_final/layout.json")
    if ([r["slot"] for r in li["selected"]] != list(range(102))
            or not {r["frame"] for r in li["selected"]} <= set(map(int, train_raw))):
        raise ValueError("Atlas sources include an unexpected frame")
    geometry = {"layout": identify(layout, work, li["layout_sha256"]), "faces": li["faces"],
                "source_frame_ids": [r["frame"] for r in li["selected"]],
                "mesh": identify(survey / "registered_rgbd_tsdf.ply", work, li["mesh_sha256"])}
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        report_path = Path(scratch) / "usd.json"
        compare_usd([display / arm / "scene.usda" for arm in ARMS], layout,
                    survey / "registered_rgbd_tsdf.ply", report_path)
        report_path.replace(out / "composed_usd.json")
    geometry["usd_comparison"] = identify(out / "composed_usd.json", work)
    stages = read(out / "composed_usd.json")["stages"]
    dev_plan = read(film / "dev_plan.json")
    matched = {r["camera"]: r for r in rows(repo / "study/phase10/evidence/matched_cameras.csv")}
    if set(matched) != set(protocol["data"]["native_dev_labels"]):
        raise ValueError("Native evaluation population changed")
    # Recompute PSNR directly from archived float images/raw RGB in representative views.
    direct_rows = []
    for frame in dev_plan["frames"]:
        label = frame["label"]
        if label not in protocol["diagnostic"]["default_views"]:
            continue
        with np.load(old / "training/dev_cache" / frame["split"] / f"{frame['frame']:03d}.npz") as cache:
            gt = read_image(raw / frame["rgb"])
            np.testing.assert_array_equal(cache["rgb"], gt)
        record = {"label": label, "raw_sha256": digest(raw/frame["rgb"])}
        for key, folder in (("R0", r0_renders), ("H2", h2_renders), ("H2_ply", full_ply_renders)):
            path = folder / frame["split"] / f"{frame['frame']:03d}.npz"
            with np.load(path) as im:
                prediction = im["rgb"]
            record[key] = dict(sha256=digest(path), psnr_db=psnr(prediction, gt.astype("f4") / 255))
            if key != "H2_ply" and abs(record[key]["psnr_db"] - float(matched[label][key + "_psnr_db"])) > 1e-4:
                raise ValueError(f"Direct score differs at {label}/{key}")
            if key == "H2":
                checkpoint_prediction = prediction
            if key == "H2_ply":
                record["checkpoint_ply_rgb_rmse"] = float(np.mean((prediction - checkpoint_prediction)**2)**.5)
        direct_rows.append(record)

    render_common = None
    arm_results = {}
    per_view = []
    media_archive = read(repo / "study/phase10/evidence/delivery.json")
    media_manifest = {r["path"]: r["sha256"] for r in media_archive["artifacts"]}
    ticks_ref = None
    pose_ref = None
    for arm in ARMS:
        stage = display / arm
        take = film / "takes" / arm
        stage_ids = read(stage / "package_receipt.json")["sha256"]
        for filename, checksum in stage_ids.items():
            digest(stage / filename, checksum)
        physics = read(take / "physics_validation.json")
        if physics["stage_assets_sha256"] != stage_ids or not all(physics["criteria"].values()):
            raise ValueError(f"Inconsistent stage or historical physics receipt for {arm}")
        appearance = stage_ids["appearance.png"]
        if arm != "M-RGB":
            plate = read(display / f"{arm}.json")
            source = "R0" if arm == "M-GS-old" else "H2-50k"
            if (plate["model_sha256"] != model_ids[source]["model"]["sha256"] or
                    plate["atlas_sha256"] != appearance or [f["frame"] for f in plate["sources"]] != geometry["source_frame_ids"]):
                raise ValueError(f"Model/source/texture lineage differs in {arm}")
        else:
            digest(display / "atlas_final/rgb.png", appearance)
            source = "registered training photographs"
        receipt = read(take / "development_capture.json")
        digest(film / "dev_plan.json", receipt["dev_plan_sha256"])
        if render_common is None:
            render_common = receipt["render_configuration"]
        if render_common != receipt["render_configuration"]:
            raise ValueError("Development render settings differ")
        capture_by_id = {c["label"]:c for c in receipt["frames"]}
        for frame in dev_plan["frames"]:
            label = frame["label"]
            stamp = capture_by_id[label]
            optical, K = camera_from_hydra(stamp["hydra_view_matrix"],stamp["hydra_projection_matrix"],640,480)
            k_delta = float(np.max(abs(K-frame["intrinsic"])))
            pose_delta = float(np.max(abs(optical-frame["pose_camera_to_world_optical"])))
            if k_delta > .001 or pose_delta > .00001 or not stamp["robot_hidden"]:
                raise ValueError(f"Native camera differs at {label}/{arm}")
            photo = read_image(raw/frame["rgb"])
            shot = read_image(take/stamp["file"])
            if shot.shape != (480,640,3) or shot.shape != photo.shape:
                raise ValueError(f"Native grid differs at {label}/{arm}")
            score = psnr(photo / 255., shot / 255.)
            if label in matched and abs(score - float(matched[label][arm+"_psnr_db"])) > 1e-6:
                raise ValueError(f"Native score differs at {label}/{arm}")
            per_view.append(dict(arm=arm,label=label,native_sha256=digest(take/stamp["file"],stamp["sha256"]),
                                 raw_sha256=digest(raw/frame["rgb"]),psnr_db=score,K_max_err_px=k_delta,c2w_max_err=pose_delta))
        capture = read(take / "capture_receipt.json")
        ledger = take / capture["frame_ledger_file"]
        ledger_id = identify(ledger, work, capture["frame_ledger_sha256"])
        timeline = [json.loads(line) for line in ledger.read_text().splitlines()]
        ticks = [r["tick"] for r in timeline]
        if ticks != list(range(0,2405,4)) or capture["frame_count"] != len(ticks):
            raise ValueError(f"Expected the complete 602-frame genuine capture for {arm}")
        for row in timeline:
            r = row["render"]
            digest(take / r["file"], r["sha256"])
        poses = [(r["render"]["hydra_view_matrix"],r["render"]["hydra_projection_matrix"]) for r in timeline]
        if ticks_ref is None:
            ticks_ref, pose_ref = ticks, poses
        if ticks != ticks_ref:
            raise ValueError("Timeline mismatch")
        matrix_delta = float(np.max(np.abs(np.asarray(poses)-np.asarray(pose_ref))))
        if matrix_delta > 1e-6:
            raise ValueError("Movie Hydra cameras differ")
        original = film / "verified" / arm / "media/native_clean.mp4"
        delivered = old / "phase10_delivery/media" / MOVIES[arm]
        movie = identify(delivered, work, media_manifest["media/" + MOVIES[arm]])
        digest(original, movie["sha256"])
        subprocess.run([str(ffmpeg), "-v","error","-xerror","-threads","2","-i",str(delivered),"-map","0:v:0","-f","null","-"],check=True)
        probe = subprocess.check_output([str(ffmpeg.with_name("ffprobe")),"-v","error","-select_streams","v:0","-show_frames","-show_entries",
                    "frame=pts:stream=time_base,width,height,codec_name,pix_fmt,avg_frame_rate,duration","-of","json",str(delivered)])
        metadata = json.loads(probe)
        movie["stream"] = metadata["streams"][0]
        from fractions import Fraction
        movie_pts = [f["pts"] * Fraction(movie["stream"]["time_base"]) for f in metadata["frames"]]
        if movie_pts != [Fraction(t,120) for t in ticks] or [movie["stream"][k] for k in ("width","height")] != [1920,1080]:
            raise ValueError("Delivered movie timing or resolution differ")
        metrics = physics["native_metrics"]
        verified = film / "verified" / arm
        film_config = read(take / "film_config.json")
        digest(film/"camera_plan.json",film_config["camera_plan_sha256"])
        arm_results[arm] = dict(
            stage=identify(stage / "scene.usda",work), texture=identify(stage / "appearance.png",work), source=source,
            composed_physics_prims=stages[str(stage/"scene.usda")]["physics_prims"], package=identify(stage/"package_receipt.json",work),
            native_dev=identify(take/"development_capture.json",work), capture_settings=identify(take/"film_config.json",work),
            frame_ledger=ledger_id, capture=identify(take/"capture_receipt.json",work),
            physics=identify(take/"physics_validation.json",work,capture["physics_validation_sha256"]),
            trajectory=identify(take/capture["trajectory_file"],work,capture["trajectory_sha256"]),
            relative_asset_sha256=stage_ids, recording_renderer=capture["renderer"], isaac_image_id=(take/"isaac_image_id.txt").read_text().strip(),
            measured_motion={k:metrics[k] for k in ("path_length_m","tracking_rmse_m","end_error_m","guard_stops_n","collision_events_n","min_map_swept_clearance_m")},
            native_full_image_history=read(film/"native_metrics/appearance.json")["arms"][arm]["known_dev_full"],
            all_frame_hashes_verified=len(ticks), same_tick_hydra_matrix_max_abs_difference=matrix_delta,
            encoding_receipt=identify(verified/"media/media_receipt.json",work), full_decode_pts_verified=len(movie_pts), movie=movie)
    write(out/"representative_direct.json",direct_rows)
    write(out/"native_development.json",per_view)
    history = read(repo / "study/phase10/evidence/visual_gate.json")
    current = {"schema":1,"baseline_commit":protocol["baseline_commit"],"work_root":str(work),"run":protocol["run"],
               "readback_script":"scripts/phase11/baseline.py","protocol_sha256":digest(repo/"study/phase11/protocol.json"),
               "input":inputs,"models":model_ids,"surface":geometry,"native_arms":arm_results,
               "dev_camera_plan":identify(film/"dev_plan.json",work),"film_camera_plan":identify(film/"camera_plan.json",work),
               "native_dev_render_settings":render_common,"historical_model_182":history["equal_weight_joint"],
               "model_training_config":identify(repo/"study/phase10/evidence/training_config.json",repo),
               "native_hydra_pose_to_tum_max_abs":max(r["c2w_max_err"] for r in per_view),
               "native_hydra_intrinsics_max_abs_px":max(r["K_max_err_px"] for r in per_view),
               "development_readback":identify(out/"native_development.json",work),
               "direct_readback":identify(out/"representative_direct.json",work),
               "findings":"Reopened originals, complete SH3 PLY fields and all three USD stages. Recomputed six direct-view PSNR pairs and native whole-image PSNR at all 3 training + 20 development cameras. Verified 602 lossless-frame hashes and all MP4 PTS for each arm. Historical LPIPS, motion scalars and population-wide model metrics are linked or transcribed, not rerendered in this baseline restoration."}
    write(out/"baseline.json",current)
    (repo/"study/phase11/baseline.json").write_bytes((out/"baseline.json").read_bytes())
    print(f"verified {len(per_view)} native checks, {len(direct_rows)} direct witnesses, 3 x 602 lossless frames and encoded PTS",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--ffmpeg",type=Path,required=True)
    args = parser.parse_args()
    run(args.work.resolve(),args.run.resolve(),args.ffmpeg.resolve())
