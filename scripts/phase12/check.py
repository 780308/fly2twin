"""Reopen and verify one completed Phase XII run against its actual inputs and takes."""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from scripts.phase10.display.layout import tile
from scripts.phase10.film.geometry import camera_from_hydra

from .appearance import open_layout, open_survey, read_rgb, run_readback
from .appearance_sources import open_sources
from .check_model import check_export, check_navigation, csv_rows, relative_file, require, verify_hash
from .check_motion import SIZE, check_pair, check_take, load_motion, match_takes
from .delivery_witness import film_frame, visible_face
from .runtime import fingerprint, read, sha, write

BASELINE = ("C0_RGB", "C0_H2")
SOURCES = ("RGB", "H2")


def check_sources(run, raw, model):
    survey = open_survey(run, raw)
    layout = open_layout(run, survey)
    sources = open_sources(run, layout)
    require(sources["model_sha256"] == model["ply_sha256"] and sources["scene_sha256"] == model["scene_sha256"]
            and sources["model_identity_sha256"] == model["identity_sha256"] and
            sources["gaussians"] == model["gaussians"] and sources["iteration"] == 50_000 and
            sources["sh_degree"] == 3 and sources["rasterize_mode"] == "classic" and
            len(sources["records"]) == 102 and sources["resolution"] == [640, 480],
            "H2 texture sources do not come from the verified new complete model")
    np.testing.assert_array_equal(sources["K_opencv"], survey.K)
    for row in sources["records"]:
        index = row["frame"]
        require(index in survey.train_set and row["tile_xywh"] == list(tile(row["slot"])),
                f"Texture source is outside the frozen training cameras: {index}")
        for kind in ("rgb", "depth"):
            image = row["raw_inputs"][kind]
            require(image["file"] == survey.rows[index][kind], f"Texture source camera {index} changed its raw {kind}")
            verify_hash(relative_file(raw, image["file"]), image["sha256"])
        np.testing.assert_array_equal(row["rgb_c2w_m"], survey.rgb_poses[index])
        np.testing.assert_array_equal(row["depth_c2w_m"], survey.depth_poses[index])
    return survey, sources


def check_appearance(run, variant, sources, navigation):
    report = run_readback(run, variant)
    require(report["status"] == "PASS" and report["conversion"] == variant and
            report["geom_sha256"] == navigation["survey_surface_sha256"] and
            report["observed_free_map_sha256"] == navigation["observed_map_sha256"] and
            report["H2_gaussian_ply_sha256"] == sources["model_sha256"] and
            report["layout_sha256"] == sources["layout_sha256"], f"Reopened composition changed for {variant}")
    reopened = {}
    for name in SOURCES:
        arm = report["arms"][name]
        scene = relative_file(run, arm["scene"])
        texture = relative_file(scene.parent, arm["texture"]["path"])
        reopened[name] = {"scene": arm["scene"], "scene_sha256": verify_hash(scene, arm["scene_sha256"]),
                          "material": arm["material"], "atlas_sha256": verify_hash(texture, arm["texture"]["sha256"]),
                          "triangles": arm["triangles"], "physics_prims": arm["physics_prims"]}
    require(reopened["RGB"]["atlas_sha256"] != reopened["H2"]["atlas_sha256"],
            f"Photo and full Gaussian texture are identical in {variant}")
    return {"arms": reopened, "source_cameras": 102, "fusion_texels": report["fusion_texels"],
            "geometry_sha256": report["geom_sha256"], "collision_sha256": report["collision_layer_sha256"],
            "layout_sha256": report["layout_sha256"], "manifest_sha256": sha(run / variant / "manifest.json")}


def check_native_scores(run, raw, variant):
    folder = run / f"score_{variant}"
    values = read(folder / "appearance.json")
    plan_file = run / "cameras/dev_plan.json"
    plan = read(plan_file)
    known = {frame["label"]: frame for frame in plan["frames"] if frame["split"] in ("legacy", "extra")}
    roster = {"C0_RGB", "C0_H2"} if variant == "C0" else {"C0_RGB", "C0_H2", "C1_RGB", "C1_H2"}
    require(len(known) == 20 and plan["resolution"] == values["resolution"] == [640, 480] and
            set(values["arms"]) == roster, "Native dev reports must cover the frozen 20 full-resolution views")
    evidence = csv_rows(folder / "per_view_roi.csv")
    metrics = {}
    for arm in sorted(roster):
        dev = run / f"dev_{arm}"
        ledger = read(dev / "development_capture.json")
        require(ledger["dev_plan_sha256"] == sha(plan_file), f"Native dev camera plan differs for {arm}")
        frame_evidence = {entry["label"]: entry for entry in ledger["frames"]}
        full = {row["label"]: row for row in evidence if row["arm"] == arm and row["region"] == "full"
                and row["split"] in ("legacy", "extra")}
        require(set(full) == set(known), f"Native dev comparisons use different frames for {arm}")
        for label, row in full.items():
            expected = known[label]
            native = frame_evidence[label]
            camera, K = camera_from_hydra(native["hydra_view_matrix"], native["hydra_projection_matrix"], 640, 480)
            require(native["robot_hidden"] and np.allclose(camera, expected["pose_camera_to_world_optical"], atol=1e-5, rtol=0)
                    and np.allclose(K, expected["intrinsic"], atol=.001, rtol=0),
                    f"Native dev camera or robot state differs from original photo: {arm}/{label}")
            raw_image = relative_file(raw, expected["rgb"])
            captured = relative_file(dev, native["file"])
            verify_hash(raw_image, row["raw_image_sha256"])
            verify_hash(captured, native["sha256"])
            require(native["sha256"] == row["native_image_sha256"], f"Native dev score used different pixels: {arm}/{label}")
            delta = read_rgb(raw_image).astype(np.float32) - read_rgb(captured).astype(np.float32)
            psnr = float(-10 * np.log10(max(np.square(delta).mean(dtype=np.float64) / 255**2, 1e-12)))
            require(abs(psnr - float(row["psnr_db"])) < 1e-7, f"Native dev PSNR fails replay: {arm}/{label}")
        aggregate = values["arms"][arm]["known_dev_full"]
        require(aggregate["n"] == 20 and all(np.isfinite(aggregate[k]) and
                abs(aggregate[k] - np.mean([float(row[k]) for row in full.values()])) < 1e-8
                for k in ("psnr_db", "lpips_alex")), f"Native dev aggregates disagree with the fixed view ledger: {arm}")
        metrics[arm] = {key: aggregate[key] for key in ("n", "psnr_db", "lpips_alex")}
    decision_path = folder / "decision.json"
    decision = read(decision_path)
    return {"fixed_views": 20, "metrics": metrics, "pairs": decision["pairs"],
            "score_sha256": sha(folder / "appearance.json"), "decision_sha256": sha(decision_path)}, decision


def validate_candidate(decision, scores):
    record, candidate = decision["record"], decision["candidate"]
    require(len(set(record)) == len(record) and set(record) <= set(SOURCES), "Unexpected C1 recording request")
    if candidate is None:
        return "C0_RGB", record
    require(candidate in {f"C1_{source}" for source in record}, "C1 recommendation has no required native take")
    same_source = candidate.replace("C1_", "C0_", 1)
    for control in {same_source, "C0_RGB"}:
        new, old = scores["metrics"][candidate], scores["metrics"][control]
        psnr_gain = new["psnr_db"] - old["psnr_db"]
        lpips_gain = 1 - new["lpips_alex"] / old["lpips_alex"]
        comparison = scores["pairs"][f"{candidate}_vs_{control}"]
        require(comparison["pass"] and abs(comparison["psnr_gain_db"] - psnr_gain) < 1e-8 and
                abs(comparison["lpips_relative_improvement"] - lpips_gain) < 1e-8 and
                ((lpips_gain >= .10 and psnr_gain >= -.2) or (psnr_gain >= 1. and lpips_gain >= -.02)),
                f"Proposed recommendation does not pass the frozen native quality gate: {candidate} vs {control}")
    return candidate, record


def trace_native(run, survey, sources, frames):
    layout = run / "layout/layout.npz"
    mesh = o3d.io.read_triangle_mesh(str(run / "survey/registered_rgbd_tsdf.ply"))
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    with np.load(layout, allow_pickle=False) as data:
        labels, uv = data["labels"], data["uv"]
        np.testing.assert_array_equal(np.asarray(mesh.triangles), data["faces"])
    film = run / "film_C0_H2"
    audit = run / "audit_C0_H2"
    for entry, native, box in film_frame(film, audit):
        render = entry["render"]
        pose, K = camera_from_hydra(render["hydra_view_matrix"], render["hydra_projection_matrix"], *SIZE)
        try:
            evidence = visible_face(scene, survey, pose, K, box, labels, uv, sources)
        except ValueError:
            continue
        break
    else:
        raise ValueError("Could not trace a visible non-robot film pixel to a training texture")
    row = sources["records"][evidence["slot"]]
    atlas = read_rgb(run / "C0/H2/appearance.png", 4096, 4096)
    plate = read_rgb(run / "sources" / row["H2"]["file"])
    _, _, width, height = tile(row["slot"])
    ax, ay = evidence["atlas_pixel_xy"]
    tx, ty = evidence["atlas_slot_pixel_xy"]
    np.testing.assert_array_equal(atlas[ay, ax], cv2.resize(plate, (width, height), interpolation=cv2.INTER_AREA)[ty, tx])
    paired = frames["C0_RGB"][entry["index"]]
    image_rgb = read_rgb(run / "film_C0_RGB" / paired["render"]["file"], *SIZE)
    image_h2 = read_rgb(native, *SIZE)
    nx, ny = evidence["native_pixel_xy"]
    difference = float(np.any(image_rgb != image_h2, axis=2).mean())
    require(difference > 0, "The new H2 appearance produced identical native RGB pixels")
    return {**evidence, "arm": "C0_H2", "native_tick": entry["tick"], "native_index": entry["index"],
            "native_file": str(native.relative_to(run)), "native_sha256": render["sha256"],
            "raw_inputs": row["raw_inputs"], "h2_source": row["H2"], "atlas_rgb8": atlas[ay, ax].tolist(),
            "native_h2_rgb8": image_h2[ny, nx].tolist(), "native_photo_rgb8": image_rgb[ny, nx].tolist(),
            "same_tick_frame_fraction_pixels_changed": difference, "model_sha256": sources["model_sha256"]}


def check(run, raw, variant, ffmpeg, ffprobe):
    print("Reopening current measurements and full 50k H2 model", flush=True)
    navigation = check_navigation(run, raw)
    model = check_export(run)
    survey, sources = check_sources(run, raw, model)
    variants = ("C0", "C1") if variant == "C1" else ("C0",)
    appearance, scores = {}, {}
    for current in variants:
        appearance[current] = check_appearance(run, current, sources, navigation)
        scores[current], decision = check_native_scores(run, raw, current)
    recommended, record = validate_candidate(decision, scores["C1"]) if variant == "C1" else ("C0_RGB", [])
    motion = {"dry": load_motion(run / "dry", run / "navigation/base")[0]}
    frames = {}
    for arm in (*BASELINE, *(f"C1_{src}" for src in record)):
        print(f"Reopening {arm} native capture, solved contacts and MP4", flush=True)
        motion[arm], frames[arm] = check_take(run, arm, ffmpeg, ffprobe)
        if arm != "C0_RGB":
            match_takes(frames["C0_RGB"], frames[arm])
            require(all(motion[arm][key] == motion["C0_RGB"][key]
                        for key in ("trajectory_sha256", "links_sha256", "contacts_sha256")),
                    f"Paired native takes do not use the same physical solve: {arm}")
    pair = check_pair(run, frames["C0_RGB"], ffmpeg, ffprobe)
    witness = trace_native(run, survey, sources, frames)
    status = "PASS" if model["numeric_status"] == "PASS" else "PARTIAL"
    return {"schema": "fly2twin.phase12.check.v1", "status": status, "variant": variant, "recommended": recommended,
            "end_to_end_lineage": "PASS", "native_motion_and_media": "PASS",
            "model": model, "motion": motion, "appearance": {"readback": appearance, "scores": scores},
            "navigation": navigation, "pair": pair, "witness": witness,
            "lineage": {"source_manifest_sha256": sha(run / "sources/manifest.json"),
                        "camera_plan_sha256": motion[recommended]["camera_plan_sha256"],
                        "recommended_scene_sha256": appearance[recommended[:2]]["arms"][recommended[3:]]["scene_sha256"],
                        "recommended_native_ledger_sha256": motion[recommended]["native_frame_ledger_sha256"],
                        "recommended_movie_sha256": motion[recommended]["movie_sha256"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("C0", "C1"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run, raw = args.run.resolve(strict=True), args.raw.resolve(strict=True)
    ffmpeg, ffprobe = (Path(os.environ[key]).resolve(strict=True) for key in ("TUM_FFMPEG", "TUM_FFPROBE"))
    summary = run / "checks/summary.json"
    existing = read(summary) if args.verify else None
    result = check(run, raw, args.variant, ffmpeg, ffprobe)
    if args.verify:
        require(existing == result, f"Fresh verification does not match saved summary: {summary}")
        print(json.dumps({"verification": "PASS", "status": result["status"], "variant": args.variant,
                          "model_numeric": result["model"]["numeric_status"], "recommended": result["recommended"],
                          "summary_sha256": sha(summary), "verified_fields_sha256": fingerprint(result)}, indent=2))
    else:
        summary.parent.mkdir(exist_ok=False)
        write(summary, result)
        print(f"Phase XII check {result['status']}, H2 numeric {result['model']['numeric_status']}, "
              f"failed metrics {result['model']['failed_metrics']}. See {summary}")


if __name__ == "__main__":
    main()
