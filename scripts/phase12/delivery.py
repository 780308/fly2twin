"""Assemble the relocatable Phase XII scene, films, and evidence page."""

import argparse
import json
import shutil
from pathlib import Path
from time import perf_counter

from PIL import Image
from pxr import Sdf, Usd, UsdGeom, UsdUtils

from scripts.phase9.visual.input_data import digest
from .delivery_witness import build_witness
from .runtime import REPO, read, write

ARM_NAMES = {
    "C0_RGB": "照片纹理 · C0",
    "C0_H2": "高斯纹理 · C0",
    "C1_RGB": "照片纹理 · C1 多视角",
    "C1_H2": "高斯纹理 · C1 多视角",
}
HERE = Path(__file__).resolve().parent


def publish_file(source, dest, source_root, expected=None):
    source = source.resolve(strict=True)
    if not source.is_relative_to(source_root) or not source.is_file():
        raise ValueError(f"Asset escaped the declared source root {source_root}: {source}")
    source_hash = digest(source) if expected is None else expected
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)
    if digest(dest) != source_hash:
        raise ValueError(f"Copy or source checksum differs: {source}")
    return source_hash


def attach_scene(run, arm, output):
    variant, source = arm.split("_")
    folder = run / variant / source
    receipt = read(folder / "package_receipt.json")
    scene = output / "scene"
    for name, sha in receipt["sha256"].items():
        if Path(name).name != name:
            raise ValueError(f"Unexpected layout of a packaged USD file: {name}")
        publish_file(folder / name, scene / name, folder, sha)
    publish_file(folder / "package_receipt.json", scene / "package_receipt.json", folder)
    root = scene / "scene.usda"
    stage = Usd.Stage.Open(str(root))
    if (not stage or UsdGeom.GetStageMetersPerUnit(stage) != 1
            or UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z
            or not UsdGeom.Mesh.Get(stage, "/World/RealRoom/Surface")):
        raise ValueError("The packaged scene did not reopen with its metric mesh")
    layers, assets, missing = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(root)))
    resolved = {Path(layer.realPath).resolve(strict=True) for layer in layers}
    resolved.update(Path(asset).resolve(strict=True) for asset in assets)
    if missing or not resolved or any(not path.is_relative_to(scene) for path in resolved):
        raise ValueError(f"Packaged USD depends on a missing or external file: {missing}, {resolved}")
    used = {path.relative_to(scene).as_posix(): digest(path) for path in sorted(resolved)}
    if "appearance.png" not in used or "measured_collision.usdc" not in used:
        raise ValueError("USD reopened without a texture or measured collision layer")
    write(output / "evidence/scene_readback.json", {
        "entry": "scene/scene.usda", "arm": arm, "metres_per_unit": 1, "up_axis": "Z",
        "dependencies": used, "triangles": len(UsdGeom.Mesh.Get(stage, "/World/RealRoom/Surface")
                                               .GetFaceVertexCountsAttr().Get()),
    })


def attach_model(run, output):
    source = run / "train/model"
    destination = output / "model"
    identity = read(source / "identity.json")
    if identity["iteration"] != 50000 or identity["full_coefficient_count"] != 16:
        raise ValueError("Offline model must contain the complete H2 training endpoint")
    publish_file(source / "identity.json", destination / "identity.json", source)
    for name, sha in identity["export_sha256"].items():
        if Path(name).name != name:
            raise ValueError(f"Unexpected model export path {name}")
        publish_file(source / "export" / name, destination / "export" / name, source, sha)
    publish_file(source / "train/final.pt", destination / "train/final.pt", source,
                 identity["portable_checkpoint_sha256"])
    scene = destination / "export/scene.json"
    model = read(scene)
    if ((scene.parent / model["checkpoint"]).resolve() != destination / "train/final.pt"
            or model["preferred_model"] != {
                "path": "gaussians.ply", "format": "INRIA Gaussian PLY", "sh_degree": 3, "full_sh": True}):
        raise ValueError("The offline model has an unexpected local asset contract")
    return model["gaussian_count"]


def attach_inspector(output):
    # Only code and bundled libraries. Both representations are opened from
    # the newly generated scene manifest, without duplicating the heavy PLYs.
    viewer = REPO / "viewer"
    publish_file(viewer / "index.html", output / "viewer/index.html", viewer)
    for folder in ("src", "vendor"):
        for source in sorted((viewer / folder).rglob("*")):
            if source.is_file() and source.suffix not in {".map", ".ts"}:
                publish_file(source, output / source.relative_to(REPO), viewer)


def attach_take(run, output, arm, name):
    take = run / f"film_{arm}"
    audit = run / f"audit_{arm}"
    media = run / f"media_{arm}"
    validation = read(audit / "take_audit.json")
    release = read(media / "media_receipt.json")
    physics = read(take / "physics_validation.json")
    capture = read(take / "capture_receipt.json")
    stats = release["native_clean"]
    if (stats["decoded_frames"] != validation["frames"] or stats["full_decode"] != "PASS"
            or not stats["pts_equal_solver_ticks_divided_by_120"]
            or release["audit_sha256"] != digest(audit / "take_audit.json")
            or release["capture_receipt_sha256"] != digest(take / "capture_receipt.json")
            or capture["frame_count"] != stats["decoded_frames"]):
        raise ValueError(f"Native audit, capture and media disagree for {arm}")
    publish_file(media / "native_clean.mp4", output / f"media/{name}.mp4", run, stats["sha256"])
    publish_file(media / "travel.webp", output / f"images/{name}.webp", run)
    evidence = output / "evidence" / arm
    paths = [
        (media / "media_receipt.json", "media_receipt.json", None),
        (audit / "take_audit.json", "take_audit.json", None),
        (audit / "frame_visibility.csv", "frame_visibility.csv", None),
        (take / "capture_receipt.json", "capture_receipt.json", None),
        (take / "physics_validation.json", "physics_validation.json", None),
        (take / "case_spec.json", "case_spec.json", None),
        (take / capture["frame_ledger_file"], "native_frames.jsonl", capture["frame_ledger_sha256"]),
        (take / capture["trajectory_file"], "trajectory.csv", capture["trajectory_sha256"]),
        (take / physics["native_metrics"]["contact_file"], "contacts.csv", None),
        (take / "rigid_link_poses.jsonl", "rigid_link_poses.jsonl", None),
    ]
    for path, label, sha in paths:
        publish_file(path, evidence / label, run, sha)
    return {
        "arm": arm, "label": ARM_NAMES[arm], "file": f"media/{name}.mp4", "poster": f"images/{name}.webp",
        "frames": stats["decoded_frames"], "fps": 30, "size": [stats["width"], stats["height"]],
        "distance_m": validation["path_length_m"], "audit_status": validation["status"],
        "duration_s": float(stats["duration"]), "first_tick": validation["first_tick"],
        "last_tick": validation["last_tick"],
        "non_support_contacts": physics.get("positive_nonsupport_contact_rows_n"),
        "supported_textured_fraction": validation["coverage_totals"]["assigned_over_supported_fraction"],
    }


def attach_pair(run, output):
    source = run / "pair"
    report = read(source / "media_receipt.json")
    stats = report["video"]
    if stats["full_decode"] != "PASS" or not stats["pts_equal_solver_ticks_divided_by_120"]:
        raise ValueError("The paired film failed its decode or time-alignment checks")
    publish_file(source / "native_old_new.mp4", output / "media/pair.mp4", run, stats["sha256"])
    publish_file(source / "same_view_detail.webp", output / "images/pair.webp", run)
    publish_file(source / "media_receipt.json", output / "evidence/pair_media_receipt.json", run)
    return {
        "arm": "pair", "label": "照片与高斯 · 同 tick 对照", "file": "media/pair.mp4", "poster": "images/pair.webp",
        "frames": stats["decoded_frames"], "fps": 30, "size": [stats["width"], stats["height"]],
        "duration_s": float(stats["duration"]), "compared_arms": [report["old_arm"], report["new_arm"]],
    }


def attach_scores(run, output, variant):
    source = run / f"score_{variant}"
    payload = read(source / "appearance.json")
    decision = read(source / "decision.json")
    for name in ("appearance.json", "decision.json", "per_view_roi.csv"):
        publish_file(source / name, output / "evidence" / f"score_{variant}" / name, run)
    # Retain the native 640x480 frames alongside the montage and paired ledger.
    # Do not send these additional inspection files to the public showcase.
    plan = run / "cameras/dev_plan.json"
    publish_file(plan, output / "evidence/native/dev_plan.json", run)
    for arm in payload["arms"]:
        folder = run / f"dev_{arm}"
        ledger = folder / "development_capture.json"
        dest = output / "evidence/native" / arm
        publish_file(ledger, dest / ledger.name, run)
        for stamp in read(ledger)["frames"]:
            publish_file(folder / stamp["file"], dest / stamp["file"], folder, stamp["sha256"])
    evidence = []
    for pose, label in (("extra_056", "暖气片竖纹"), ("extra_029", "椅背与细杆"),
                        ("extra_070", "桌沿遮挡"), ("extra_078", "书刊与显示器")):
        file = source / f"{pose}_comparison.webp"
        if file.is_file():
            target = output / "images" / file.name
            publish_file(file, target, run)
            evidence.append({"label": label, "file": target.relative_to(output).as_posix(), "view": pose})
    return {
        "variant": variant, "images": evidence, "candidate": decision["candidate"],
        "arms": {key: value["known_dev_full"] for key, value in payload["arms"].items()},
        "pairs": decision.get("pairs", {}),
    }


def attach_evidence(run, output, variant):
    files = {
        "checks/summary.json": "evidence/checks.json",
        "survey/survey.json": "evidence/survey.json",
        "survey/ransac.json": "evidence/ransac.json",
        "seed/H2.npz": "geometry/H2.npz",
        "train/fit/config.json": "evidence/training_config.json",
        "cameras/camera_plan.json": "evidence/camera_plan.json",
        "survey/protocol.json": "evidence/survey_protocol.json",
        "survey/raw_inputs.sha256": "evidence/raw_inputs.sha256",
        "survey/frames.csv": "evidence/survey_frames.csv",
        "survey/survey.npz": "geometry/survey.npz",
        "survey/extra/frames.csv": "evidence/extra_frames.csv",
        "survey/extra/survey.npz": "geometry/extra_cameras.npz",
        "survey/registered_rgbd_tsdf.ply": "geometry/registered_rgbd_tsdf.ply",
        "survey/init_cloud.ply": "geometry/tsdf_points.ply",
        "navigation/route.json": "geometry/route.json",
        "navigation/receipt.json": "evidence/navigation_receipt.json",
        "navigation/map/conservative_navigation_map.npz": "geometry/conservative_navigation_map.npz",
        "layout/layout.npz": "geometry/layout.npz",
        "layout/layout.json": "evidence/layout.json",
        "sources/manifest.json": "evidence/training_sources.json",
        "C0/readback.json": "evidence/C0_scene_readback.json",
        "train/receipt.json": "evidence/training.json",
        "evaluate/evaluation.json": "evidence/evaluation.json",
        "evaluate/reopen.json": "evidence/gs_readback.json",
        "evaluate/per_frame.csv": "evidence/gs_per_frame.csv",
    }
    for path, name in files.items():
        publish_file(run / path, output / name, run)
    for source, destination in (
            (REPO / "study/phase6/2026-12-08/P0_robot_model/robot_description/LICENSE-TurtleBot3",
             "licenses/LICENSE-TurtleBot3"),
            (REPO / "LICENSE", "licenses/LICENSE-Fly2Twin"),
            (HERE / "fixed/robot/assets.json", "licenses/robot_sources.json"),
            (HERE / "offline.md", "README.md")):
        publish_file(source, output / destination, REPO)
    if variant == "C1":
        for name in ("fusion.json", "readback.json"):
            publish_file(run / "C1" / name, output / "evidence" / ("C1_" + name), run)
    dest = output / "images/fixed_camera.webp"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(run / "evaluate/key_views/extra_056.png") as panel:
        panel.save(dest, quality=89)


def write_page(output, data):
    for destination, prefix, offline in ((output, "", True), (output / "online", "../", False)):
        destination.mkdir(exist_ok=True)
        shutil.copyfile(HERE / "index.html", destination / "index.html")
        config = {"assetPrefix": prefix, "assets": {}, "offline": offline, **data}
        encoded = json.dumps(config, ensure_ascii=False, allow_nan=False, indent=2)
        (destination / "config.js").write_text("window.FLY2TWIN = " + encoded + ";\n", encoding="utf-8")


def build(run, raw, variant):
    start = perf_counter()
    checks = read(run / "checks/summary.json")
    arm = checks["recommended"]
    if arm not in ARM_NAMES or (variant == "C0" and not arm.startswith("C0_")):
        raise ValueError(f"Unknown recommendation for requested delivery {variant}: {arm}")
    output = run / "delivery"
    output.mkdir()
    attach_scene(run, arm, output)
    count = attach_model(run, output)
    attach_inspector(output)
    attach_evidence(run, output, variant)
    clips = [
        attach_take(run, output, arm, "main"),
        attach_take(run, output, "C0_H2", "h2"),
        attach_pair(run, output),
    ]
    if arm != "C0_RGB":
        clips.append(attach_take(run, output, "C0_RGB", "rgb"))
    comparison = attach_scores(run, output, variant)
    trace, stages = build_witness(run, raw, output / "images", output / "evidence/witness")
    evaluation = read(run / "evaluate/evaluation.json")
    survey = read(run / "survey/survey.json")
    if checks["model"]["numeric_status"] != evaluation["status"]:
        raise ValueError("Model audit and original numerical report disagree")
    delivery = {
        "run": run.name, "recommended": arm, "comparison": comparison,
        "acceptance": checks["status"], "gates": evaluation["gates"],
        "clips": clips, "stages": stages, "fullGaussians": count, "modelGate": evaluation["status"],
        "model": evaluation["equal_weight_joint"], "devFrames": evaluation["frames"],
        "trainFrames": survey["train_frames"], "triangles": survey["training_surface"]["triangles"],
        "trace": {key: trace[key] for key in ("frame_id", "face", "slot", "native_tick")},
    }
    write_page(output, delivery)
    products = {}
    for item in sorted(path for path in output.rglob("*") if path.is_file()):
        products[item.relative_to(output).as_posix()] = {"sha256": digest(item), "bytes": item.stat().st_size}
    manifest = output / "manifest.json"
    write(manifest, {
        "schema": "fly2twin.phase12.delivery.v1", "run": run.name, "recommended": arm,
        "acceptance": checks["status"], "model_numeric": evaluation["status"],
        "entry": "index.html", "online_entry": "online/index.html", "scene": "scene/scene.usda",
        "inspector": "viewer/index.html?manifest=../model/export/scene.json&quality=high&allowSoftware=1&benchmark=1",
        "model": "model/export/scene.json", "main_movie": "media/main.mp4", "h2_movie": "media/h2.mp4",
        "paired_movie": "media/pair.mp4", "pipeline": "images/pipeline.webp",
        "trace": "evidence/witness/trace.json", "products": products, "seconds": perf_counter() - start,
    })
    checksums = {**{name: row["sha256"] for name, row in products.items()}, "manifest.json": digest(manifest)}
    (output / "SHA256SUMS").write_text("".join(f"{sha}  {name}\n" for name, sha in sorted(checksums.items())))
    print(f"{arm} delivery: {len(products)} files staged under {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("C0", "C1"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    args = parser.parse_args()
    build(args.run.resolve(strict=True), args.raw.resolve(strict=True), args.variant)


if __name__ == "__main__":
    main()
