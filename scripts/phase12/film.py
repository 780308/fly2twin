"""Bridge the Phase X live solver, exact Hydra controls and independent video audit."""
import argparse
import os
from pathlib import Path

from .runtime import REPO, read, sha, write


def assets(run, arm, job):
    variant, source = arm.split("_")
    package = run / variant / source
    folder = run / f"{job}_{arm}"
    declared = read(package / "package_receipt.json")["sha256"]
    actual = read(folder / "case_spec.json")["assets"]
    cfg = read(folder / "film_config.json")
    plan = run / "cameras/camera_plan.json"
    if (actual != declared or cfg["arm"] != arm or cfg["camera_plan_sha256"] != sha(plan)
            or cfg["layout_sha256"] != sha(run / "layout/layout.npz")
            or any(sha(package / name) != digest for name, digest in declared.items())):
        raise ValueError(f"Capture has different package, arm, layout or camera provenance in {folder}")
    return folder


def pilot(run, variant):
    import numpy as np
    from PIL import Image
    from scripts.phase10.film.geometry import camera_from_hydra

    plan = run / "cameras/pilot/dev_plan.json"
    dev = read(plan)
    expected = dev["frames"]
    if len(expected) != 3 or dev["resolution"] != [640, 480]:
        raise ValueError(f"Missing native feasibility views in {plan}")
    rows, reference = [], None
    for source in ("RGB", "H2"):
        arm = f"{variant}_{source}"
        root = assets(run, arm, "pilot")
        rec = read(root / "development_capture.json")
        if reference is None:
            reference = rec["render_configuration"]
        if rec["dev_plan_sha256"] != sha(plan) or rec["render_configuration"] != reference:
            raise ValueError(f"Pilot configuration differs for {arm}")
        for frame, stamp in zip(expected, rec["frames"], strict=True):
            pose, intr = camera_from_hydra(stamp["hydra_view_matrix"], stamp["hydra_projection_matrix"], 640, 480)
            pose_err = float(np.max(abs(pose - frame["pose_camera_to_world_optical"])))
            intr_err = float(np.max(abs(intr - frame["intrinsic"])))
            png = root / stamp["file"]
            with Image.open(png) as handle:
                image = np.asarray(handle.convert("RGB"))
            if not (stamp["robot_hidden"] and stamp["label"] == frame["label"] and sha(png) == stamp["sha256"]
                    and pose_err <= 1e-5 and intr_err <= 1e-3 and image.shape == (480, 640, 3) and image.std() > 8):
                raise ValueError(f"Pilot image or native camera fails preflight for {arm}/{frame['label']}")
            rows.append({"arm": arm, "label": frame["label"], "png_sha256": stamp["sha256"],
                         "pose_error_max": pose_err, "K_error_px_max": intr_err, "rgb_std": float(image.std())})
    write(run / f"pilot_check_{variant}/receipt.json", {"status": "PASS", "frames": rows, "settings": reference})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("cameras", "pilot", "score", "audit", "media", "pair"))
    parser.add_argument("arm", nargs="?", choices=("C0", "C1", "C0_RGB", "C0_H2", "C1_RGB", "C1_H2"))
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--raw", required=True, type=Path)
    args = parser.parse_args()
    run, raw, arm = args.run, args.raw, args.arm
    if args.stage == "cameras":
        from .cameras import generate

        generate(run, raw)
    elif args.stage == "pilot":
        pilot(run, arm)
    elif args.stage == "score":
        from .native_scores import score

        score(run, raw, arm, assets)
    elif args.stage == "audit":
        from scripts.phase10.film.audit_take import run as audit

        gates = REPO / "study/phase9/2026-12-11/P0_tum_3dgs/configs/tum_motion_gates.json"
        paired = arm != "C0_RGB"
        audit(assets(run, arm, "film"), run / "dry", run / "survey/registered_rgbd_tsdf.ply",
              run / "layout/layout.npz", Path(os.environ["TUM_ROBOT"]) / "cad_parts.npz", gates,
              run / f"audit_{arm}", run / "audit_C0_RGB/geometry_cache.json" if paired else None,
              run / "film_C0_RGB" if paired else None)
    else:
        from scripts.phase10.film.media import encode_pair, encode_take

        ffmpeg, ffprobe = (Path(os.environ[name]) for name in ("TUM_FFMPEG", "TUM_FFPROBE"))
        if args.stage == "media":
            encode_take(run / f"film_{arm}", run / f"audit_{arm}", run / f"media_{arm}", ffmpeg, ffprobe, False)
        else:
            encode_pair(run / "film_C0_RGB", run / "film_C0_H2", run / "pair", ffmpeg, ffprobe,
                        "新训 H2 · C0 高斯渲染纹理", run / "cameras/dev_plan.json", "训练照片 · C0 照片纹理")


if __name__ == "__main__":
    main()
