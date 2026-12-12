"""Independently reopen conversion USDs and recompute native development scores."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from pxr import Sdf, Usd, UsdGeom, UsdShade
import torch
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity


REPO = Path(__file__).resolve().parents[2]
RENDER_NAMES = {"M-GS-new": "H2-res", "M-GS-old": "R0-res", "M-RGB": "RGB-res"}
COLOR_NAMES = {"M-GS-new": "H2-color", "M-RGB": "RGB-color"}
SURFACE_NAMES = {"M-GS-new": "H2", "M-GS-old": "R0", "M-RGB": "M-RGB"}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


def read_mesh(path):
    usd = Usd.Stage.Open(str(path))
    require(usd is not None, f"Could not compose stage {path}")
    mesh = UsdGeom.Mesh.Get(usd, "/World/RealRoom/Surface")
    require(bool(mesh), f"Missing composed TSDF {path}")
    vertices = np.array(mesh.GetPointsAttr().Get())
    counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
    faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
    uv = np.array(st.Get()).reshape(-1, 3, 2)
    bound = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
    tex = UsdShade.Shader.Get(usd, bound.GetPath().AppendChild("Texture"))
    surf = UsdShade.Shader.Get(usd, bound.GetPath().AppendChild("Surface"))
    texture = tex.GetInput("file").Get()
    require(texture.resolvedPath and sha(Path(texture.resolvedPath)) == sha(path.parent / "appearance.png") and
            Path(texture.resolvedPath).resolve() == (path.parent / "appearance.png").resolve(),
            f"Composed material did not bind local appearance.png for {path}")
    require(st.GetInterpolation() == "faceVarying" and tex.GetInput("sourceColorSpace").Get() == "sRGB" and
            surf.GetInput("emissiveColor").GetConnectedSource()[0].GetPath() == tex.GetPath(),
            f"Material and UV support differ in {path}")
    require(np.all(counts == 3) and len(counts) == 601282 and UsdGeom.GetStageMetersPerUnit(usd) == 1 and
            UsdGeom.GetStageUpAxis(usd) == "Z", f"Unexpected scene geometry or scale at {path}")
    transform = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()))
    collision = [str(prim.GetPath()) for prim in usd.Traverse() if prim.HasAPI("PhysicsCollisionAPI")]
    return vertices, faces, uv, transform, collision


def atlas_xy(uv, atlas):
    h, w = atlas.shape[:2]
    return np.stack((uv[..., 0].astype(float) * w, (1 - uv[..., 1].astype(float)) * h), axis=-1)


def decode_source(xy, slot, historical_resolution):
    if historical_resolution:
        if slot < 30:
            l, t, w, h = slot % 6 * 644 + 2, slot // 6 * 484 + 2, 640, 480
        else:
            i = slot - 30
            l, t, w, h = i % 12 * 324 + 2, 2422 + i // 12 * 244, 320, 240
    else:
        l, t, w, h = slot % 12 * 644 + 2, slot // 12 * 484 + 2, 640, 480
    source = (xy - [l, t]) * [640 / w, 480 / h] - .5
    return source, (l, t, w, h)


def verify_surfaces(work, run, history, protocol, read_capture):
    frozen = history / "display/atlas_final"
    layout_meta = read(frozen / "layout.json")
    with np.load(frozen / "layout.npz", allow_pickle=False) as archive:
        labels, frozen_faces, frozen_uv, supported = (archive[key] for key in ("labels", "faces", "uv", "supported"))
    data = work / "phase2_20261201/m6_public_rgbd_01/survey/survey.npz"
    require(sha(data) == protocol["data"]["survey_sha256"]["survey.npz"], "Survey identity changed")
    with np.load(data, allow_pickle=False) as archive:
        k, poses, training = (archive[key] for key in ("K", "rgb_c2w", "train"))
    output = {}
    for old_name, new_name in SURFACE_NAMES.items():
        before = history / "display" / old_name
        old_xyz, faces, old_uv, old_transform, old_collision = read_mesh(before / "scene.usda")
        old_atlas = cv2.imread(str(before / "appearance.png"))
        require(np.array_equal(faces, frozen_faces) and np.array_equal(old_uv, frozen_uv),
                f"Historical mesh or UV differs: {old_name}")
        for op in ("repack", "C-res"):
            folder = run / "surface" / new_name / op
            manifest = read(folder / "manifest.json")
            package = Path(manifest["scene"]["path"]).parent
            require(sha(package / "scene.usda") == manifest["scene"]["sha256"], "Stage receipt does not match")
            new_xyz, new_faces, new_uv, new_transform, new_collision = read_mesh(package / "scene.usda")
            require(np.array_equal(new_xyz, old_xyz) and np.array_equal(new_faces, faces) and
                    np.array_equal(new_transform, old_transform) and new_collision == old_collision,
                    f"Composed geometry/transform/collision identity changed: {package}")
            before_hashes = read(before / "package_receipt.json")["sha256"]
            recorded = read(package / "package_receipt.json")["sha256"]
            actual = {name: sha(package / name) for name in recorded}
            require(actual == recorded and all(actual[name] == value for name, value in before_hashes.items()
                                               if name not in {"appearance.png", "survey_visual.usdc"}),
                    f"Reopened scene dependency mismatch: {package}")
            if op == "C-res":
                capture = read_capture[RENDER_NAMES[old_name]]
                require(capture == actual, f"Native run loaded different package data: {package}")
            layout_path = Path(manifest["layout"]["path"])
            require(sha(layout_path) == manifest["layout"]["sha256"], "Layout receipt does not match")
            with np.load(layout_path, allow_pickle=False) as archive:
                for name, expected in (("labels", labels), ("faces", faces), ("supported", supported), ("uv", new_uv)):
                    require(np.array_equal(archive[name], expected), f"Layout mismatch {name} at {package}")
            new_atlas = cv2.imread(str(package / "appearance.png"))
            old_xy = atlas_xy(old_uv, old_atlas)
            new_xy = atlas_xy(new_uv, new_atlas)
            max_roundtrip = max_project = 0.
            pixel_checks = 0
            for item in layout_meta["selected"]:
                slot, frame = item["slot"], item["frame"]
                require(frame in training, f"Development frame {frame} leaked into the texture")
                mask = labels == slot
                old_source, (l0, t0, w0, h0) = decode_source(old_xy[mask], slot, True)
                width, height = (w0, h0) if op == "repack" else (640, 480)
                left, top = slot % 12 * 644 + 2, slot // 12 * 484 + 2
                new_source = (new_xy[mask] - [left, top]) * [640 / width, 480 / height] - .5
                camera_xyz = (new_xyz[faces[mask]] - poses[frame, :3, 3]) @ poses[frame, :3, :3]
                expected = camera_xyz @ k.T
                projected = expected[..., :2] / expected[..., 2, None]
                max_roundtrip = max(max_roundtrip, np.abs(old_source - new_source).max().item())
                max_project = max(max_project, np.abs(projected - new_source).max().item())
                if op == "repack" or w0 == 640:
                    desired = old_atlas[t0 - 2:t0 + h0 + 2, l0 - 2:l0 + w0 + 2]
                else:
                    source = manifest["per_slot"][slot]["source"]
                    require(sha(Path(source["path"])) == source["sha256"], f"Texture source identity differs at {package}")
                    desired = cv2.copyMakeBorder(cv2.imread(source["path"]), 2, 2, 2, 2, cv2.BORDER_REPLICATE)
                require(np.array_equal(desired, new_atlas[top - 2:top + height + 2, left - 2:left + width + 2]),
                        f"Slot image and gutter mismatch at {slot} in {package}")
                pixel_checks += desired.shape[0] * desired.shape[1]
            unassigned = labels < 0
            x0, y0 = np.floor(old_xy[unassigned, 0]).astype(int).T
            x1, y1 = np.floor(new_xy[unassigned, 0]).astype(int).T
            require(np.array_equal(old_atlas[y0, x0], new_atlas[y1, x1]), f"Fallback colors changed at {package}")
            tolerance = protocol["diagnostic"]["repack_tolerance_source_px"]
            require(max(max_project, max_roundtrip) <= tolerance, f"Source coordinates shifted at {package}")
            output[f"{new_name}/{op}"] = {
                "stage_sha256": actual["scene.usda"], "atlas_sha256": actual["appearance.png"], "faces": len(faces),
                "reprojected_face_vertices": int((~unassigned).sum() * 3), "fallback_faces": int(unassigned.sum()),
                "atlas_pixels_read_back_including_gutters": pixel_checks,
                "source_uv_roundtrip_max_px": max_roundtrip, "source_geometry_projection_max_px": max_project,
                "matching_non_visual_asset_hashes": len(actual) - 2, "composed_collision_prims": len(new_collision),
            }
            print(f"Reviewed scene, texture and camera mapping: {new_name}/{op}", flush=True)
    return output


def verify_color_surfaces(work, run, history, protocol):
    output = {}
    survey = work / "phase2_20261201/m6_public_rgbd_01/survey/survey.npz"
    require(sha(survey) == protocol["data"]["survey_sha256"]["survey.npz"], "Survey identity changed")
    with np.load(survey, allow_pickle=False) as archive:
        roster = set(archive["train"].tolist())
    for old_name, native in COLOR_NAMES.items():
        before = history / "display" / old_name
        package_name = SURFACE_NAMES[old_name]
        manifest = read(run / "surface" / package_name / "C-color/manifest.json")
        stage = Path(manifest["scene"]["path"])
        require(sha(stage) == manifest["scene"]["sha256"], "C-color stage identity differs")
        original_geometry = read_mesh(before / "scene.usda")
        candidate_geometry = read_mesh(stage)
        require(all(np.array_equal(a, b) for a, b in zip(original_geometry, candidate_geometry, strict=True)),
                f"C-color USD changed geometry, UV or collision in {package_name}")
        historical_assets = read(before / "package_receipt.json")["sha256"]
        rec = read(run / "native" / native / "case_spec.json")["assets"]
        new_assets = {name: sha(stage.parent / name) for name in rec}
        visual = "survey_visual.usdc"
        require(new_assets == rec and all(new_assets[name] == value for name, value in historical_assets.items()
                                         if name not in {"appearance.png", visual}),
                "A C-color nonvisual dependency differs")
        before_layer = Sdf.Layer.FindOrOpen(str(before / visual)).ExportToString()
        after_layer = Sdf.Layer.FindOrOpen(str(stage.parent / visual)).ExportToString()
        require(before_layer == after_layer, "C-color changed authored USD visual opinions")
        orig = image(before / "appearance.png")
        changed = image(stage.parent / "appearance.png")
        require(orig.shape == changed.shape, "A C-color atlas changed dimensions")
        checked_pixels = 0
        max_pixel_error = 0
        outside = np.ones(orig.shape[:2], dtype=bool)
        for entry in manifest["per_slot"]:
            slot = entry["slot"]
            require(entry["frame"] in roster, "C-color selected a non-training view")
            _, (left, top, width, height) = decode_source(np.zeros((1, 2)), slot, True)
            area = np.s_[top - 2:top + height + 2, left - 2:left + width + 2]
            outside[area] = False
            pixels = orig[area] / 255.
            linear = np.where(pixels > .04045, ((pixels + .055) / 1.055) ** 2.4, pixels / 12.92)
            gain = np.asarray(entry["linear_RGB_gain"])
            require(np.all((gain <= 1.15 + 1e-12) & (gain >= 1 / 1.15 - 1e-12)), "Gain exceeds frozen bound")
            corrected = linear * gain
            decoded = np.where(corrected > .0031308, 1.055 * corrected ** (1/2.4) - .055, 12.92 * corrected)
            expected = np.rint(np.clip(decoded, 0, 1) * 255).astype(np.uint8)
            max_pixel_error = max(max_pixel_error, np.abs(expected.astype(np.int16) - changed[area]).max().item())
            checked_pixels += int(expected.shape[0] * expected.shape[1])
        require(max_pixel_error <= 1 and np.array_equal(orig[outside], changed[outside]),
                "C-color gain replay differs or pixels outside source rectangles changed")
        output[native] = {"scene_sha256": sha(stage), "texture_sha256": new_assets["appearance.png"],
                          "authored_visual_layer_text_sha256": hashlib.sha256(after_layer.encode()).hexdigest(),
                          "visual_binary_reserialized": new_assets[visual] != historical_assets[visual],
                          "source_pixels_recomputed_including_gutters": checked_pixels,
                          "max_replay_error_u8": int(max_pixel_error),
                          "non_slot_pixels_unchanged": int(outside.sum())}
    return output


def camera_errors(stamp, frame, width, height):
    pose = np.linalg.solve(np.asarray(stamp["hydra_view_matrix"]).T, np.diag([1, -1, -1, 1]))
    pr = np.asarray(stamp["hydra_projection_matrix"])
    require(np.isclose(pr[2, 3], -1) and np.isclose(pr[3, 3], 0), "Nonperspective Hydra camera")
    k = np.array([[pr[0, 0] * width / 2, 0, (width * (1 - pr[2, 0]) - 1) / 2],
                  [0, pr[1, 1] * height / 2, (height * (1 + pr[2, 1]) - 1) / 2],
                  [0, 0, 1]])
    return float(np.abs(k - frame["intrinsic"]).max()), float(np.abs(pose - frame["pose_camera_to_world_optical"]).max())


def image(path):
    with Image.open(path) as source:
        return np.array(source.convert("RGB"))


@torch.inference_mode()
def verify_native(work, run, history, protocol, arm_names, score_folder):
    plan_path = run / "plan/dev_plan.json"
    require(sha(plan_path) == protocol["sources"]["dev_cameras"]["sha256"], "Frozen evaluation plan differs")
    plan = read(plan_path)
    width, height = plan["resolution"]
    arms = {name: history / "film/formal/takes" / name for name in arm_names}
    arms |= {name: run / "native" / name for name in arm_names.values()}
    roots = {name: read(folder / "development_capture.json") for name, folder in arms.items()}
    expected_config = roots["M-RGB"]["render_configuration"]
    matrices = {}
    for name, capture in roots.items():
        require(capture["dev_plan_sha256"] == sha(plan_path) and capture["render_configuration"] == expected_config,
                f"Raw render configuration or plan differs in {name}")
        matrices[name] = {frame["label"]: frame for frame in capture["frames"]}
        require(set(matrices[name]) == {frame["label"] for frame in plan["frames"]}, f"Wrong frame roster in {name}")
    table = run / score_folder / "per_view_roi.csv"
    with table.open(newline="") as f:
        published = {(row["arm"], row["label"], row["region"]): row for row in csv.DictReader(f)}
    metric = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).eval()
    raw = work / "phase2_20261201/m6_public_rgbd_01/input/rgbd_dataset_freiburg1_room"
    scores = {}
    psnr_err = lpips_err = pose_err = k_err = 0.
    for frame in plan["frames"]:
        label = frame["label"]
        truth_path = raw / frame["rgb"]
        truth = image(truth_path)
        all_pred = []
        expected_hashes = {}
        for arm, folder in arms.items():
            stamp = matrices[arm][label]
            local = folder / stamp["file"]
            local_hash = sha(local)
            require(stamp["robot_hidden"] and local_hash == stamp["sha256"], f"Frame failed readback {arm}/{label}")
            new_k, new_pose = camera_errors(stamp, frame, width, height)
            k_err, pose_err = max(k_err, new_k), max(pose_err, new_pose)
            expected_hashes[arm] = local_hash
            all_pred.append(image(local))
        require(all(pic.shape == truth.shape == (height, width, 3) for pic in all_pred), f"Shape changed at {label}")
        named = [(r["label"], [coord * plan["roi_scale"] for coord in r["xyxy"]]) for r in frame["diagnostic_roi"]]
        for region, box in [("full", (0, 0, width, height)), ("center", plan["common_center_native_xyxy"]), *named]:
            x0, y0, x1, y1 = box
            crop = np.s_[y0:y1, x0:x1]
            pred = np.stack([pic[crop] for pic in all_pred])
            target = truth[crop]
            mse = np.mean((pred.astype(float) - target)**2, axis=(1, 2, 3)) / 255**2
            psnr = -10 * np.log10(np.maximum(mse, 1e-12))
            images = torch.from_numpy(pred).permute(0, 3, 1, 2).float() / 127.5 - 1
            photo = torch.from_numpy(np.ascontiguousarray(target)).permute(2, 0, 1)[None].float() / 127.5 - 1
            lpips = metric.net(images, photo.repeat(len(arms), 1, 1, 1)).reshape(-1).tolist()
            for arm, p, l in zip(arms, psnr.tolist(), lpips, strict=True):
                key = arm, label, region
                row = published[key]
                require(tuple(box) == tuple(json.loads(row["xyxy"])) and
                        int(row["pixels"]) == (x1 - x0) * (y1 - y0) and row["split"] == frame["split"] and
                        row["native_image_sha256"] == expected_hashes[arm] and row["raw_image_sha256"] == sha(truth_path),
                        f"Score row identity differs at {key}")
                psnr_err = max(psnr_err, abs(p - float(row["psnr_db"])))
                lpips_err = max(lpips_err, abs(l - float(row["lpips_alex"])))
                scores[key] = (p, l)
    require(set(published) == set(scores) and psnr_err < 1e-8 and lpips_err < 1e-6,
            f"Score table differs from reopened imagery: PSNR {psnr_err}, LPIPS {lpips_err}")
    tolerances = protocol["native"]["native_optical_tolerances"]
    require(k_err <= tolerances["K_max_abs_px"] and pose_err <= tolerances["c2w_max_abs"], "Optical calibration drifted")
    dev_labels = set(protocol["data"]["native_dev_labels"])
    require({frame["label"] for frame in plan["frames"] if frame["split"] != "train"} == dev_labels, "Wrong dev list")
    arms_stats = {}
    for arm in arms:
        subsets = (
            [pair for (name, view, region), pair in scores.items() if name == arm and view in dev_labels and region == "full"],
            [pair for (name, view, region), pair in scores.items() if name == arm and view in dev_labels and region not in ("full", "center")],
        )
        stats = {name: dict(zip(("psnr_db", "lpips"), np.mean(pairs, 0).tolist(), strict=True)) | {"n": len(pairs)}
                 for name, pairs in zip(("full", "roi"), subsets, strict=True)}
        arms_stats[arm] = stats

    def compare(before, after):
        a, b = arms_stats[before]["full"], arms_stats[after]["full"]
        dp = b["psnr_db"] - a["psnr_db"]
        dl = b["lpips"] / a["lpips"] - 1
        lpa, psa = protocol["native"]["primary_any"]
        gate = ((dp >= lpa["psnr_change_db_min"] and dl <= -lpa["lpips_reduction_relative_min"]) or
                (dp >= psa["psnr_change_db_min"] and dl <= psa["lpips_increase_relative_max"]))
        tail = protocol["diagnostic"]["native_worst4_by_baseline"][before]
        tl = float(np.mean([scores[after, view, "full"][1] for view in tail]) /
                   np.mean([scores[before, view, "full"][1] for view in tail]) - 1)
        return {"psnr_delta_db": dp, "lpips_relative_delta": dl, "gate_pass": gate,
                "fixed_baseline_tail": tail, "fixed_baseline_tail_lpips_relative_delta": tl,
                "named_roi_lpips_relative_delta": arms_stats[after]["roi"]["lpips"] / arms_stats[before]["roi"]["lpips"] - 1}

    comparisons = {f"{after} vs {before}": compare(before, after) for before, after in arm_names.items()}
    return {
        "score_table_sha256": sha(table), "score_rows_recomputed": len(scores), "frame_pairs_read": len(arms) * len(plan["frames"]),
        "max_psnr_error_db": psnr_err, "max_lpips_abs_error": lpips_err, "max_k_delta_px": k_err,
        "max_optical_c2w_matrix_delta": pose_err, "arms": arms_stats, "comparisons": comparisons,
    }


def main(work, output, color=False):
    start = perf_counter()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    protocol = read(REPO / "study/phase11/protocol.json")
    run = work / protocol["run"]
    history = work / "phase10_tum_quality_20261212/run_001"
    evidence = "independent_color_review.json" if color else "independent_review.json"
    require(output.resolve() == REPO / "study/phase11/evidence" / evidence, "Unexpected review destination")
    print(f"Historical source: {history}; current input: {run}; output: {output}", flush=True)
    if color:
        surface = verify_color_surfaces(work, run, history, protocol)
        native = verify_native(work, run, history, protocol, COLOR_NAMES, "color-scores")
    else:
        specs = {name: read(run / "native" / name / "case_spec.json")["assets"] for name in RENDER_NAMES.values()}
        surface = verify_surfaces(work, run, history, protocol, specs)
        native = verify_native(work, run, history, protocol, RENDER_NAMES, "scores")
    print(f"Reviewed {native['score_rows_recomputed']} independent native scores", flush=True)
    output.write_text(json.dumps({"surface": surface, "native": native, "seconds": perf_counter() - start},
                                 ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--color", action="store_true")
    args = parser.parse_args()
    main(args.work.resolve(), args.output.resolve(), args.color)
