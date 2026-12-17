"""Check the complete metric H2 export and its rebuilt raw observation binding."""

import csv
import json

import numpy as np

from recon.io.ply import read_ply
from scripts.phase6.dynamics.safety import MapGuard
from scripts.phase8.scene.build_room import open_tsdf
from scripts.phase9.navigation.package import tum_collision

from .model_audit import audit_evaluation
from .navigation_assets import FIXED, audit_readback
from .runtime import read, sha


def require(condition, message):
    if not condition:
        raise ValueError(message)


def relative_file(root, name):
    path = root / name
    require(path.is_file() and path.resolve().is_relative_to(root) and not path.is_symlink(),
            f"Expected a local evidence file under {root}: {name}")
    return path


def verify_hash(path, expected):
    actual = sha(path)
    require(actual == expected, f"Evidence hash changed: {path}")
    return actual


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def json_lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def check_navigation(run, raw):
    survey = run / "survey"
    protocol = read(survey / "protocol.json")
    comparable = ("survey.json", "survey.npz", "frames.csv", "registered_rgbd_tsdf.ply")
    for name in comparable:
        verify_hash(relative_file(survey, name), protocol["frozen_survey_sha256"][name])
    raw_manifest = survey / "raw_inputs.sha256"
    raw_manifest_hash = verify_hash(raw_manifest, protocol["raw_manifest_sha256"])
    for line in raw_manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        verify_hash(relative_file(raw, name), expected)
    navigation = run / "navigation"
    base = navigation / "base"
    package = read(base / "package_receipt.json")
    evidence = read(navigation / "input_evidence.json")
    require(str(raw) == evidence["raw_root_resolved"], "Engineering input root differs from --raw")
    depth_manifest = navigation / "strict/input_depth_manifest.csv"
    strict = read(navigation / "strict/map_summary.json")
    summary = read(navigation / "map/map_summary.json")
    ledger = csv_rows(depth_manifest)
    roles = csv_rows(survey / "frames.csv")
    frozen = {row["depth"] for row in roles if row["training"] == "False"}
    additional = {row["depth"] for row in csv_rows(survey / "extra/frames.csv")}
    declared = {row["depth_file"] for row in ledger}
    native = csv_rows(navigation / "map/native_depth_evidence.csv")
    require(len(frozen) == len(additional) == 91 and len(ledger) == len(declared) == len(native) == 1268
            and not frozen & declared and additional <= declared,
            "Engineering map depth manifest fails the 1268/91 runtime split")
    require([(row["raw_depth_id"], row["depth_file"]) for row in ledger]
            == [(row["frame"], row["depth_file"]) for row in native], "Strict and native maps consumed different frames")
    verify_hash(depth_manifest, strict["depth_manifest_sha256"])
    verify_hash(depth_manifest, summary["input_manifest_sha256"])
    for row in ledger:
        verify_hash(relative_file(raw, row["depth_file"]), row["sha256"])
        require(float(row["pose_gap_s"]) <= .04, f"Mocap bracket exceeds 40 ms: {row['depth_file']}")
    for name, hashed in package["sha256"].items():
        require((base / name).parent == base, f"Unexpected base package dependency {name}")
        verify_hash(relative_file(base, name), hashed)
    costmap = base / "costmap.npz"
    verify_hash(costmap, sha(navigation / "map/conservative_navigation_map.npz"))
    verify_hash(base / "route.json", sha(navigation / "route.json"))
    tsdf = survey / "registered_rgbd_tsdf.ply"
    surface_hash = verify_hash(tsdf, package["survey_surface_sha256"])
    map_hash = verify_hash(navigation / "map/map_summary.json", package["map_summary_sha256"])
    observed = navigation / "map/observed_free_map.npz"
    observed_hash = verify_hash(observed, package["observed_map_sha256"])
    points, _, _, faces = open_tsdf(tsdf)
    with np.load(observed, allow_pickle=False) as data:
        collision = tum_collision(tsdf, data)
        support = data["floor_evidence_frames"]
        require(not data["interpolated_ground_mask"].any(), "Navigation admits modeled support")
    with (np.load(navigation / "strict/conservative_navigation_map.npz", allow_pickle=False) as strict_grid,
          np.load(costmap, allow_pickle=False) as engineering_grid,
          np.load(observed, allow_pickle=False) as observations):
        before, after = strict_grid["state_2d"], engineering_grid["state_2d"]
        recovered = (before == -1) & (after == 0)
        require(np.isin(after, [-1, 0, 1]).all() and np.array_equal(after, observations["state_2d"])
                and np.array_equal(after[~recovered], before[~recovered]) and (support[after == 0] >= 3).all()
                and np.array_equal(recovered, observations["direct_new_free"])
                and (observations["body_hit_frames"][recovered] < 3).all()
                and (observations["dense_floor_frames"][recovered] >= 3).all()
                and (observations["column_clear_frames"][recovered] >= 3).all(),
                "Costmap free-space transitions lack direct supporting observations")
    route = read(base / "route.json")
    frozen_route = read(FIXED / "route.json")
    require(route["frozen_route_sha256"] == sha(FIXED / "route.json") and
            all(route[key] == frozen_route[key] for key in ("waypoints_xy_m", "reference_traveled_m",
                                                           "reference_traveled_relative_tolerance")) and
            route["radius_m"] == frozen_route["envelope_radius_m"] and
            route["minimum_margin_m"] == frozen_route["min_margin_m"], "The route or safety margin differs from the fixed input")
    route_xy = np.asarray(route["waypoints_xy_m"])
    guard = MapGuard(costmap, read(base / "model.json"))
    net = min(guard.clearance(a, b) for a, b in zip(route_xy[:-1], route_xy[1:]))
    require(route["status"] == "PASS" and all(route["checks"].values()) and net >= guard.margin
            and abs(net - route["center_clearance_after_radius_lower_m"]) < 1e-10, "The frozen route fails costmap replay")
    stage = audit_readback(base / "tum_patrol.usda", (points, faces), collision, read(survey / "survey.json"), costmap)
    require(stage == read(navigation / "usd_readback.json"), "Reopened base differs from the observed USD ledger")
    return {"depth_frames": len(ledger), "withheld_legacy_depth": len(frozen), "extra_development_depth": len(additional & declared),
            "raw_manifest_sha256": raw_manifest_hash, "engineering_depth_manifest_sha256": sha(depth_manifest),
            "survey_surface_sha256": surface_hash, "costmap_sha256": sha(costmap),
            "map_summary_sha256": map_hash, "observed_map_sha256": observed_hash,
            "state_counts": {name: int((after == i).sum()) for i, name in ((-1, "unknown"), (0, "free"), (1, "occupied"))},
            "route_sha256": sha(base / "route.json"), "planned_clearance_m": net,
            "package_receipt_sha256": sha(base / "package_receipt.json"), "usd_readback_sha256": sha(navigation / "usd_readback.json")}


def check_splats(ply, portable):
    import torch
    from torch.torch_version import TorchVersion

    with torch.serialization.safe_globals([TorchVersion]):
        saved = torch.load(portable, map_location="cpu", weights_only=True, mmap=True)
    arrays = {key: value.detach().numpy() for key, value in saved["splats"].items()}
    count = len(ply)
    require(0 < count <= 1_500_000 and arrays["sh0"].shape == (count, 1, 3)
            and arrays["shN"].shape == (count, 15, 3), "Portable checkpoint lacks full SH3")
    mappings = (
        (tuple("xyz"), arrays["means"]),
        (tuple(f"scale_{n}" for n in range(3)), arrays["scales"]),
        (tuple(f"f_dc_{n}" for n in range(3)), arrays["sh0"].reshape(-1, 3)),
        (tuple(f"f_rest_{n}" for n in range(45)), arrays["shN"].transpose(0, 2, 1).reshape(count, -1)),
        (("opacity",), arrays["opacities"][:, None]),
        (tuple(f"rot_{n}" for n in range(4)), arrays["quats"] / np.linalg.norm(arrays["quats"], axis=1, keepdims=True)),
    )
    fields = []
    for names, values in mappings:
        for name, value in zip(names, values.T, strict=True):
            require(np.isfinite(ply[name]).all(), f"Non-finite Gaussian {name}")
            np.testing.assert_array_equal(ply[name], value)
            fields.append(name)
    return saved["config"], fields


def check_export(run):
    train = run / "train"
    checkpoint = train / "fit/restart.pt"
    model = train / "model"
    identity_path = model / "identity.json"
    identity = read(identity_path)
    receipt = read(train / "receipt.json")
    require((identity["arm"], identity["iteration"], identity["active_sh_degree"], identity["full_coefficient_count"])
            == ("H2", 50_000, 3, 16) and receipt["step"] == 50_000, "Expected final 50k H2 with full SH3")
    restart_hash = verify_hash(checkpoint, identity["checkpoint_sha256"])
    verify_hash(checkpoint, receipt["checkpoint_sha256"])
    identity_hash = verify_hash(identity_path, receipt["model_identity_sha256"])
    portable = model / "train/final.pt"
    portable_hash = verify_hash(portable, identity["portable_checkpoint_sha256"])
    export = model / "export"
    for file, hashed in identity["export_sha256"].items():
        verify_hash(relative_file(export, file), hashed)
    scene_path = export / "scene.json"
    scene = read(scene_path)
    require(scene["units"] == "meters" and scene["world_up"] == [0, 0, 1]
            and scene["world_from_normalized"] == {"center": [0., 0., 0.], "meters_per_unit": 1.}
            and scene["checkpoint"] == "../train/final.pt", "The scene export is not a portable metric model")
    preferred = scene["preferred_model"]
    require((preferred["path"], preferred["sh_degree"], preferred["full_sh"]) == ("gaussians.ply", 3, True),
            "The scene selects an incomplete Gaussian export")
    gaussians = relative_file(export, preferred["path"])
    ply = read_ply(gaussians)
    require(len(ply) == scene["gaussian_count"], "Gaussian PLY count differs from its scene manifest")
    checkpoint_cfg, fields = check_splats(ply, portable)
    size = len(ply)
    del ply
    survey_hash = sha(run / "survey/survey.npz")
    require(checkpoint_cfg["source_cameras_sha256"] == survey_hash and checkpoint_cfg["rasterize_mode"] == "classic"
            and checkpoint_cfg["init_sha256"] == sha(run / "seed/H2.npz"),
            "Portable checkpoint does not bind to this run's regenerated survey and H2 initialization")
    cameras_path = relative_file(export, scene["cameras"])
    with (np.load(cameras_path, allow_pickle=False) as camera,
          np.load(run / "survey/survey.npz", allow_pickle=False) as survey):
        c2w = survey["rgb_c2w"].astype(np.float32)
        np.testing.assert_array_equal(camera["frame_ids"], np.arange(len(c2w)))
        np.testing.assert_array_equal(camera["c2w"], c2w)
        np.testing.assert_array_equal(camera["K"], np.broadcast_to(survey["K"], (len(c2w), 3, 3)))
        np.testing.assert_array_equal(camera["resolution"], [640, 480])
        np.testing.assert_array_equal(scene["capture_corridor"]["training_frame_ids"], survey["train"])
        require(len(survey["train"]) == 362 and len(c2w) == 453, "Unexpected model camera roster")
    cloud = read_ply(relative_file(export, scene["cloud"]))
    with np.load(run / "seed/H2.npz", allow_pickle=False) as seed:
        require(len(cloud) == 60_000, "Unexpected export initialization cloud size")
        np.testing.assert_array_equal(np.column_stack([cloud[name] for name in "xyz"]), seed["points"])
        np.testing.assert_array_equal(np.column_stack([cloud[name] for name in ("red", "green", "blue")]),
                                      np.rint(seed["colors"] * 255).astype(np.uint8))
    evaluate = run / "evaluate"
    evaluation_path = evaluate / "evaluation.json"
    evaluation = read(evaluation_path)
    reopen = read(evaluate / "reopen.json")
    require(evaluation["frames"] == 182 and evaluation["gaussians"] == size
            and all(group["frames"] == 91 for group in evaluation["groups"].values())
            and reopen["checked_exact_checkpoint_fields"] and reopen["matches_checkpoint"]
            and reopen["gaussians"] == size and reopen["full_sh_coefficients_per_channel"] == 16
            and evaluation["inputs_sha256"]["checkpoint"] == restart_hash
            and evaluation["inputs_sha256"]["camera_archives"]["legacy"] == survey_hash,
            "Independent checkpoint render or fixed 182-view evidence is invalid")
    for file, key in (("per_frame.csv", "per_frame_sha256"), ("camera_ledger.json", "camera_ledger_sha256"),
                      ("render.sha256", "render_sha256"), ("reopen.json", "reopen_sha256")):
        verify_hash(evaluate / file, evaluation[key])
    numeric = audit_evaluation(run, evaluation)
    return {**numeric, "iteration": 50_000, "gaussians": size, "full_sh_degree": 3, "initialization_points": len(cloud),
            "full_checkpoint_fields_verified_n": len(fields), "views": 182, "resolution": [640, 480],
            "metrics": evaluation["equal_weight_joint"], "gates": evaluation["gates"],
            "restart_sha256": restart_hash, "portable_checkpoint_sha256": portable_hash,
            "identity_sha256": identity_hash, "scene_sha256": sha(scene_path), "ply_sha256": sha(gaussians),
            "cameras_sha256": sha(cameras_path), "evaluation_sha256": sha(evaluation_path)}
