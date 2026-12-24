"""Mount a completed visual reconstruction on the common guarded rig. Never refit the ground."""
from pathlib import Path
from time import perf_counter
import argparse
import shutil

import cv2
import numpy as np
from pxr import UsdPhysics

from scripts.phase8.scene.build_room import open_tsdf, write_surface
from scripts.phase9.review_completion.audit_assets import stage_physics
from scripts.phase10.audit.reopen_assets import usd_stage
from scripts.phase10.display.layout import tile
from scripts.phase10.display.package import build
from scripts.phase12.appearance import read_rgb, open_layout, open_survey
from scripts.phase12.appearance_package import check_shader
from scripts.phase12.runtime import files, fingerprint, read, sha, write
from scripts.phase13.mesh import Mesh
from scripts.phase13.onboard import K, BASE_FROM_CAMERA, poses
from scripts.phase13.wheel_probe import verify

VISUAL = {"appearance.png", "survey_visual.usdc"}


def scaffold(source, drive, world, out):
    """The only use of the old USD. Copy the non-visual bytes validated by the actual drive."""
    report = read(drive/"record.json")
    status = verify(source, drive/"drive")
    if report["physical"] != status or status["status"] != "PASS":
        raise ValueError("A valid independent wheel run is required")
    stage, _, _, _, _, dependencies = usd_stage(source/"scene.usda")
    inspected = read(drive/"drive/physics_validation.json")["stage_assets_sha256"]
    if read(source/"package_receipt.json")["sha256"] != inspected:
        raise ValueError("Released physics package differs from the drive")
    chosen = {k: v for k, v in inspected.items() if k not in VISUAL | {"scene.usda"}}
    for key, value in chosen.items():
        if Path(key).name != key or sha(source/key) != value:
            raise ValueError("Invalid physics dependency")
        shutil.copyfile(source/key, out/key)
    stack = {k: v for k, v in dependencies.items() if k not in VISUAL}
    motion = read(drive/"requests.json")
    tracks = {r["tick"]: r for r in poses(drive/"drive")}
    for frame in motion["frames"]:
        actual = tracks[frame["tick"]]
        np.testing.assert_array_equal(actual["c2w"], frame["c2w"])
        np.testing.assert_array_equal(actual["K"], K)
    if len(motion["frames"]) != 9 or report["camera"]["cameras_sha256"] != sha(drive/"requests.json"):
        raise ValueError("Wrong trajectory binding")
    shutil.copyfile(drive/"requests.json", out/"motion.json")
    write(out/"rig.json", dict(sha256=chosen, scene="icl", stage_dependencies=stack,
          registration_sha256=sha(world), world_from_global=read(world)["world_from_global"],
          base_from_camera=BASE_FROM_CAMERA.tolist(), motion_sha256=sha(out/"motion.json"),
          physics=fingerprint(stage_physics(stage)), trajectory=status["hashes"]["trajectory_tum_patrol.csv"],
          body_poses=status["hashes"]["rigid_link_poses.jsonl"], record=sha(drive/"record.json"),
          contacts=status["hashes"]["contacts_tum_patrol.csv"], signed=sha(source/"package_receipt.json")))


def mount(model, rig, out):
    """This process handles no raw photos, only final visual geometry and the attested rig."""
    doc = read(rig/"rig.json")
    base = out/"base"
    base.mkdir()
    for name, expected in doc["sha256"].items():
        if sha(rig/name) != expected:
            raise ValueError("Modified rig")
        shutil.copyfile(rig/name, base/name)
    geom = model/"survey/registered_rgbd_tsdf.ply"
    write_surface(base/"survey_visual.usdc", *open_tsdf(geom))
    receipt = dict(scene="icl", stage="tum_patrol.usda", sha256=files(base),
                   survey_surface_sha256=sha(geom), fixed_physical_rig_sha256=sha(rig/"rig.json"),
                   visual_only=True, group=read(model/"audit.json")["group"])
    write(base/"package_receipt.json", receipt)
    build(base, model/"layout/layout.npz", model/"layout/rgb.png", out/"scene")
    # base is a transient copy in this private output. Only the complete relative package is a product.
    shutil.rmtree(base)


def reopen(model, raw, package, rig, out):
    start = perf_counter()
    survey = open_survey(model, raw)
    layout = open_layout(model, survey)
    receipts = read(package/"package_receipt.json")
    locked = read(rig/"rig.json")
    for key, digest in receipts["sha256"].items():
        if sha(package/key) != digest:
            raise ValueError(f"Changed asset {key}")
    if receipts["fixed_physical_rig_sha256"] != sha(rig/"rig.json"):
        raise ValueError("Unregistered rig")
    for name, value in locked["sha256"].items():
        if sha(package/name) != value:
            raise ValueError("The shared scaffold changed")
    stage, surf, xyz, faces, tex, deps = usd_stage(package/"scene.usda")
    physical = stage_physics(stage)
    if (not physical or fingerprint(physical) != locked["physics"] or surf.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
            or {n: v for n, v in deps.items() if n not in VISUAL} != locked["stage_dependencies"]):
        raise ValueError("Composed dependencies or physics changed")
    shader = check_shader(stage, surf, tex)
    mesh = model/"survey/registered_rgbd_tsdf.ply"
    x, _, _, f = open_tsdf(mesh)
    np.testing.assert_array_equal(x, xyz)
    np.testing.assert_array_equal(f, faces)
    if not sha(mesh) == layout["mesh_sha256"] == receipts["survey_surface_sha256"]:
        raise ValueError("Detached visual mesh")
    if (Path(tex["path"]) != package/"appearance.png" or tex["sha256"] != layout["atlas_sha256"]
            or receipts["layout_sha256"] != layout["layout_sha256"]):
        raise ValueError("Different UV or atlas")
    with np.load(model/"layout/layout.npz", allow_pickle=False) as uv:
        np.testing.assert_array_equal(uv["faces"], f)
        np.testing.assert_array_equal(uv["uv"].reshape(-1, 2), tex["uv"])
        np.testing.assert_array_equal(uv["selected"], [r["frame"] for r in layout["selected"]])
    atlas = read_rgb(package/"appearance.png", 4096, 4096)
    for row in layout["selected"]:
        left, top, w, h = tile(row["slot"])
        photo = survey.rgb(row["frame"], w, h)
        patch = cv2.copyMakeBorder(photo, 2, 2, 2, 2, cv2.BORDER_REPLICATE)
        np.testing.assert_array_equal(patch, atlas[top-2:top+h+2, left-2:left+w+2])
    before = perf_counter()
    sensor = Mesh(package/"scene.usda")
    loaded = perf_counter()
    rgb, z, _ = sensor(survey.rgb_poses[0], K, 640, 480)
    ready = perf_counter()
    if rgb.shape != (480,640,3) or not np.isfinite(z).all() or not (z > 0).any():
        raise ValueError("No first image")
    write(out/"reopen.json", dict(status="PASS", group=receipts["group"], model=sha(mesh),
          atlas=tex["sha256"], slots=len(layout["selected"]), layout=layout["layout_sha256"], shader=shader,
          rig_sha256=sha(rig/"rig.json"), physics=locked["physics"], dependencies=deps, physical_prims=len(physical),
          trajectory=locked["trajectory"], motion=locked["motion_sha256"], world=locked["registration_sha256"],
          elapsed_s=ready-start, load_s=loaded-before, first_s=ready-loaded, valid=int((z > 0).sum())))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    cli = argparse.ArgumentParser()
    commands = cli.add_subparsers(required=True)
    for action in (scaffold, mount, reopen):
        sub = commands.add_parser(action.__name__)
        sub.set_defaults(action=action)
        for field in action.__code__.co_varnames[:action.__code__.co_argcount]:
            sub.add_argument(field, type=Path)
    parsed = vars(cli.parse_args())
    parsed.pop("action")(**parsed)
