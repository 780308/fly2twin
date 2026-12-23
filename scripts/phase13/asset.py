"""Make one independent USD asset and verify the resolved data, including the actual atlas."""
import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from pxr import Usd, UsdPhysics

from scripts.phase8.scene.build_room import open_tsdf
from scripts.phase9.navigation.package import tum_collision
from scripts.phase9.review_completion.audit_assets import stage_physics
from scripts.phase10.audit.reopen_assets import usd_stage
from scripts.phase10.display.layout import tile
from scripts.phase10.display.package import build
from scripts.phase12.appearance import open_survey, open_layout, read_rgb, write_rgb
from scripts.phase12.appearance_package import base_assets, check_collision, check_shader
from scripts.phase12.runtime import read, sha, write
from .mesh import Mesh


def verify(run, raw, arm, save=False):
    started = perf_counter()
    survey = open_survey(run, raw)
    layout = open_layout(run, survey)
    base, initial = base_assets(run)
    out = run / arm
    package = out / "scene"
    receipt = read(package / "package_receipt.json")
    for name, expected in receipt["sha256"].items():
        if Path(name).name != name or sha(package / name) != expected:
            raise ValueError(f"Asset was modified: {name}")
    for name, expected in initial["sha256"].items():
        if name != "survey_visual.usdc" and receipt["sha256"][name] != expected:
            raise ValueError(f"Physical component changed: {name}")

    stage, surface, points, faces, texture, dependencies = usd_stage(package / "scene.usda")
    reference = Usd.Stage.Open(str(base / "tum_patrol.usda"))
    physics = stage_physics(stage)
    if not physics or physics != stage_physics(reference) or surface.GetPrim().HasAPI(UsdPhysics.CollisionAPI):
        raise ValueError("The appearance changed the physics")
    material = check_shader(stage, surface, texture)
    mesh = run / "survey/registered_rgbd_tsdf.ply"
    if sha(mesh) != layout["mesh_sha256"] or receipt["layout_sha256"] != layout["layout_sha256"]:
        raise ValueError("Layout refers to a different mesh")
    xyz, _, _, triangles = open_tsdf(mesh)
    np.testing.assert_array_equal(points, xyz)
    np.testing.assert_array_equal(faces, triangles)
    with np.load(run / "layout/layout.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["faces"], faces)
        np.testing.assert_array_equal(texture["uv"], data["uv"].reshape(-1, 2))
        np.testing.assert_array_equal(data["selected"], [r["frame"] for r in layout["selected"]])
    grid = run / "navigation/map/observed_free_map.npz"
    with np.load(grid, allow_pickle=False) as evidence:
        fp, ff, op, of = tum_collision(mesh, evidence)
    collisions = check_collision(stage, ((fp, ff), (op, of)))
    atlas = run / ("layout/rgb.png" if arm == "A" else "sources/H2_atlas.png")
    if Path(texture["path"]) != package / "appearance.png" or texture["sha256"] != sha(atlas):
        raise ValueError("Unexpected appearance atlas or shader")
    image = read_rgb(package / "appearance.png", 4096, 4096)
    sources = []
    for item in layout["selected"]:
        i = item["frame"]
        left, top, w, h = tile(item["slot"])
        if i not in survey.train_set:
            raise ValueError("Texture source is not a training frame")
        photo = raw / survey.rows[i]["rgb"] if arm == "A" else run / "sources/H2" / f"{i:03d}.png"
        patch = cv2.resize(read_rgb(photo), (w, h), interpolation=cv2.INTER_AREA)
        padded = cv2.copyMakeBorder(patch, 2, 2, 2, 2, cv2.BORDER_REPLICATE)
        np.testing.assert_array_equal(image[top-2:top+h+2, left-2:left+w+2], padded)
        sources.append({"frame": i, "slot": item["slot"], "sha256": sha(photo)})
    before = perf_counter()
    sensor = Mesh(package / "scene.usda")
    loaded = perf_counter()
    i = int(survey.train[0])
    rgb, z, _ = sensor(survey.rgb_poses[i], survey.K, 640, 480)
    ready = perf_counter()
    if not np.isfinite(z).all() or not np.any(z > 0) or rgb.std() < 1:
        raise ValueError("Invalid first image")
    result = dict(status="PASS", route=arm, model=sha(run/"train/model/export/gaussians.ply") if arm=="B" else None,
                  vertices=len(xyz), faces=len(faces), scene="scene/scene.usda", meters_per_unit=1,
                  axes="Z up, right handed", engine_from_world=np.eye(4).tolist(), depth="visual mesh optical z, m",
                  geometry=sha(mesh), layout=layout["layout_sha256"], atlas=sha(atlas), material=material,
                  observed_map=sha(grid), costmap=sha(package/"costmap.npz"), collision=collisions,
                  physics_prims=len(physics), dependencies=dependencies, sources=sources,
                  robot={"radius_m":.134, "height_m":.19125}, survey_sha256=sha(run/"survey/protocol.json"),
                  first=dict(train=i, K=survey.K.tolist(), c2w=survey.rgb_poses[i].tolist(), backend=sensor.backend,
                             valid=int((z>0).sum()), pixels=z.size, load_s=loaded-before, first_s=ready-loaded),
                  seconds=ready-started)
    if save:
        write_rgb(out / "first.png", rgb)
        np.save(out / "first_z_m.npy", z)
        write(out / "readback.json", result)
    else:
        prior = read(out / "readback.json")
        for key in result.keys() - {"seconds", "first"}:
            if result[key] != prior[key]:
                raise ValueError(f"Readback mismatch for {key}")
        np.testing.assert_array_equal(rgb, read_rgb(out / "first.png"))
        np.testing.assert_allclose(z, np.load(out / "first_z_m.npy"), atol=1e-5)
    print(f"{arm}: {len(faces)} faces, {len(sources)} checked sources, first view {result['first']['valid']} pixels")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=["A", "B"])
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    if not args.verify:
        base, _ = base_assets(args.run)
        atlas = args.run / ("layout/rgb.png" if args.arm == "A" else "sources/H2_atlas.png")
        build(base, args.run / "layout/layout.npz", atlas, args.run / args.arm / "scene")
    verify(args.run, args.raw, args.arm, not args.verify)

