"""Capture the packaged S20 USD with an independent native Isaac Sim RTX viewport."""
import asyncio
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from PIL import Image

import omni.kit.app
from omni.kit.viewport.utility import capture_viewport_to_file, create_viewport_window
import omni.usd
from pxr import Sdf, UsdGeom, Vt

sys.path.insert(0, str(Path(__file__).parent))
from scene_common import ROOT, OUTPUT, get_json, put_json, require, run_kit_task, sha256

WIDTH, HEIGHT = 960, 600


async def run():
    context = omni.usd.get_context()
    success, details = await context.open_stage_async(str(ROOT))
    require(success, details)
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    composition = get_json(OUTPUT / "composition.json")
    views = composition["cameras"]
    snapshots = [
        ("global", "s20_01_overview", "Measured volumetric cutaway, planned route and historical PhysX trace"),
        ("patrol", "s20_02_patrol_area", "Local patrol region, measured obstacles and virtual boundary dashes"),
        ("robot", "s20_03_robot_contact_view", "Authored static initial pose of the Phase VI Burger"),
        ("map", "s20_04_tristate_and_guard", "Phase VI near-floor Free/Occupied/Unknown diagnostic layer"),
        ("lidar", "s20_05_lidar_survey", "Measured LiDAR return positions with enlarged glyphs and height pseudocolor"),
    ]
    receipts = []
    for view, name, note in snapshots:
        set_visibility(stage, "/World/NavigationEvidence/PhaseVICostmap", view == "map")
        set_visibility(stage, "/World/Visual/SurveyPoints", view == "lidar")
        set_visibility(stage, "/World/Visual/MeasuredFloor", view != "lidar")
        set_visibility(stage, "/World/Visual/MeasuredObstacleCutaway", view != "lidar")
        set_visibility(stage, "/World/NavigationEvidence", view != "lidar")
        set_visibility(stage, "/World/DynamicRobot", view != "lidar")
        if view == "lidar":
            style_lidar_points(stage)
        camera = Sdf.Path(views[view])
        viewport = create_viewport_window(f"Fly2Twin S20 {view}", width=WIDTH, height=HEIGHT, camera_path=camera)
        require(viewport is not None, f"Native viewport could not be created for {view}")
        output = OUTPUT / f"{name}.png"
        try:
            api = viewport.viewport_api
            api.resolution = (WIDTH, HEIGHT)
            # Kit application turns can complete while Hydra is still rendering
            # a previous view. Each shot owns its native viewport, and advances
            # the render stream itself before and after a discarded capture.
            await asyncio.wait_for(api.wait_for_rendered_frames(8), timeout=85.)
            require(api.camera_path == camera, f"Incorrect camera on {view}: {api.camera_path}")
            render_product = api.render_product_path
            with tempfile.TemporaryDirectory(prefix="viewport_", dir=OUTPUT) as temp:
                temp = Path(temp)
                await capture_png(api, temp / "warmup.png")
                await asyncio.wait_for(api.wait_for_rendered_frames(3), timeout=25.)
                fresh = temp / output.name
                rgb = await capture_png(api, fresh)
                require(rgb.shape == (HEIGHT, WIDTH, 3) and rgb.std() > 8,
                        f"Invalid or blank RTX screenshot {output.name}, pixels {rgb.shape}, std {rgb.std()}")
                fresh.replace(output)
        finally:
            viewport.destroy()
        receipts.append({"file": output.name, "sha256": sha256(output), "camera_prim": views[view],
                         "width": WIDTH, "height": HEIGHT, "rgb_std": float(rgb.std()), "view": note,
                         "render_product": render_product})
        print(f"Captured {output.name} ({rgb.std():.2f} RGB standard deviation)", flush=True)
    put_json(OUTPUT / "render_receipt.json", {
        "renderer": "Isaac Sim 5.0.0 native Hydra RTX viewport",
        "scene_sha256": sha256(ROOT),
        "overlay_changes": "Ephemeral USD session visibility and LiDAR glyph style only",
        "frame_verification": "New native viewport per view, synchronized Hydra frame callbacks, discarded warm-up capture",
        "shots": receipts,
    })


def style_lidar_points(stage):
    cloud = UsdGeom.Points.Get(stage, "/World/Visual/SurveyPoints")
    returns = np.asarray(cloud.GetPointsAttr().Get())
    height = np.clip((returns[:, 2]+.1)/2.6, 0., 1.)
    palette = np.asarray([[.06, .18, .42], [.02, .56, .57], [.95, .57, .08]], dtype=np.float32)
    rgb = np.column_stack([np.interp(height, [0., .5, 1.], channel) for channel in palette.T])
    cloud.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(Vt.Vec3fArray.FromNumpy(rgb.astype(np.float32)))
    cloud.GetWidthsAttr().Set(Vt.FloatArray.FromNumpy(np.full(len(returns), .055, dtype=np.float32)))


async def capture_png(api, path):
    capture = capture_viewport_to_file(api, str(path))
    await asyncio.wait_for(capture.wait_for_result(), timeout=70.)
    return await read_capture(path)


async def read_capture(path):
    app = omni.kit.app.get_app()
    deadline = time.monotonic() + 20.
    while time.monotonic() < deadline:
        try:
            with Image.open(path) as image:
                return np.asarray(image.convert("RGB"))
        except OSError:
            # Kit can return the capture handle before its file-writer thread flushes the PNG.
            await app.next_update_async()
    raise RuntimeError(f"Kit did not write a decodable PNG at {path}")


def set_visibility(stage, path, visible):
    imageable = UsdGeom.Imageable.Get(stage, path)
    require(imageable, path)
    imageable.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible)


run_kit_task(run, "render")
