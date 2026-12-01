"""Capture the validation asset in the real Isaac Sim 5 RTX viewport."""

import asyncio
import hashlib
import json
from pathlib import Path
import traceback

import numpy as np
from PIL import Image

import omni.kit.app
from omni.kit.viewport.utility import capture_viewport_to_file, create_viewport_window
import omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdLux


OUT = Path("/d6")


async def render():
    app = omni.kit.app.get_app()
    try:
        context = omni.usd.get_context()
        usd = OUT / "truck_collision.usda"
        print(f"D6 viewport opening {usd}", flush=True)
        success, message = await context.open_stage_async(str(usd))
        if not success:
            raise RuntimeError(message)
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        camera_path = Sdf.Path("/World/ReviewCamera")
        camera = UsdGeom.Camera.Define(stage, camera_path)
        camera.CreateFocalLengthAttr(25.0)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.02, 100))
        view = Gf.Matrix4d(1).SetLookAt(Gf.Vec3d(8.5, -9.4, 5.1), Gf.Vec3d(0.2, -0.65, 0.85), Gf.Vec3d(0, 0, 1))
        camera.AddTransformOp().Set(view.GetInverse())
        light = UsdLux.DomeLight.Define(stage, "/World/InspectionLight")
        light.CreateIntensityAttr(1200.0)
        window = create_viewport_window(name="Fly2Twin Truck", width=800, height=500, camera_path=camera_path)
        if not window:
            raise RuntimeError("Kit did not create a viewport window")
        vp = window.viewport_api
        vp.resolution = (800, 500)
        print("D6 viewport waiting for rendered frames", flush=True)
        for _ in range(16):
            await app.next_update_async()
        print("D6 viewport scheduling capture", flush=True)
        capture = capture_viewport_to_file(vp, str(OUT / "isaac_viewport.png"))
        path = OUT / "isaac_viewport.png"
        pending = asyncio.ensure_future(capture.wait_for_result())
        observed = None
        for _ in range(320):
            if path.exists() and path.stat().st_size > 4096:
                try:
                    with Image.open(path) as img:
                        observed = np.asarray(img.convert("RGB"))
                except OSError:
                    pass
                if observed is not None:
                    break
            await asyncio.sleep(.25)
        if observed is None:
            raise RuntimeError("viewport capture did not write a readable PNG")
        if observed.shape != (500, 800, 3) or float(observed.std()) < 8:
            raise RuntimeError(f"viewport capture is blank or has unexpected shape {observed.shape}")
        aovs = pending.result() if pending.done() else ["RGB"]
        record = {"status": "PASS", "files": [str(x) for x in aovs], "renderer": "Isaac Sim native RTX",
                  "camera": str(camera_path), "usd_sha256": hashlib.sha256(usd.read_bytes()).hexdigest(),
                  "screen_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "size_bytes": path.stat().st_size,
                  "rgb_shape": list(observed.shape), "rgb_standard_deviation": float(observed.std())}
        (OUT / "screenshot.json").write_text(json.dumps(record, indent=2) + "\n")
        app.post_quit(0)
    except Exception:
        (OUT / "exception.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        app.post_quit(1)


asyncio.ensure_future(render())
