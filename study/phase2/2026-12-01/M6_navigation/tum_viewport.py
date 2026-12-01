"""Open the composed Gaussian USD in Isaac's RTX viewport at a fixed held-out RGB camera."""

import asyncio
import hashlib
import json
import os
from pathlib import Path
import traceback

import numpy as np
from PIL import Image

import omni.kit.app
from omni.kit.viewport.utility import capture_viewport_to_file, create_viewport_window
import omni.usd
from pxr import Gf, Sdf, UsdGeom


RUN = Path("/m6")
OUTPUT = Path("/m6_viewport")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


async def run():
    try:
        app = omni.kit.app.get_app()
        context = omni.usd.get_context()
        source = RUN / "isaac_gaussian/tum_metric_navigation.usda"
        ok, error = await context.open_stage_async(str(source))
        if not ok:
            raise RuntimeError(error)
        print(f"Loaded complete Gaussian stage {source}", flush=True)
        stage = context.get_stage()
        show = stage.GetPrimAtPath("/World/Visual/SurveyGaussians")
        assert show and str(show.GetTypeName()) == "ParticleField3DGaussianSplat"
        stage.SetEditTarget(stage.GetSessionLayer())
        survey = np.load(RUN / "survey/survey.npz")
        selected = int(survey["holdout"][len(survey["holdout"]) // 2])
        optical = survey["rgb_c2w"][selected]
        usd_camera_from_optical = np.diag([1, -1, -1, 1])
        pose = optical @ usd_camera_from_optical
        camera_path = Sdf.Path("/World/HeldoutCamera")
        cam = UsdGeom.Camera.Define(stage, camera_path)
        cam.CreateClippingRangeAttr(Gf.Vec2f(.025, 50.))
        width, height = 640, 480
        # 4:3 sensor with average 525px focal length and centred RGB principal point.
        focal, horizontal_aperture = 32.8125, 40.0
        cam.CreateHorizontalApertureAttr(horizontal_aperture)
        cam.CreateVerticalApertureAttr(horizontal_aperture * height / width)
        cam.CreateFocalLengthAttr(focal)
        cam.AddTransformOp().Set(Gf.Matrix4d(*pose.T.ravel().tolist()))
        window = create_viewport_window(name="Fly2Twin TUM held-out Gaussian", width=width, height=height,
                                        camera_path=camera_path)
        if window is None:
            raise RuntimeError("Could not create the native RTX viewport")
        print(f"Native RTX viewport uses hold-out camera {selected}", flush=True)
        vp = window.viewport_api
        vp.resolution = (width, height)
        for _ in range(30):
            await app.next_update_async()
        output = OUTPUT / "tum_gaussian_rtx.png"
        print(f"Capturing {output}", flush=True)
        capture = capture_viewport_to_file(vp, str(output))
        pending = asyncio.ensure_future(capture.wait_for_result())
        await asyncio.wait_for(pending, timeout=55.)
        with Image.open(output) as image:
            rgb = np.asarray(image.convert("RGB"))
        if rgb.shape != (height, width, 3) or rgb.std() < 8:
            raise RuntimeError("Gaussian RTX screenshot was blank or invalid")
        record = dict(status="PASS", renderer="Isaac Sim 6 native RTX, ParticleField3DGaussianSplat",
                      scene_sha256=digest(source), png_sha256=digest(output), frame_id=selected,
                      dimensions=[width, height], rgb_std=float(rgb.std()))
        (OUTPUT / "receipt.json").write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record), flush=True)
        os._exit(0)
    except Exception:
        (OUTPUT / "exception.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        os._exit(1)


asyncio.ensure_future(run())
