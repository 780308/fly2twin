"""Test Isaac Sim 6's standalone Replicator render product before attempting motion."""

import argparse
import hashlib
import json
from pathlib import Path
import traceback

from isaacsim import SimulationApp


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def probe(args):
    app = SimulationApp({
        "headless": True, "width": 320, "height": 240, "window_width": 320, "window_height": 240,
        "renderer": "RealTimePathTracing", "multi_gpu": False, "active_gpu": 0,
        "limit_cpu_threads": 6, "hide_ui": True, "disable_viewport_updates": False,
        "fast_shutdown": False,
        "enable_crashreporter": False, "extra_args": ["--/app/exts/registryEnabled=false"],
    })
    try:
        import carb
        import numpy as np
        import omni.replicator.core as rep
        import omni.usd
        from PIL import Image
        from pxr import Gf, Sdf, UsdGeom, UsdShade

        context = omni.usd.get_context()
        settings = carb.settings.get_settings()
        settings.set("/rtx/sceneDb/textureStreaming/memoryBudget", .05)
        settings.set("/rtx/post/dlss/execMode", 2)
        rep.orchestrator.set_capture_on_play(False)
        report = {"renderer": settings.get("/rtx/rendermode"),
                  "api": "Isaac Sim 6 SimulationApp with explicit Replicator RenderProduct and RGB annotation",
                  "resolution": [320, 240]}

        def initialize_capture(camera, name):
            product = rep.create.render_product(str(camera.GetPath()), (320, 240), name=name)
            rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            rgb.attach(product)
            for _ in range(12):
                app.update()
            return product, rgb

        def take(annotator, name):
            print(f"Capture requested: {name}", flush=True)
            rep.orchestrator.step(delta_time=0.0, pause_timeline=True, rt_subframes=4, wait_for_render=True)
            payload = annotator.get_data()
            if isinstance(payload, dict):
                payload = payload.get("data")
            image = np.asarray(payload)
            if image.shape[:2] != (240, 320) or image.ndim != 3 or image.shape[-1] < 3:
                raise RuntimeError(f"Invalid native RGB result {name}: {image.shape}")
            image = image[..., :3].copy()
            png = args.output / f"{name}.png"
            Image.fromarray(image).save(png)
            print(f"Captured {name}: std={image.std():.2f}", flush=True)
            report[name] = {"sha256": digest(png), "rgb_std": float(image.std())}
            return image

        def close_capture(product, rgb):
            rgb.detach(product)
            product.destroy()
            for _ in range(3):
                app.update()

        stage = context.get_stage()
        cube = UsdGeom.Cube.Define(stage, "/World/PositiveControl")
        cube.CreateSizeAttr(1.4)
        move = cube.AddTranslateOp()
        move.Set(Gf.Vec3d(0., 0., -3.))
        material = UsdShade.Material.Define(stage, "/World/RedControl")
        shader = UsdShade.Shader.Define(stage, "/World/RedControl/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.9, .06, .02))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
        camera = UsdGeom.Camera.Define(stage, "/World/ControlCamera")
        product, rgb = initialize_capture(camera, "native_cube_control")
        centered = take(rgb, "cube_center")
        move.Set(Gf.Vec3d(1.3, 0., -3.))
        shifted = take(rgb, "cube_shifted")
        cube_delta = float((np.max(abs(centered.astype(float)-shifted), axis=2) > 12).mean())
        if cube_delta < .05:
            raise RuntimeError(f"Positive control did not follow the authored move ({cube_delta:.4f})")
        report["cube_motion_changed_fraction"] = cube_delta
        (args.output / "control_receipt.json").write_text(json.dumps(report, indent=2) + "\n")
        close_capture(product, rgb)

        if args.control_only:
            return
        source = args.package / "tum_gaussian_patrol.usda"
        if not context.open_stage(str(source)):
            raise RuntimeError("Could not open native T2 package")
        stage = context.get_stage()
        prim = stage.GetPrimAtPath("/World/Visual/PhaseIXGaussian")
        centers = prim.GetAttribute("positions").Get()
        if (prim.GetTypeName(), len(centers), prim.GetAttribute("radiance:sphericalHarmonicsDegree").Get()) != (
                "ParticleField3DGaussianSplat", 906517, 3):
            raise RuntimeError("Native full-count SH3 payload missing")
        if UsdGeom.Imageable.Get(stage, "/World/RealRoom/Surface").ComputeVisibility() != UsdGeom.Tokens.invisible:
            raise RuntimeError("Measured TSDF should remain hidden for particle A/B control")
        selected = json.loads(args.camera.read_text())
        pose = np.array(selected["pose_camera_to_world_optical"]) @ np.diag([1., -1., -1., 1.])
        stage.SetEditTarget(stage.GetSessionLayer())
        camera = UsdGeom.Camera.Define(stage, "/World/TUMSurveyCamera")
        camera.CreateHorizontalApertureAttr(36.)
        camera.CreateVerticalApertureAttr(27.)
        camera.CreateFocalLengthAttr(selected["focal_mm_at_36mm_aperture"])
        camera.CreateClippingRangeAttr(Gf.Vec2f(.015, 30.))
        camera.AddTransformOp().Set(Gf.Matrix4d(*pose.T.ravel().tolist()))
        product, rgb = initialize_capture(camera, "native_gaussian_control")
        imageable = UsdGeom.Imageable(prim)
        imageable.MakeInvisible()
        off = take(rgb, "gaussian_hidden")
        imageable.MakeVisible()
        on = take(rgb, "gaussian_visible")
        delta = float((np.max(abs(off.astype(float)-on), axis=2) > 12).mean())
        report.update({"status": "PASS" if delta >= .15 else "FAIL", "gaussian_changed_fraction": delta,
                       "particle_count": len(centers), "sh_degree": 3, "source_camera": selected["survey_frame"],
                       "stage_sha256": digest(source), "gaussian_layer_sha256": digest(args.package / "gaussian_visual.usdc")})
        (args.output / "probe_receipt.json").write_text(json.dumps(report, indent=2) + "\n")
        close_capture(product, rgb)
        if delta < .15:
            raise RuntimeError(f"Gaussian visibility control did not change enough native pixels ({delta:.4f})")
    except BaseException:
        (args.output / "probe_exception.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("camera", type=Path)
    parser.add_argument("--control-only", action="store_true")
    probe(parser.parse_args())
