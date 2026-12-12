"""Test Isaac Sim 6's standalone Replicator render product before attempting motion."""

import argparse
import hashlib
import json
from pathlib import Path
import traceback
import time

from isaacsim import SimulationApp


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def probe(args):
    app = SimulationApp({
        "headless": not args.windowed, "width": 320, "height": 240, "window_width": 320, "window_height": 240,
        "renderer": args.renderer, "multi_gpu": False, "active_gpu": 0,
        "limit_cpu_threads": 6, "hide_ui": not args.windowed, "disable_viewport_updates": False,
        "fast_shutdown": True,
        "enable_crashreporter": False, "extra_args": ["--/app/exts/registryEnabled=false", "--/app/renderer/skipWhileMinimized=false",
            "--/renderer/asyncInit=false", "--/renderer/gpuEnumeration/glInterop/enabled=false",
            "--/rtx/hydra/supportMultiTickRate=false", "--/log/file=/results/engine.log"],
    })
    try:
        import carb
        import numpy as np
        import omni.replicator.core as rep
        import omni.usd
        from PIL import Image
        from pxr import Gf, Sdf, UsdGeom, UsdShade, UsdLux

        context = omni.usd.get_context()
        settings = carb.settings.get_settings()
        settings.set("/rtx/pathtracing/spp", 1)
        settings.set("/rtx/pathtracing/totalSpp", 8)
        settings.set("/rtx/sceneDb/textureStreaming/memoryBudget", .05)
        settings.set("/rtx/post/dlss/execMode", 2)
        print("Hydra engines before attach", context.get_attached_hydra_engine_names(), flush=True)
        if "rtx" not in context.get_attached_hydra_engine_names():
            omni.usd.create_hydra_engine("rtx", context)
        print("Hydra engines after attach", context.get_attached_hydra_engine_names(), flush=True)
        rep.orchestrator.set_capture_on_play(False)
        report = {"renderer": settings.get("/rtx/rendermode"),
                  "api": "native active viewport" if args.viewport else "native swapchain" if args.swapchain else "Isaac Sim 6 Replicator RenderProduct RGB",
                  "resolution": [320, 240]}

        def initialize_capture(camera, name):
            product = rep.create.render_product(str(camera.GetPath()), (320, 240), name=name)
            rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            rgb.attach([product])
            if args.swapchain or args.viewport:
                from omni.kit.viewport.utility import get_active_viewport
                viewport = get_active_viewport()
                viewport.camera_path = camera.GetPath()
                viewport.resolution = (320, 240)
            for _ in range(200):
                app.update()
                time.sleep(.02)
            return product, rgb

        def take(annotator, name):
            print(f"Capture requested: {name}", flush=True)
            for _ in range(48):
                app.update()
                time.sleep(.025)
            if args.viewport:
                import asyncio
                from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
                png = args.output / f"{name}.png"
                viewport = get_active_viewport()
                cap = capture_viewport_to_file(viewport, str(png))
                task = asyncio.ensure_future(cap.wait_for_result())
                deadline = time.monotonic() + 120
                while time.monotonic() < deadline:
                    app.update()
                    time.sleep(.02)
                    if task.done() and png.exists():
                        task.result()
                        with Image.open(png) as opened:
                            image = np.asarray(opened.convert("RGB")).copy()
                        break
                else:
                    raise RuntimeError(f"Viewport did not deliver {name}")
                report[name] = {"sha256": digest(png), "rgb_std": float(image.std()), "shape": list(image.shape),
                                "viewport_camera": str(viewport.camera_path), "viewport_product": str(viewport.render_product_path)}
                return image
            if args.swapchain:
                import omni.renderer_capture
                png = args.output / f"{name}.png"
                capture = omni.renderer_capture.acquire_renderer_capture_interface()
                capture.capture_next_frame_swapchain(str(png))
                for _ in range(400):
                    app.update()
                    time.sleep(.025)
                    if png.is_file():
                        try:
                            with Image.open(png) as opened:
                                image = np.asarray(opened.convert("RGB")).copy()
                            break
                        except OSError:
                            pass
                else:
                    raise RuntimeError(f"Swapchain did not produce {name}")
                report[name] = {"sha256": digest(png), "rgb_std": float(image.std()), "shape": list(image.shape)}
                return image
            shapes = []
            for attempt in range(12):
                rep.orchestrator.step(rt_subframes=4, wait_for_render=True)
                payload = annotator.get_data()
                image = np.asarray(payload.get("data") if isinstance(payload, dict) else payload)
                shapes.append(list(image.shape))
                (args.output / f"{name}_shapes.json").write_text(json.dumps(shapes))
                if image.ndim == 3 and image.shape[:2] == (240, 320) and image.shape[2] >= 3:
                    break
                for _ in range(20):
                    app.update()
                    time.sleep(.05)
            else:
                raise RuntimeError(f"No valid native RGB for {name} after {len(shapes)} samples: {shapes}")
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
        UsdLux.DomeLight.Define(stage, "/World/ControlLight").CreateIntensityAttr(450.)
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
        if args.calibrated_field:
            import sys
            sys.path.insert(0, "/scripts/phase10/display")
            from field_views import check
            check(args, app, context, initialize_capture, take, close_capture, report)
            return
        source = args.package / "tum_gaussian_patrol.usda"
        if not context.open_stage(str(source)):
            raise RuntimeError("Could not open native T2 package")
        app.reset_render_settings()
        stage = context.get_stage()
        prim = stage.GetPrimAtPath("/World/Visual/PhaseIXGaussian")
        centers = prim.GetAttribute("positions").Get()
        if (prim.GetTypeName(), len(centers), prim.GetAttribute("radiance:sphericalHarmonicsDegree").Get()) != (
                "ParticleField3DGaussianSplat", args.count, 3):
            raise RuntimeError("Native full-count SH3 payload missing")
        if UsdGeom.Imageable.Get(stage, "/World/RealRoom/Surface").ComputeVisibility() != UsdGeom.Tokens.invisible:
            raise RuntimeError("Measured TSDF should remain hidden for particle A/B control")
        selected = json.loads(args.camera.read_text())
        pose = np.array(selected["pose_camera_to_world_optical"]) @ np.diag([1., -1., -1., 1.])
        stage.SetEditTarget(stage.GetSessionLayer())
        if args.explicit_material:
            material = UsdShade.Material.Define(stage, "/World/Looks/ProbeParticleField")
            shader = UsdShade.Shader.Define(stage, "/World/Looks/ProbeParticleField/Shader")
            shader.SetSourceAsset(Sdf.AssetPath("ParticleFieldEmissive.mdl"), "mdl")
            shader.SetSourceAssetSubIdentifier("ParticleFieldEmissive", "mdl")
            shader.CreateInput("emission_intensity", Sdf.ValueTypeNames.Float).Set(1.)
            material.CreateSurfaceOutput("mdl").ConnectToSource(shader.CreateOutput("out", Sdf.ValueTypeNames.Token))
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
            report["explicit_material"] = "ParticleFieldEmissive, emission_intensity=1"
        UsdLux.DomeLight.Define(stage, "/World/ProbeFill").CreateIntensityAttr(375.)
        camera = UsdGeom.Camera.Define(stage, "/World/TUMSurveyCamera")
        camera.CreateHorizontalApertureAttr(36.)
        camera.CreateVerticalApertureAttr(27.)
        camera.CreateFocalLengthAttr(selected["focal_mm_at_36mm_aperture"])
        camera.CreateClippingRangeAttr(Gf.Vec2f(.015, 30.))
        camera.AddTransformOp().Set(Gf.Matrix4d(*pose.T.ravel().tolist()))
        product, rgb = initialize_capture(camera, "native_gaussian_control")
        imageable = UsdGeom.Imageable(prim)
        imageable.MakeInvisible()
        original_surface = UsdGeom.Imageable.Get(stage, "/World/RealRoom/Surface")
        original_surface.MakeVisible()
        take(rgb, "same_camera_measured_surface")
        original_surface.MakeInvisible()
        off = take(rgb, "gaussian_hidden")
        imageable.MakeVisible()
        on = take(rgb, "gaussian_visible")
        delta = float((np.max(abs(off.astype(float)-on), axis=2) > 12).mean())
        report.update({"status": "PASS" if delta >= .15 else "FAIL", "gaussian_changed_fraction": delta,
                       "particle_count": len(centers), "sh_degree": 3, "source_camera": selected["survey_frame"],
                       "stage_sha256": digest(source), "gaussian_layer_sha256": digest(args.package / "gaussian_visual.usdc")})
        (args.output / "probe_receipt.json").write_text(json.dumps(report, indent=2) + "\n")
        close_capture(product, rgb)
        if args.film and delta >= .15:
            import runpy
            import sys
            sys.path.insert(0, "/scripts/phase6/dynamics")
            runpy.run_path("/scripts/phase9/navigation/run.py")
            while app.is_running() and not (args.output / "capture_receipt.json").is_file():
                app.update()
                if (args.output / "phase9_exception.txt").exists():
                    raise RuntimeError((args.output / "phase9_exception.txt").read_text())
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
    parser.add_argument("--resident-sequence", action="store_true")
    parser.add_argument("--calibrated-field", action="store_true")
    parser.add_argument("--control-only", action="store_true")
    parser.add_argument("--windowed", action="store_true")
    parser.add_argument("--swapchain", action="store_true")
    parser.add_argument("--viewport", action="store_true")
    parser.add_argument("--renderer", choices=("RealTimePathTracing", "PathTracing"), default="RealTimePathTracing")
    parser.add_argument("--explicit-material", action="store_true")
    parser.add_argument("--film", action="store_true")
    parser.add_argument("--count", type=int, default=906517)
    probe(parser.parse_args())
