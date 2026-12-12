"""Native TUM film at the surveyed cameras used by the engineering comparison."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from omni.kit.viewport.utility import create_viewport_window
from pxr import Sdf, UsdGeom

from camera import Surface, capture, lights, subject_projection


class SurveyFilm:
    def __init__(self, stage, config, output, shots):
        stage.SetEditTarget(stage.GetSessionLayer())
        UsdGeom.Xform.Define(stage, "/World/PhaseVIIIPresentation")
        lights(stage)
        self.camera = UsdGeom.Camera.Define(stage, "/World/PhaseVIIIPresentation/Survey")
        self.width, self.height = config["capture_size_px"]
        self.camera.CreateHorizontalApertureAttr(36.)
        self.camera.CreateVerticalApertureAttr(36. * self.height / self.width)
        self.camera.CreateClippingRangeAttr((.015, 30.))
        self.transform = self.camera.AddTransformOp()
        self.viewport = create_viewport_window("TUM engineering patrol", width=self.width, height=self.height,
                                               camera_path=Sdf.Path(self.camera.GetPath()))
        self.viewport.viewport_api.resolution = (self.width, self.height)
        self.directory = Path(output) / "frames"
        self.directory.mkdir()
        self.surface = Surface(stage)
        self.gaussian = stage.GetPrimAtPath("/World/Visual/PhaseIXGaussian")
        self.shots = shots
        self.previous = None

    async def capture_at(self, frame, index):
        shot = next(shot for shot in reversed(self.shots) if shot["first_tick"] <= frame.tick)
        optical = np.array(shot["pose_camera_to_world_optical"])
        eye = optical[:3, 3]
        target = eye + optical[:3, 2]
        cut = self.previous != shot["survey_frame"]
        self.previous = shot["survey_frame"]
        result = await capture(self.camera, self.transform, self.viewport, self.directory / f"{index:06}.png",
                               self.width, self.height, (eye, target), shot["focal_mm_at_36mm_aperture"],
                               6 if cut else 1, up=-optical[:3, 1])
        if index == 0 and self.gaussian:
            control = {}
            layer = UsdGeom.Imageable(self.gaussian)
            pictures = []
            for visible in (False, True):
                if visible:
                    layer.MakeVisible()
                else:
                    layer.MakeInvisible()
                name = "visible" if visible else "hidden"
                path = self.directory.parent / f"native_gaussian_{name}.png"
                receipt = await capture(self.camera, self.transform, self.viewport, path,
                                        self.width, self.height, (eye, target), shot["focal_mm_at_36mm_aperture"],
                                        8, up=-optical[:3, 1])
                with Image.open(path) as image:
                    pictures.append(np.asarray(image.convert("RGB"), dtype=float))
                control[name] = receipt["sha256"]
            with Image.open(self.directory / "000000.png") as image:
                start = np.asarray(image.convert("RGB"), dtype=float)
            fraction = float((np.abs(pictures[1]-pictures[0]).max(axis=2) > 12).mean())
            error = float(np.abs(start-pictures[1]).mean())
            passed = fraction >= .15 and error < 14.
            control.update(changed_fraction=fraction, initial_to_visible_mae=error,
                           tick=frame.tick, gaussian_count=len(self.gaussian.GetAttribute("positions").Get()),
                           passed=passed)
            (self.directory.parent/"native_visibility_receipt.json").write_text(json.dumps(control,indent=2)+"\n")
            if not passed:
                raise ValueError(f"First motion frame did not show the full Gaussian layer: {control}")
        look = frame.state["pose"][:3]
        result.update(shot=f"survey_{self.previous}", shot_cut=cut, survey_frame=self.previous,
                      room_mesh_hits_before_robot_center_m=self.surface.intersections(eye, look + [0., 0., .095]),
                      robot_center_ndc=subject_projection(result, look))
        return result

    def close(self):
        self.viewport.destroy()
