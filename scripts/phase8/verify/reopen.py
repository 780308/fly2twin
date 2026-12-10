"""Reopen the shipped composition in a fresh CPU Kit process and rerun a short loop."""
import asyncio
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import omni.kit.app
import omni.physx
import omni.usd
from pxr import UsdGeom, UsdPhysics

SCRIPTS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SCRIPTS / "phase6/dynamics"), str(SCRIPTS / "phase6/scenes")]
from runner import CaseRun
from safety import MapGuard
from telemetry import sha, write_csv

ROBOT = "/World/DynamicRobot"
BODY_PARTS = {
    "Base": "Chassis", "LeftWheel": "Tire", "RightWheel": "Tire", "Support0": "Ball",
}
OUTPUT = Path("/audit")


def require(condition, message):
    if not condition:
        raise ValueError(message)


class ReopenRun(CaseRun):
    """Use the original feedback controller and interrogate solved links after each tick."""

    def install(self):
        super().install()
        self.body_views = {name: self.sim_view.create_rigid_body_view(f"{ROBOT}/{name}") for name in BODY_PARTS}
        require(all(view.count == 1 for view in self.body_views.values()), "Unexpected solved links")
        self.samples = []
        self.sample_poses()

    def step(self, command=(0., 0.), phase="hold", leg=-1, brake=False):
        keep_running = super().step(command, phase, leg, brake)
        self.sample_poses()
        return keep_running

    def sample_poses(self):
        omni.physx.get_physx_interface().update_transformations(False, True, False, False)
        cache = UsdGeom.XformCache()
        row = {"tick": self.tick, "t_s": self.tick * self.dt}
        base_prim = self.stage.GetPrimAtPath(f"{ROBOT}/Base")
        base_inverse = cache.GetLocalToWorldTransform(base_prim).GetInverse()
        for name, mesh in BODY_PARTS.items():
            link = self.stage.GetPrimAtPath(f"{ROBOT}/{name}")
            appearance = self.stage.GetPrimAtPath(f"{ROBOT}/{name}/Appearance/{mesh}")
            pose = self.body_views[name].get_transforms()[0].astype(float)
            usd = cache.GetLocalToWorldTransform(link)
            visual = cache.GetLocalToWorldTransform(appearance)
            orientation = usd.ExtractRotationQuat()
            q = np.r_[np.asarray(orientation.GetImaginary()), orientation.GetReal()]
            dot = np.dot(q, pose[3:]) / (np.linalg.norm(q) * np.linalg.norm(pose[3:]))
            row[f"{name}_xyz_error_m"] = float(np.linalg.norm(pose[:3] - np.asarray(usd.ExtractTranslation())))
            row[f"{name}_rotation_error_rad"] = float(2 * np.arccos(np.clip(abs(dot), 0., 1.)))
            row[f"{name}_visual_matrix_error"] = float(np.max(abs(np.asarray(usd) - np.asarray(visual))))
            if name in self.dofs:
                axis_matrix = np.asarray(visual * base_inverse)
                # USD matrices act on row vectors. A positive rotation about Y sends X toward -Z.
                usd_angle = float(np.arctan2(-axis_matrix[0, 2], axis_matrix[0, 0]))
                wheel = list(BODY_PARTS).index(name) - 1
                joint_angle = self.state["wheel_angle"][wheel]
                err = (usd_angle - joint_angle + np.pi) % (2 * np.pi) - np.pi
                row[f"{name}_visual_spin_rad"] = usd_angle
                row[f"{name}_physx_dof_rad"] = float(joint_angle)
                row[f"{name}_spin_error_rad"] = float(abs(err))
        self.samples.append(row)


def inspect_stage(stage):
    require(UsdGeom.GetStageMetersPerUnit(stage) == 1 and UsdGeom.GetStageUpAxis(stage) == "Z", "Scale or axis changed")
    room = UsdGeom.Mesh.Get(stage, "/World/RealRoom/Surface")
    require(len(room.GetFaceVertexCountsAttr().Get()) == 601282 and room.ComputeVisibility() == "inherited",
            "No visible measured TSDF")
    for collision in ("Floor", "MeasuredObstacles"):
        geom = UsdGeom.Mesh.Get(stage, "/World/Collision/" + collision)
        require(geom and geom.ComputeVisibility() == "invisible" and geom.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(geom.GetPrim()).GetCollisionEnabledAttr().Get(), collision)
    for body, appearance in BODY_PARTS.items():
        path = f"{ROBOT}/{body}"
        require(stage.GetPrimAtPath(path).HasAPI(UsdPhysics.RigidBodyAPI), path)
        visible = UsdGeom.Imageable.Get(stage, f"{path}/Appearance/{appearance}")
        require(visible and visible.ComputeVisibility() == "inherited", f"No visible geometry under {path}")
    physics = UsdPhysics.Scene.Get(stage, "/World/PhaseVIPhysics")
    require(physics.GetGravityMagnitudeAttr().Get() > 9 and
            physics.GetPrim().GetAttribute("physxScene:enableGPUDynamics").Get() is False, "Wrong solver settings")


async def startup():
    app = omni.kit.app.get_app()
    context = omni.usd.get_context()
    package = Path("/package")
    stage_file = package / os.environ["PHASE8_AUDIT_STAGE"]
    try:
        await app.next_update_async()
        opened, error = await context.open_stage_async(str(stage_file))
        require(opened, error)
        stage = context.get_stage()
        inspect_stage(stage)
        replay = json.loads((package / "replay.json").read_text())
        model = json.loads((package / "model.json").read_text())
        closed = next(case for case in replay["cases"] if case["id"] == "closed_loop")
        run = ReopenRun(stage, replay, closed, "closed_loop", model, MapGuard(package / "costmap.npz", model), OUTPUT)
        run_receipt = run.run()
        write_csv(OUTPUT / "link_writeback.csv", run.samples)
        keys = [name for name in run.samples[0] if name.endswith(("error_m", "error_rad", "matrix_error"))]
        deviations = {name: max(row[name] for row in run.samples) for name in keys}
        spin = {wheel: float(np.ptp([row[f"{wheel}_physx_dof_rad"] for row in run.samples]))
                for wheel in ("LeftWheel", "RightWheel")}
        # Kit may suppress subpixel rigid transform updates. This angular bound
        # allows at most 0.033 mm of arc displacement at the 33 mm tire radius.
        limits = {"error_m": 1e-5, "error_rad": .001, "matrix_error": 1e-5}
        equal_poses = all(error < next(value for suffix, value in limits.items() if key.endswith(suffix))
                          for key, error in deviations.items())
        checks = {"historical_controller_closed_loop": run_receipt["status"] == "PASS",
                  "render_pose_agreement_with_solved_links": equal_poses,
                  "both_wheels_rotate_with_joint_readback": min(spin.values()) > 1.,
                  "samples_for_all_steps": [row["tick"] for row in run.samples] == list(range(run.tick + 1)),
                  "runtime_has_no_gpu_devices": not list(Path("/dev").glob("nvidia*"))}
        layers = {Path(layer.realPath).name: sha(Path(layer.realPath)) for layer in stage.GetUsedLayers() if layer.realPath}
        receipt = {"passed": all(checks.values()), "process_id_in_container": os.getpid(),
                   "isaac_release": Path("/isaac-sim/VERSION").read_text().strip(),
                   "stage_sha256": sha(stage_file), "composed_layers_sha256": layers,
                   "checks": checks, "solver_dofs": run.dofs, "dof_span_rad": spin, "peak_deviation": deviations,
                   "deviation_limits_by_suffix": limits,
                   "short_loop": run_receipt, "link_writeback_sha256": sha(OUTPUT / "link_writeback.csv")}
        (OUTPUT / "readback.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        await context.close_stage_async()
    except Exception:
        (OUTPUT / "exception.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        app.post_quit(1)
    else:
        print(f"Independent reopen: {checks}", flush=True)
        app.post_quit(not receipt["passed"])


asyncio.ensure_future(startup())
