"""Resolve the authored robot colliders and supporting floor from composed USD."""

import csv
from dataclasses import dataclass
import json

import numpy as np
from scipy.spatial.transform import Rotation

from ..freeze import digest
from ..geometry import FLOOR_PRIM, ROBOT_PRIM, mesh_triangles


KINDS = {"Cube": 0, "Cylinder": 1, "Sphere": 2}
BASE = f"{ROBOT_PRIM}/Base"
OBSTACLES = "/World/Collision/MeasuredObstacles"


@dataclass(frozen=True)
class Shape:
    path: str
    kind: str
    axis: int
    dimensions: np.ndarray
    center: np.ndarray
    rotation: np.ndarray
    contact_offset: float | None
    rest_offset: float | None
    supports_ground: bool

    def support(self, directions, position, attitude):
        transform = attitude @ self.rotation
        center = position + attitude @ self.center
        local = np.asarray(directions) @ transform
        if self.kind == "Cube":
            tip = np.copysign(self.dimensions, local)
        else:
            radial = local.copy()
            if self.kind == "Cylinder":
                radial[..., self.axis] = 0
            scale = np.linalg.norm(radial, axis=-1, keepdims=True)
            tip = np.divide(radial * self.dimensions[0], scale, out=np.zeros_like(radial), where=scale > 0)
            if self.kind == "Cylinder":
                tip[..., self.axis] = np.copysign(self.dimensions[1], local[..., self.axis])
        return center + tip @ transform.T

    def receipt(self):
        return {"prim": self.path, "shape": self.kind, "axis": "XYZ"[self.axis] if self.kind == "Cylinder" else None,
                "half_extents_m": self.dimensions.tolist() if self.kind == "Cube" else None,
                "radius_m": float(self.dimensions[0]) if self.kind != "Cube" else None,
                "height_m": float(2 * self.dimensions[1]) if self.kind == "Cylinder" else None,
                "center_in_base_m": self.center.tolist(), "base_from_shape_rotation": self.rotation.tolist(),
                "contact_offset_m": self.contact_offset, "rest_offset_m": self.rest_offset,
                "nominal_ground_contact": self.supports_ground}


def collision_offsets(prim):
    return tuple(prim.GetAttribute(f"physxCollision:{name}Offset").Get() for name in ("contact", "rest"))


def read_scene(stage_path):
    from pxr import Usd, UsdGeom, UsdPhysics

    floor, obstacles, composition = mesh_triangles(stage_path)
    if {row["prim"] for row in composition["scene_colliders"]} != {FLOOR_PRIM, OBSTACLES}:
        raise ValueError("Unexpected measured collider binding")
    stage = Usd.Stage.Open(str(stage_path))
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    base = stage.GetPrimAtPath(BASE)
    if not base.HasAPI(UsdPhysics.RigidBodyAPI):
        raise ValueError("Expected a composed robot base rigid body")
    world_from_base = np.array(cache.GetLocalToWorldTransform(base)).T
    world_yaw = float(Rotation.from_matrix(world_from_base[:3, :3]).as_euler("xyz")[2])
    base_from_world = np.linalg.inv(world_from_base)
    shapes = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(ROBOT_PRIM)):
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            continue
        kind = prim.GetTypeName()
        transform = base_from_world @ np.array(cache.GetLocalToWorldTransform(prim)).T
        scale = np.linalg.norm(transform[:3, :3], axis=0)
        rotation = transform[:3, :3] / scale
        if kind not in KINDS or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8):
            raise ValueError(f"Unsupported collider kind or sheared frame: {prim.GetPath()}")
        axis = 2
        if kind == "Cube":
            dims = np.asarray(scale * float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2)
        elif kind == "Cylinder":
            cylinder = UsdGeom.Cylinder(prim)
            axis = "XYZ".index(cylinder.GetAxisAttr().Get())
            radial = np.delete(scale, axis)
            if not np.isclose(radial[0], radial[1], atol=1e-8):
                raise ValueError(f"Elliptical cylinder would require a separate support function: {prim.GetPath()}")
            dims = np.array([cylinder.GetRadiusAttr().Get() * radial[0], cylinder.GetHeightAttr().Get() * scale[axis] / 2, 0])
        else:
            if not np.allclose(scale, scale[0], atol=1e-8):
                raise ValueError(f"Ellipsoid would require a separate support function: {prim.GetPath()}")
            dims = np.array([UsdGeom.Sphere(prim).GetRadiusAttr().Get() * scale[0], 0, 0])
        path = str(prim.GetPath())
        contact, rest = collision_offsets(prim)
        shapes.append(Shape(path, kind, axis, dims, transform[:3, 3], rotation, contact, rest,
                            (path.endswith("/Tire") or path.endswith("/Contact"))))
    if len(shapes) != 5 or sum(s.supports_ground for s in shapes) != 3 or not np.allclose(floor[..., 2], 0, atol=1e-7):
        raise ValueError("Expected the composed five-collider Burger robot on the measured planar support layer")
    offsets = {name: collision_offsets(stage.GetPrimAtPath(name)) for name in (FLOOR_PRIM, OBSTACLES)}
    return floor, obstacles, composition, shapes, offsets, world_yaw


def stable_pose(fr1):
    trajectory = fr1 / "dry/trajectory_tum_patrol.csv"
    validation = fr1 / "dry/physics_validation.json"
    if json.loads(validation.read_text())["status"] != "PASS":
        raise ValueError("The FR1 control must have a passing native motion receipt")
    with trajectory.open(newline="") as stream:
        selected = [row for row in csv.DictReader(stream) if row["phase"] == "settle" and
                    int(row["floor_support_links_n"]) == 3 and float(row["speed_m_s"]) < .005][-20:]
    if len(selected) != 20:
        raise ValueError("Need twenty settled three-contact rigid poses from the FR1 control")
    fields = ("z_m", "roll_rad", "pitch_rad")
    values = np.array([[float(row[name]) for name in fields] for row in selected])
    midpoint = np.median(values, axis=0)
    return midpoint, np.max(abs(values - midpoint), axis=0), {
        "trajectory": str(trajectory), "trajectory_sha256": digest(trajectory),
        "validation_sha256": digest(validation), "stable_ticks": [int(row["tick"]) for row in selected],
        "median": dict(zip(fields, midpoint.tolist())), "minimum": dict(zip(fields, values.min(axis=0).tolist())),
        "maximum": dict(zip(fields, values.max(axis=0).tolist())),
    }
