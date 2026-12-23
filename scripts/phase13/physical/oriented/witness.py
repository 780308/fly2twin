"""Check reported intersection witnesses using primitive signed distances and face coordinates."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation

from ..freeze import digest, write_frozen


CHECKS = (("s4-04", "translation", "/Chassis"), ("s4-13", "goal_turn", "/LeftWheel/Tire"),
          ("s1-04", "translation", "/LeftWheel/Tire"))


def signed_distance(local, shape):
    if shape["shape"] == "Sphere":
        return np.linalg.norm(local) - shape["radius_m"]
    if shape["shape"] == "Cube":
        distances = abs(local) - shape["half_extents_m"]
    else:
        axis = "XYZ".index(shape["axis"])
        distances = np.array([np.linalg.norm(np.delete(local, axis)) - shape["radius_m"],
                              abs(local[axis]) - shape["height_m"]/2])
    return np.linalg.norm(np.maximum(distances, 0)) + min(float(distances.max()), 0.)


def verify(directory, output):
    started = perf_counter()
    inputs = json.loads((directory/"inputs.json").read_text())
    pose = inputs["stable_pose"]["median"]
    shapes = {shape["prim"]:shape for shape in inputs["shapes"]}
    rows = []
    for case, section, suffix in CHECKS:
        path = directory/f"{case}.json"
        spec = json.loads(path.read_text())
        candidates = spec["travel"] if section == "translation" else spec["terminal"][section]
        row = next(item for item in candidates if item["motion"] == section and item["shape"].endswith(suffix)
                   and item["obstacle"]["certified_overlap"])
        shape = shapes[row["shape"]]
        obstacle = row["obstacle"]
        vertices = np.array(obstacle["related_triangle_world_m"])
        witness = np.array(obstacle["interior_triangle_witness_world_m"])
        attitude = Rotation.from_euler("xyz", [pose["roll_rad"], pose["pitch_rad"], row["yaw_rad"]]).as_matrix()
        rotation = attitude @ np.array(shape["base_from_shape_rotation"])
        offset = attitude @ np.array(shape["center_in_base_m"])
        a = row["base_start_world_m"] + offset
        b = row["base_stop_world_m"] + offset
        def at(t):
            return signed_distance((witness-a-t*(b-a)) @ rotation, shape)
        best = min(at(0), at(1), minimize_scalar(at, bounds=(0,1), method="bounded", options={"xatol":1e-13}).fun)
        face_axes = (vertices[1:] - vertices[0]).T
        uv = np.linalg.lstsq(face_axes, witness-vertices[0], rcond=None)[0]
        residual = float(np.linalg.norm(face_axes @ uv + vertices[0] - witness))
        weights = np.r_[1-uv.sum(),uv]
        if best >= -obstacle["interior_depth_lower_m"] or residual >= 1e-8 or weights.min() < -1e-7:
            raise ValueError(f"Invalid recorded collision witness: {case} {section}")
        rows.append({"case":case, "motion":section, "shape":row["shape"], "face":obstacle["triangle"],
                     "yaw_deg":float(np.rad2deg(row["yaw_rad"])), "triangle_plane_residual_m":residual,
                     "triangle_barycentric_weights":weights.tolist(), "world_triangle_m":vertices.tolist(),
                     "witness_world_m":witness.tolist(), "separate_analytic_signed_distance_m":float(best),
                     "erosion_certificate_depth_m":obstacle["interior_depth_lower_m"], "input_sha256":digest(path)})
    write_frozen(output,{"status":"PASS", "pid":os.getpid(), "elapsed_seconds":perf_counter()-started, "witnesses":rows})
    print(json.dumps({"status":"PASS", "pid":os.getpid(), "witnesses":len(rows)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    verify(args.run,args.out)
