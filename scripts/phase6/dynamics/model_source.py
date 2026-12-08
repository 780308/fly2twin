"""Derive the PhysX links and mass properties from the frozen Burger URDF."""
import argparse
import hashlib
import json
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def origin(parent):
    node = parent.find("origin")
    return [np.fromstring(node.get(key, "0 0 0"), sep=" ") for key in ("xyz", "rpy")]


def mass_properties(link, position=(0., 0., 0.), rotation=(0., 0., 0.)):
    node = link.find("inertial")
    xyz, rpy = origin(node)
    mass = float(node.find("mass").get("value"))
    moments = node.find("inertia").attrib
    inertia = np.array([[float(moments["i" + min(a, b) + max(a, b)]) for b in "xyz"] for a in "xyz"])
    rotate = Rotation.from_euler("xyz", rotation).as_matrix()
    axes = rotate @ Rotation.from_euler("xyz", rpy).as_matrix()
    return mass, position + rotate @ xyz, axes @ inertia @ axes.T


def principal(mass, com, tensor):
    eig, base = np.linalg.eigh(tensor)
    if np.linalg.det(base) < 0:
        base[:, 0] *= -1.
    return {"mass_kg": mass, "com_m": com.tolist(), "inertia_kg_m2": eig.tolist(),
            "inertia_axes_xyzw": Rotation.from_matrix(base).as_quat().tolist()}


def build(source, config):
    root = ET.parse(source).getroot()
    links = {link.get("name").split("}")[1]: link for link in root.findall("link")}
    joints = {joint.get("name").split("}")[1]: joint for joint in root.findall("joint")}
    lidar_xyz, lidar_rpy = origin(joints["scan_joint"])
    sensor = mass_properties(links["base_scan"], lidar_xyz, lidar_rpy)
    body = mass_properties(links["base_link"])
    total = body[0] + sensor[0]
    com = (body[0] * body[1] + sensor[0] * sensor[1]) / total
    inertia = np.zeros((3, 3))
    for mass, position, tensor in (body, sensor):
        d = position - com
        inertia += tensor + mass * (d @ d * np.eye(3) - np.outer(d, d))
    body_shape = links["base_link"].find("collision")
    sensor_shape = links["base_scan"].find("collision")
    sensor_cylinder = sensor_shape.find("geometry/cylinder")
    chassis = {**principal(total, com, inertia),
               "center_m": origin(body_shape)[0].tolist(),
               "size_m": np.fromstring(body_shape.find("geometry/box").get("size"), sep=" ").tolist(),
               "sensor_collision": {"center_m": (lidar_xyz + origin(sensor_shape)[0]).tolist(),
                                    "radius_m": float(sensor_cylinder.get("radius")),
                                    "length_m": float(sensor_cylinder.get("length"))}}
    wheel_xyz, wheel_rpy = origin(joints["wheel_left_joint"])
    wheel_link = links["wheel_left_link"]
    wheel_shape = wheel_link.find("collision/geometry/cylinder")
    # The URDF axis is local +Z. Exactly -90 degrees about +X maps it to USD +Y.
    wheel = {**principal(*mass_properties(wheel_link, rotation=[-np.pi/2, 0., 0.])),
             "x_m": float(wheel_xyz[0]), "z_m": float(wheel_xyz[2]), "track_m": float(2 * wheel_xyz[1]),
             "radius_m": float(wheel_shape.get("radius")), "width_m": float(wheel_shape.get("length"))}
    caster_xyz, _ = origin(joints["caster_back_joint"])
    base_height = wheel["radius_m"] - wheel["z_m"]
    support = {"position_m": [float(caster_xyz[0]), float(caster_xyz[1]), float(caster_xyz[2])],
               "radius_m": float(caster_xyz[2] + base_height),
               "mass_kg": float(links["caster_back_link"].find("inertial/mass").get("value")),
               "joint": "spherical"}
    hx, hy, hz = np.asarray(chassis["size_m"]) / 2
    cx, cy, cz = chassis["center_m"]
    envelope = np.hypot(abs(cx) + hx, abs(cy) + hy)
    height = base_height + max(cz + hz, chassis["sensor_collision"]["center_m"][2] + chassis["sensor_collision"]["length_m"] / 2)
    return {"name": "ROBOTIS TurtleBot3 Burger URDF-derived differential drive",
            "source_sha256": hashlib.sha256(open(source, "rb").read()).hexdigest(),
            "provenance": "URDF, with source base and sensor inertia merged. Passive rear spherical support is provisional.",
            "chassis": chassis, "wheel": wheel, "supports": [support], "base_height_m": base_height,
            "envelope_radius_m": float(envelope), "extent_above_ground_m": height,
            "material": config["material"], "drive": config["drive"],
            "physics": config["physics"], "controller": config["controller"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("settings")
    args = parser.parse_args()
    with open(args.settings) as f:
        print(json.dumps(build(args.source, json.load(f)), indent=2))
