"""Read official Habitat-GS RGB-D at a published pose, a turn, and a return."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import habitat_sim
from habitat_sim.utils.common import quat_from_angle_axis, quat_from_coeffs
import numpy as np
from PIL import Image


def sensor(uuid, kind, size, height_m, hfov_deg, near_m, far_m):
    spec = habitat_sim.CameraSensorSpec()
    spec.uuid = uuid
    spec.sensor_type = kind
    spec.resolution = size
    spec.position = [0.0, height_m, 0.0]
    spec.hfov = hfov_deg
    spec.near = near_m
    spec.far = far_m
    if kind == habitat_sim.SensorType.DEPTH:
        spec.channels = 1
    return spec


def rotation_wxyz(rotation):
    return [float(rotation.w), float(rotation.x), float(rotation.y), float(rotation.z)]


def read_frame(simulator, position, rotation, directory, prefix, size, camera_height_m):
    state = habitat_sim.AgentState()
    state.position = np.asarray(position, dtype=float)
    state.rotation = rotation
    agent = simulator.get_agent(0)
    agent.set_state(state, reset_sensors=True)
    actual_poses = agent.get_state().sensor_states
    expected_position = np.asarray(position, dtype=float) + [0, camera_height_m, 0]
    for actual in actual_poses.values():
        dot = abs((rotation.conjugate() * actual.rotation).w)
        if not np.allclose(actual.position, expected_position, atol=2e-6, rtol=0) or abs(dot - 1) > 2e-6:
            raise ValueError("Simulator camera pose differs from the requested pinhole pose")
    started = perf_counter()
    observations = simulator.get_sensor_observations()
    elapsed = perf_counter() - started
    rgb = np.asarray(observations["rgb"]).copy()
    depth = np.asarray(observations["depth"]).copy()
    if rgb.shape != (*size, 4) or rgb.dtype != np.uint8 or depth.shape != tuple(size):
        raise ValueError(f"Unexpected RGB-D shape or format: {rgb.shape} {rgb.dtype}, {depth.shape} {depth.dtype}")
    rgb = rgb[..., :3]
    valid = np.isfinite(depth) & (depth > 0)
    rgb_path = directory / f"{prefix}_rgb.png"
    depth_path = directory / f"{prefix}_depth_m.npy"
    Image.fromarray(rgb).save(rgb_path)
    np.save(depth_path, depth, allow_pickle=False)
    # Save display values on a fixed metric scale while preserving the raw depth separately.
    quantized = np.zeros(size, dtype=np.uint16)
    quantized[valid] = np.rint(5000 * np.minimum(depth[valid], 10)).astype(np.uint16)
    Image.fromarray(quantized).save(directory / f"{prefix}_depth_display.png")
    return rgb, depth, {
        "position_y_up_m": list(position),
        "rotation_wxyz": rotation_wxyz(rotation),
        "sensor_poses": {
            key: {"position_y_up_m": actual.position.tolist(), "rotation_wxyz": rotation_wxyz(actual.rotation)}
            for key, actual in actual_poses.items()
        },
        "rgb": rgb_path.name,
        "depth_m": depth_path.name,
        "depth_valid_positive_pixels": int(valid.sum()),
        "depth_median_m": float(np.median(depth[valid])) if valid.any() else None,
        "depth_dtype": str(depth.dtype),
        "get_sensor_observations_s": elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--scene", default="scene64")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--episodes", type=Path)
    source.add_argument("--cameras", type=Path, help="Two exact poses exported by pack_tum")
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    options.out.mkdir()
    if options.episodes:
        with gzip.open(options.episodes, "rt") as stream:
            episode = min(json.load(stream)["episodes"], key=lambda row: int(row["episode_id"]))
        position = episode["start_position"]
        first = quat_from_coeffs(episode["start_rotation"])
        rotation = quat_from_angle_axis(np.deg2rad(30), np.array([0, 1, 0])) * first
        planned = [("initial", position, first), ("turn_30deg", position, rotation), ("restored", position, first)]
        size, hfov_deg, height_m, near_m, far_m = (240, 320), 90.0, 0.65, 0.01, 1000.0
        source_description = {"episode": episode["episode_id"]}
    else:
        calibration = json.loads(options.cameras.read_text())
        planned = [(row["id"], row["position_y_up_m"], quat_from_coeffs(row["rotation_xyzw"]))
                   for row in calibration["frames"]]
        planned.append(("restored", *planned[0][1:]))
        size = (calibration["height"], calibration["width"])
        hfov_deg, height_m = calibration["hfov_deg"], 0.0
        near_m, far_m = calibration["near_m"], calibration["far_m"]
        source_description = {"views": str(options.cameras), "K": calibration["K"]}

    config = habitat_sim.SimulatorConfiguration()
    config.scene_id = options.scene
    config.scene_dataset_config_file = str(options.dataset.resolve(strict=True))
    config.enable_physics = False
    config.create_renderer = True
    config.enable_hbao = False
    config.gpu_device_id = 0
    config.gaussian_auto_play = False
    agent = habitat_sim.agent.AgentConfiguration()
    agent.sensor_specifications = [
        sensor("rgb", habitat_sim.SensorType.COLOR, size, height_m, hfov_deg, near_m, far_m),
        sensor("depth", habitat_sim.SensorType.DEPTH, size, height_m, hfov_deg, near_m, far_m),
    ]
    started = perf_counter()
    simulator = habitat_sim.Simulator(habitat_sim.Configuration(config, [agent]))
    startup_s = perf_counter() - started
    try:
        if not simulator.pathfinder.is_loaded:
            raise ValueError("Scene dataset did not load the NavMesh")
        if options.episodes and not simulator.pathfinder.is_navigable(planned[0][1]):
            raise ValueError("The published start must be navigable")
        captures = [
            read_frame(simulator, position, pose, options.out, label, size, height_m)
            for label, position, pose in planned
        ]
    finally:
        simulator.close()

    rgb0, depth0, _ = captures[0]
    rgb1, depth1, _ = captures[1]
    rgb2, depth2, _ = captures[2]
    metrics = {
        "rgb_changed_pixels": int(np.any(rgb1 != rgb0, axis=2).sum()),
        "rgb_restored_pixels_different": int(np.any(rgb2 != rgb0, axis=2).sum()),
        "depth_changed_pixels": int((~np.isclose(depth1, depth0, atol=1e-5, equal_nan=True)).sum()),
        "depth_restored_pixels_different": int((~np.isclose(depth2, depth0, atol=1e-5, equal_nan=True)).sum()),
    }
    checks = {
        "rgb_changed_after_turn": metrics["rgb_changed_pixels"] > 0,
        "rgb_exact_after_restore": metrics["rgb_restored_pixels_different"] == 0,
        "depth_positive_in_all_frames": all(row[2]["depth_valid_positive_pixels"] > 0 for row in captures),
        "depth_changed_after_turn": metrics["depth_changed_pixels"] > 0,
        "depth_within_10um_after_restore": metrics["depth_restored_pixels_different"] == 0,
    }
    with (options.out / "report.json").open("x") as stream:
        json.dump({
            "status": "PASS" if all(checks.values()) else "FAIL",
            "scene": options.scene,
            "dataset": str(options.dataset),
            **source_description,
            "camera_resolution_hw": size,
            "horizontal_fov_deg": hfov_deg,
            "camera_height_above_agent_m": height_m,
            "near_m": near_m,
            "far_m": far_m,
            "sensor_calls": len(captures),
            "simulator_startup_s": startup_s,
            "metrics": metrics,
            "checks": checks,
            "frames": [row[2] for row in captures],
        }, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if not all(checks.values()):
        raise SystemExit("Official RGB-D did not satisfy every pose/restore check")


if __name__ == "__main__":
    main()
