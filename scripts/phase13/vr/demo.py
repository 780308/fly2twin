"""Run the upstream GSRenderer in-process on fixed demonstration positions."""

import argparse
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
from plyfile import PlyData, PlyElement

from .record import write_json
from .render import PLY_FIELDS, UPSTREAM, fingerprint, import_upstream, report_cost, save_png

GROUPS = ("scene", "red", "green", "blue")


def write_cloud(path, points, rgb, scale):
    path.parent.mkdir(parents=True, exist_ok=True)
    vertex = np.zeros(len(points), dtype=[(name, "<f4") for name in PLY_FIELDS])
    for i, axis in enumerate("xyz"):
        vertex[axis] = points[:, i]
    for channel in range(3):
        vertex[f"f_dc_{channel}"] = (rgb[channel] - 0.5) / 0.28209479177387814
    vertex["f_rest_0"] = 0.025
    vertex["f_rest_23"] = -0.014
    vertex["f_rest_44"] = 0.013
    vertex["opacity"] = 3
    for i in range(3):
        vertex[f"scale_{i}"] = math.log(scale)
    vertex["rot_0"] = 1
    PlyData([PlyElement.describe(vertex, "vertex")]).write(path)


def make_fixture(output):
    output.mkdir(parents=True, exist_ok=False)
    grid_x, grid_y = np.meshgrid(np.linspace(-2.4, 2.4, 41), np.linspace(-1.25, 1.25, 23))
    wall = np.stack((grid_x.ravel(), grid_y.ravel(), np.full(grid_x.size, 4.0)), axis=1)
    grid_x, grid_y = np.meshgrid(np.linspace(-0.19, 0.19, 9), np.linspace(-0.19, 0.19, 9))
    disk = np.stack((grid_x.ravel(), grid_y.ravel(), np.zeros(grid_x.size)), axis=1)
    disk = disk[np.linalg.norm(disk, axis=1) <= 0.21]
    identity = np.eye(4)
    env_transform = identity.copy()
    env_transform[:3, 3] = [0.125, 0.0, 0.25]
    transforms = {"env": {"T": env_transform.tolist(), "scale": 1.0}}
    write_cloud(output / "pcd" / "scene" / "point_cloud.ply", wall, [0.24, 0.30, 0.36], 0.075)
    for group, rgb in zip(GROUPS[1:], ([0.98, 0.05, 0.06], [0.05, 0.97, 0.06], [0.05, 0.06, 0.98])):
        transform = identity.copy()
        transform[0, 0] = transform[1, 1] = 1.25
        transform[2, 2] = 1.25
        transforms[group] = {"T": transform.tolist(), "scale": 1.25, "bounding_box": identity.tolist(),
                             "width": [0.5, 0.5, 0.5]}
        points = np.vstack([disk, [1.0, 0.0, 0.0]])  # outside the official object's bounding box
        write_cloud(output / "pcd" / group / "point_cloud.ply", points, rgb, 0.041)
    write_json(output / "transform.json", transforms)


def views(source_kind):
    if source_kind == "synthetic_four_clouds":
        position, quaternion = [0, 0, 0], [1, 0, 0, 0]
        objects = [[-0.625, -0.125, 2.0], [0.0, 0.25, 2.0], [0.625, -0.125, 2.0]]
        translated = [0.25, 0, 0]
        yaw = math.radians(18) / 2
        turned = [math.cos(yaw), 0, math.sin(yaw), 0]
    else:
        position, quaternion = [-2.0, -0.5, 0.5], [0.5, -0.5, 0.5, -0.5]
        objects = [[-0.2, -0.2, 0.36], [-0.2, -0.6, 0.36], [-0.2, -1.0, 0.36]]
        translated = [-2.0, -0.25, 0.5]
        yaw = math.radians(18) / 2
        w, x, y, z = quaternion
        c, s = math.cos(yaw), math.sin(yaw)
        turned = [c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w]  # world Z yaw, left composition
    rows = [("anchor", position, quaternion, objects), ("translate", translated, quaternion, objects),
            ("yaw", position, turned, objects), ("return", position, quaternion, objects)]
    for i, group in enumerate(GROUPS[1:]):
        moved = list(objects)
        moved[i] = [objects[i][0] + (10 if source_kind == "synthetic_four_clouds" else -100),
                    objects[i][1], objects[i][2]]
        rows.append((f"remove_{group}", position, quaternion, moved))
    return rows


def render_demo(args):
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "frames").mkdir()
    manifest = args.output / "render_manifest.json"
    report = {"state": "RUNNING", "upstream_sha": UPSTREAM, "pid": os.getpid(), "source_kind": args.source_kind,
              "runtime_hook": "replace render_server.send_tensor with in-process uint8 capture",
              "socket_services_started": 0, "frames": []}
    write_json(manifest, report)
    started = time.perf_counter()
    try:
        runtime = import_upstream(args.vr_robo, args.rasterizer_root)
        torch, vr = runtime.torch, runtime.vr
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        report["rasterizer"] = fingerprint(runtime.rasterizer.__file__)
        report["upstream_files"] = [fingerprint(module.__file__) for module in runtime.modules]
        report["device"] = {"name": torch.cuda.get_device_name(), "torch": torch.__version__,
                            "cuda_runtime": torch.version.cuda}
        report["input"] = {group: fingerprint(args.data / "pcd" / group / "point_cloud.ply") for group in GROUPS}
        report["input"]["transforms"] = fingerprint(args.data / "transform.json")
        torch.cuda.reset_peak_memory_stats()
        load_start = time.perf_counter()
        renderer = vr.GSRenderer(SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False, debug=False),
                                 data_dir=str(args.data))
        torch.cuda.synchronize()
        report["model_load_seconds"] = time.perf_counter() - load_start
        report["input_counts_after_crop"] = dict(zip(GROUPS, np.diff([0] + renderer.start_indices).tolist()))
        width, height = renderer.width, renderer.height
        report["camera"] = {"width": width, "height": height, "fovx_rad": renderer.fovx, "fovy_rad": renderer.fovy,
                            "quat_order": "wxyz", "convention": "OpenCV +X right +Y down +Z forward"}
        images = {}
        payloads = []
        original_sink = vr.send_tensor

        def capture(tensor):
            payloads.append(tensor.reshape(-1, 3, height, width).permute(0, 2, 3, 1).contiguous().cpu().numpy())

        vr.send_tensor = capture
        try:
            for frame_id, pos, orientation, props in views(args.source_kind):
                before = len(payloads)
                frame_started = time.perf_counter()
                renderer.render(torch.tensor([pos], dtype=torch.float32),
                                torch.tensor([orientation], dtype=torch.float32),
                                *(torch.tensor([xyz], dtype=torch.float32) for xyz in props))
                if len(payloads) != before + 1:
                    raise RuntimeError(f"no image captured for {frame_id}")
                rgb = payloads[-1][0]
                captured_at = time.perf_counter()
                images[frame_id] = rgb
                row = {"id": frame_id, "status": "PASS", "position": pos, "quaternion_wxyz": orientation,
                       "object_positions": dict(zip(GROUPS[1:], props)),
                       "observation_ms": (captured_at - frame_started) * 1000}
                row.update(save_png(args.output, frame_id, rgb))
                report["frames"].append(row)
        finally:
            vr.send_tensor = original_sink
        report["cuda_memory"] = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                 "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        anchor = images["anchor"].astype(np.int16)
        diff = {key: float(np.abs(anchor - image).mean()) for key, image in images.items() if key != "anchor"}
        props = {}
        for i, group in enumerate(GROUPS[1:]):
            other = [j for j in range(3) if j != i]
            dominance = anchor[:, :, i] - anchor[:, :, other].max(axis=2)
            moved = images[f"remove_{group}"].astype(np.int16)
            moved_dominance = moved[:, :, i] - moved[:, :, other].max(axis=2)
            props[group] = int(np.count_nonzero((dominance > 70) & (moved_dominance < 30)))
        report["mean_abs_diff_vs_anchor_dn"] = diff
        report["colored_pixels_removed"] = props
        report["state"] = "PASS" if (diff["translate"] > 1 and diff["yaw"] > 1 and diff["return"] == 0
                                     and min(props.values()) > 0) else "FAIL"
    except Exception as exc:
        report.update(state="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["cost"] = report_cost(report["frames"])
        report["seconds"] = time.perf_counter() - started
        write_json(manifest, report)
    return 0 if report["state"] == "PASS" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    fixture = actions.add_parser("fixture")
    fixture.add_argument("output", type=Path)
    render = actions.add_parser("render")
    for name in ("vr-robo", "rasterizer-root", "data", "output"):
        render.add_argument("--" + name, type=Path, required=True)
    render.add_argument("--source-kind", choices=("synthetic_four_clouds", "official_demo"), required=True)
    args = parser.parse_args()
    if args.action == "fixture":
        make_fixture(args.output)
        return 0
    return render_demo(args)


if __name__ == "__main__":
    raise SystemExit(main())
