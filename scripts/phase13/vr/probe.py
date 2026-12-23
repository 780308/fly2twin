"""Create and verify deterministic camera and clipping probes for the adapter."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement

from .demo import write_cloud
from .record import write_json


def fixture(output):
    output.mkdir(parents=True, exist_ok=False)
    surfaces = [([-0.012, 0.007, 0.10], [0.98, 0.05, 0.04], 0.004),
                ([0.008, -0.003, 0.03], [0.04, 0.98, 0.05], 0.0012),
                ([2.40, -0.60, 12.0], [0.05, 0.04, 0.98], 0.35),
                ([0.10, 0.20, 1.0], [0.75, 0.75, 0.75], 0.04)]
    vertices = []
    for i, (xyz, rgb, scale) in enumerate(surfaces):
        sample = output / f"point_{i}.ply"
        write_cloud(sample, np.asarray([xyz]), rgb, scale)
        vertices.append(PlyData.read(sample)["vertex"].data)
        sample.unlink()
    PlyData([PlyElement.describe(np.concatenate(vertices), "vertex")]).write(output / "camera_fixture.ply")
    anchor = np.eye(4)
    translated = anchor.copy()
    translated[0, 3] = 0.015
    angle = math.radians(8)
    turn = np.eye(4)
    turn[:3, :3] = [[math.cos(angle), 0, math.sin(angle)], [0, 1, 0], [-math.sin(angle), 0, math.cos(angle)]]
    k = [[128.0, 0.0, 72.25], [0.0, 93.0, 46.75], [0.0, 0.0, 1.0]]
    shifted_k = [[128.0, 0.0, 84.25], [0.0, 93.0, 37.75], [0.0, 0.0, 1.0]]
    views = [("anchor", anchor, k), ("shifted_intrinsics", anchor, shifted_k),
             ("translated", translated, k), ("yaw", turn, k), ("return", anchor, k)]
    frames = [{"id": name, "tick": i, "c2w": pose.tolist(), "K": intrinsics, "width": 160, "height": 100}
              for i, (name, pose, intrinsics) in enumerate(views)]
    write_json(output / "views.json", {"schema_version": 1, "convention": "opencv_c2w", "frames": frames})
    write_json(output / "points.json", {"red_world_xyz": surfaces[0][0], "green_world_xyz": surfaces[1][0],
                                         "blue_world_xyz": surfaces[2][0], "grey_world_xyz": surfaces[3][0]})


def verify(input_dir, render_dir, wide_dir, report_path):
    points = json.loads((input_dir / "points.json").read_text())
    specs = json.loads((input_dir / "views.json").read_text())["frames"]
    red_world = np.asarray([*points["red_world_xyz"], 1])
    results = []
    images = {}
    for frame in specs:
        key = frame["id"]
        image = np.asarray(Image.open(render_dir / "frames" / f"{key}.png"), dtype=np.int16)
        images[key] = image
        projected = np.asarray(frame["K"]) @ (np.linalg.inv(frame["c2w"]) @ red_world)[:3]
        expected = projected[:2] / projected[2]
        redness = image[:, :, 0] - image[:, :, 1:].max(axis=2)
        yy, xx = np.where(redness > 30)
        observed = np.average(np.stack([xx, yy], axis=1), axis=0, weights=redness[yy, xx])
        error = float(np.linalg.norm(expected - observed))
        greens = int(np.count_nonzero(image[:, :, 1] - image[:, :, [0, 2]].max(axis=2) > 30))
        blues = int(np.count_nonzero(image[:, :, 2] - image[:, :, :2].max(axis=2) > 30))
        results.append({"id": key, "expected_px": expected.tolist(), "observed_px": observed.tolist(),
                        "error_px": error, "green_pixels": greens, "blue_pixels": blues,
                        "passed": error < 0.1 and greens == blues == 0})
    repeat_pixels = int(np.count_nonzero(np.any(images["anchor"] != images["return"], axis=2)))
    wide_anchor = np.asarray(Image.open(wide_dir / "frames" / "anchor.png"), dtype=np.int16)
    wide_green = int(np.count_nonzero(wide_anchor[:, :, 1] - wide_anchor[:, :, [0, 2]].max(axis=2) > 30))
    wide_blue = int(np.count_nonzero(wide_anchor[:, :, 2] - wide_anchor[:, :, :2].max(axis=2) > 30))
    passed = all(row["passed"] for row in results) and repeat_pixels == 0 and wide_green > 0 and wide_blue > 0
    write_json(report_path, {"state": "PASS" if passed else "FAIL", "per_frame": results,
                             "repeat_different_pixels": repeat_pixels,
                             "wide_range_anchor": {"green_pixels": wide_green, "blue_pixels": wide_blue}})
    return 0 if passed else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    create = commands.add_parser("fixture")
    create.add_argument("output", type=Path)
    verify_command = commands.add_parser("verify")
    for name in ("input", "render", "wide", "report"):
        verify_command.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.action == "fixture":
        fixture(args.output)
        return 0
    return verify(args.input, args.render, args.wide, args.report)


if __name__ == "__main__":
    raise SystemExit(main())
