"""Build the offline replay from native sim output, using the same world and grid."""

import argparse
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np


def write_png(path, rgb):
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(path)


def maps(scene, paths, out):
    ground = scene["ground_supported"].astype(bool)
    active = scene["active_mask"].astype(bool)
    h, w = ground.shape
    resolution = float(
        scene["resolution"].item()
        if "resolution" in scene
        else scene["grid_resolution"].item()
    )
    ox, oy = scene["grid_origin"][:2]
    flight_clearance = scene["flight_clearance"]
    if ground.shape != active.shape or flight_clearance.shape != ground.shape:
        raise ValueError("Mismatched simulation grid fields")
    # Frame the tested routes and their nearby support; the NPZ retains the full grid.
    lower = paths[:, :2].min(0) - 2.0
    upper = paths[:, :2].max(0) + 2.0
    size = np.array([760, 560])
    unit = float(max((upper - lower) / (size - 32)))
    center = (lower + upper) / 2
    lo, hi = center - unit * size / 2, center + unit * size / 2
    xs = lo[0] + unit * (np.arange(size[0]) + 0.5)
    ys = hi[1] - unit * (np.arange(size[1]) + 0.5)
    ix = np.floor((xs - ox) / resolution + 0.5).astype(int)
    iy = np.floor((ys - oy) / resolution + 0.5).astype(int)
    within = ((iy >= 0) & (iy < h))[:, None] & ((ix >= 0) & (ix < w))[None, :]
    index = np.ix_(iy.clip(0, h - 1), ix.clip(0, w - 1))
    background = np.full((size[1], size[0], 3), [26, 34, 30], np.uint8)
    area = background.copy()
    area[within & ground[index]] = [74, 86, 71]
    region = within & active[index]
    area[region] = [69, 119, 91]
    edge = region & ~(
        cv2.erode(region.astype("u1"), np.ones((3, 3), "u1")).astype(bool)
    )
    area[edge] = [201, 233, 169]
    write_png(out / "area.png", area)
    cloud = background.copy()
    points, colors = scene["points"], scene["colors"]
    count = int(scene["observed_count"])
    p, colors = points[:count], colors[:count]
    order = np.argsort(p[:, 2], kind="stable")
    for index in order:
        x, y = int((p[index, 0] - lo[0]) / unit), int((hi[1] - p[index, 1]) / unit)
        if 0 <= x < size[0] and 0 <= y < size[1]:
            cv2.circle(cloud, (x, y), 1, tuple(int(c) for c in colors[index]), -1)
    write_png(out / "cloud.png", cloud)
    return [lo[0], hi[0], lo[1], hi[1]]


def rounded(array):
    return np.round(np.asarray(array, dtype=float), 4).tolist()


def build(root):
    sim = root / "sim"
    replay = root / "replay"
    replay.mkdir(exist_ok=True)
    summary = json.loads((sim / "eval/summary.json").read_text())
    with (
        np.load(sim / "scene.npz") as scene,
        np.load(sim / "pairs.npz") as pairs,
        np.load(sim / "eval/episodes.npz") as episodes,
    ):
        bounds = maps(
            scene,
            np.vstack(
                (
                    episodes["p"].reshape(-1, 3),
                    pairs["path_points"],
                    pairs["starts"],
                    pairs["goals"],
                )
            ),
            replay,
        )
        entries = []
        for i, row in enumerate(summary["rows"]):
            n_valid = int(row["frames"])
            frames = episodes["depth"][i, :n_valid].reshape(n_valid, 48, 64)
            if frames.shape[1:] != (48, 64) or not 1 <= n_valid <= len(
                episodes["p"][i]
            ):
                raise ValueError("Depth and episode frames do not match")
            columns = 20
            atlas = np.zeros(
                (math.ceil(len(frames) / columns) * 48, columns * 64), np.uint8
            )
            valid_tiles = np.zeros_like(atlas, dtype=bool)
            for n, frame in enumerate(frames):
                y = (n // columns) * 48
                x = (n % columns) * 64
                valid = np.isfinite(frame) & (frame > 0)
                normalized = 1 - np.log(
                    np.clip(np.where(valid, frame, 24).astype(float), 0.3, 24) / 0.3
                ) / np.log(24 / 0.3)
                atlas[y : y + 48, x : x + 64] = np.rint(255 * normalized).astype(
                    np.uint8
                )
                valid_tiles[y : y + 48, x : x + 64] = valid
            name = f"depth-{i:02}.png"
            colored = cv2.cvtColor(atlas, cv2.COLOR_GRAY2RGB)
            colored[~valid_tiles] = [49, 64, 96]
            write_png(replay / name, colored)
            start, end = pairs["path_offsets"][i : i + 2]
            entries.append(
                dict(
                    atlas=name,
                    kind=str(pairs["pair_kind"][i]),
                    result=row["result"],
                    p=rounded(episodes["p"][i, :n_valid]),
                    clearance=rounded(episodes["clearance"][i, :n_valid]),
                    distance=rounded(episodes["distance"][i, :n_valid]),
                    collision=episodes["collision"][i, :n_valid].astype(int).tolist(),
                    start=rounded(pairs["starts"][i]),
                    goal=rounded(pairs["goals"][i]),
                    reference=rounded(pairs["path_points"][start:end]),
                )
            )
        qualified = [ep for ep in entries if ep["kind"] == "qualified"]
        counts = {
            status: sum(ep["result"] == status for ep in qualified)
            for status in ("success", "collision", "timeout", "out_of_bounds")
        }
        info = json.loads(str(scene["info"]))
        authority = f"S20 条件沙盒 · 1 场景单位取 {info['sandbox_m_per_export_unit']:g} 仿真米；水平边界依据观测地面划定。"

        detail = "，".join(
            f"{label} {counts.get(k, 0)}"
            for k, label in [
                ("success", "到达"),
                ("collision", "碰撞"),
                ("out_of_bounds", "越界"),
                ("timeout", "超时"),
            ]
        )
        data = dict(
            bounds=bounds,
            dt=float(episodes["dt"]),
            columns=20,
            episodes=entries,
            episodesPath="sim/eval/episodes.npz",
            authority=authority,
            summary=f"{len(qualified)} 条合格路线：{detail}。另外列出 {len(entries) - len(qualified)} 条控制路线。深度图以对数灰度显示 0.3–24 仿真米，原始浮点值在完整轨迹文件内。",
            areaLegend="灰黑为缺少地面支持的区域，灰绿为有地面观测的位置，绿色与浅色轮廓为水平活动范围。",
        )
    (root / "replay.js").write_text(
        "window.round2Replay="
        + json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + ";\n"
    )
    source = Path(__file__).resolve().parent
    shutil.copyfile(source / "round2_controls.js", root / "controls.js")
    shutil.copyfile(source / "round2_review.html", root / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    build(parser.parse_args().root.resolve())
