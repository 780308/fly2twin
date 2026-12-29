"""Non-query gallery calibration and interventions. Never used for setting tau."""

import argparse
import cv2
import numpy as np
from scripts.phase12.runtime import write, read, sha
from scripts.phase16.gallery import read_rgb, reopened_hits
from .paths import inputs, R, O
from .visual import describe, measure, compare, risk, clear, X, Y, digest


def score(a, b, z):
    item = measure(describe(a, True), b, z, [], [])
    return compare([item])["scores"]["V-held"][0]


def synthetic():
    yy, xx = np.indices((480, 640))
    wall = np.repeat(
        (((xx // 8 + yy // 16) % 2) * 255).astype("u1")[:, :, None], 3, axis=2
    )
    black = np.zeros_like(wall)
    z = np.full(wall.shape[:2], 2.0, np.float32)
    hole = z.copy()
    hole[:, 320:] = 0
    jump = z.copy()
    jump[:, 320:] = 3
    assert risk(z)[0].all() and not risk(z)[1][1:-1, 1:-1].any() and risk(z)[1][0].all()
    assert not risk(z * 0)[0].any() and risk(z * 0)[1].all()
    assert risk(jump)[1][200, 319:321].all()
    assert not risk(jump)[1][200, 318]
    assert not clear([[331, 240]])[(X == 320) & (Y == 240)].item()
    assert clear([[332, 240]])[(X == 320) & (Y == 240)].item()
    values = {
        name: score(a, b, d)
        for name, a, b, d in [
            ("flat", black, black, z),
            ("black_surface", wall, black, z),
            ("empty", wall, black, z * 0),
            ("repeating_wall_shift64", wall, np.roll(wall, 64, axis=1), z),
            ("jump", wall, wall, jump),
            ("partial", wall, wall, hole),
            ("same", wall, wall, z),
        ]
    }
    assert values["flat"]["d"] is None and values["empty"]["d"] is None
    assert (
        values["black_surface"]["n"]
        == values["same"]["n"]
        > values["jump"]["n"]
        > values["partial"]["n"]
        > 32
    )
    assert values["same"]["d"] == values["repeating_wall_shift64"]["d"] == 0
    return values


def main():
    from scripts.phase13.mesh import Mesh, rays
    from scripts.phase16.gallery import K

    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    args = ap.parse_args()
    out = R / args.run
    out.mkdir(exist_ok=False)
    cv2.setNumThreads(4)
    data = {"synthetic": synthetic()}
    for batch in ("dev", "icl"):
        p = inputs(batch)
        scene = out / batch
        scene.mkdir()
        import shutil

        for name in ("survey_visual.usdc", "appearance.png"):
            shutil.copyfile(p["scene"] / name, scene / name)
        shutil.copyfile(
            __file__.replace("controls.py", "visual.usda"), scene / "scene.usda"
        )
        mesh = Mesh(scene / "scene.usda")
        ray = rays(640, 480, np.array(K))
        frame = read(p["cameras"])["frames"][0]
        key = frame["id"]
        pose = np.array(frame["c2w"])
        query, z = reopened_hits(mesh, ray, pose)
        rgb = read_rgb(p["local"] / "rgb" / (key + ".png"))
        depth = np.load(p["local"] / "z" / (key + ".npy"))
        v10 = (
            O
            / ("room/gallery_001" if batch == "dev" else "icl/regAlex11_001/gallery")
            / "V10/rgb"
            / (key + ".png")
        )
        np.testing.assert_array_equal(query, read_rgb(v10))
        np.testing.assert_array_equal(np.where(z <= 10, z, 0), depth)
        np.testing.assert_array_equal(np.where((z <= 10)[..., None], query, 0), rgb)
        assert np.all(ray[:, :, 2] == 1) and np.linalg.norm(ray[0, 0]) > 1
        cases = {}
        for yaw, offset in [(0, 0), (5, 0), (90, 0), (180, 0), (0, 0.05), (0, 1.25)]:
            cam = pose.copy()
            cam[:3, 3] += pose[:3, 0] * offset
            cam[:3, :3] = (
                cv2.Rodrigues(np.array([0.0, 0.0, np.deg2rad(yaw)]))[0] @ pose[:3, :3]
            )
            photo, d = reopened_hits(mesh, ray, cam)
            cases[f"yaw{yaw}_right{offset}"] = score(query, photo, d)
        assert cases["yaw0_right0"]["d"] == 0
        data[batch] = dict(
            g=key,
            full=digest(query),
            z=digest(z),
            clipped=digest(rgb),
            depth=digest(depth),
            v10=sha(v10),
            far=int((z > 10).sum()),
            cases=cases,
        )
        print(batch, key, [(k, v["d"]) for k, v in cases.items()])
    write(out / "controls.json", data)


if __name__ == "__main__":
    main()
