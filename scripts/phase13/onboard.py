"""Pose-driven replay of one actual CPU PhysX run. No look-ahead or pose fitting."""
import argparse
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.phase12.runtime import read, sha, write
from scripts.phase12.appearance import write_rgb
from .mesh import Mesh

K = np.array([[420., 0, 319.5], [0, 420., 239.5], [0, 0, 1.]])
BASE_FROM_CAMERA = np.array([[0, 0, 1, .055], [-1, 0, 0, 0], [0, -1, 0, .17], [0, 0, 0, 1.]])
TICK = 412


def manifest(frames):
    return dict(schema_version=1, convention="opencv_c2w", near_m=.05, far_m=10., robot_visible=False,
                pixel_centres="integer", frames=frames)


def frame(name, timestamp, c2w, calibration, **kw):
    r = c2w[:3, :3]
    np.testing.assert_allclose(r.T @ r, np.eye(3), atol=2e-6)
    np.testing.assert_allclose(np.linalg.det(r), 1, atol=2e-6)
    return dict(id=name, timestamp_s=float(timestamp), c2w=c2w.tolist(), K=calibration.tolist(),
                width=640, height=480, **kw)


def poses(directory):
    with (directory/"trajectory_tum_patrol.csv").open() as f:
        rows = list(csv.DictReader(f))
    poses = (directory/"rigid_link_poses.jsonl").read_text().splitlines()
    if len(rows) != len(poses) or read(directory/"physics_validation.json")["status"] != "PASS":
        raise ValueError("Incomplete physical clock or failed run")
    frames = []
    for tick, (row, line) in enumerate(zip(rows, poses)):
        links = json.loads(line)
        if tick != int(row["tick"]) or links["tick"] != tick or not np.allclose(
                [float(row["t_s"]), links["t_s"]], tick/120, atol=1e-9, rtol=0):
            raise ValueError(f"Invalid tick {tick}")
        base = np.array(links["links_xyzw"]["Base"])
        sample = [float(row[k]) for k in ("x_m","y_m","z_m","qx","qy","qz","qw")]
        np.testing.assert_allclose(base, sample, atol=1e-7)
        if tick % 4:
            continue
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(base[3:]).as_matrix()
        pose[:3, 3] = base[:3]
        frames.append(frame(f"t{tick:04d}", tick/120, pose @ BASE_FROM_CAMERA, K, tick=tick,
                            base_c2w=pose.tolist(), phase=row["phase"], split="onboard"))
    return frames


def witness(run, view, predicted):
    # Search the building observations for a point also seen by the moving sensor.
    from scripts.phase12.appearance import open_survey
    data = open_survey(run, Path(read(run/"run.json")["raw"]))
    camera = np.array(view["c2w"])
    best = np.inf
    report = None
    for i in data.train[::4]:
        rec = data.rows[i]
        pixels = cv2.imread(str(data.root / rec["depth"]), -1)
        y, x = np.mgrid[4:480:8,4:640:8]
        u = pixels[y, x]
        z = u / 5000.
        D = data.depth_poses[i]
        world = (data.native_rays[y,x]*z[...,None]) @ D[:3,:3].T + D[:3,3]
        p = (world-camera[:3,3]) @ camera[:3,:3]
        q = p @ K.T
        xy = q[..., :2]/np.maximum(q[..., 2:], .01)
        ids = (p[..., 2] > .05) & (p[..., 2] < 10) & (z >= .5) & (z <= 6)
        ids &= ((xy >= 1) & (xy < [638,478])).all(axis=-1)
        a, b = np.rint(xy[ids]).astype(int).T
        ids[ids] = abs(predicted[b,a] - p[...,2][ids]) < .01
        if not ids.any():
            continue
        score = np.where(ids, np.linalg.norm(xy-[320,240], axis=-1), np.inf)
        j = np.unravel_index(score.argmin(), score.shape)
        if score[j] >= best:
            continue
        best = score[j]
        a, b = np.rint(xy[j]).astype(int)
        point = (world[j]-D[:3,3]) @ D[:3,:3]
        reproj = data.K @ point
        np.testing.assert_allclose(reproj[:2]/reproj[2], [x[j], y[j]], atol=1e-4)
        report = dict(tick=view["tick"], depth_file=rec["depth"], train=int(i), raw=int(u[j]),
                      xy=[int(x[j]),int(y[j])], K=data.K.tolist(), depth_c2w=D.tolist(),
                      depth_camera_xyz=point.tolist(), world_xyz=world[j].tolist(),
                      camera_c2w=camera.tolist(), camera_K=K.tolist(), camera_xyz=p[j].tolist(),
                      projected_xy=xy[j].tolist(), mesh_pixel_z_m=float(predicted[b,a]),
                      range_m=float(np.linalg.norm(p[j])))
    if report is None:
        raise ValueError("No raw depth witness projecting onto this frame")
    # Independent analytic point and OpenCV <-> USD camera basis (column convention).
    known = np.array([.2, -.1, 2.])
    h = K @ known
    np.testing.assert_allclose(h[:2]/h[2], [361.5, 218.5])
    change = np.diag([1.,-1.,-1.,1.])
    usd = camera @ change
    np.testing.assert_allclose(usd @ change @ np.r_[known,1], camera @ np.r_[known,1], atol=1e-10)
    report.update(known_xyz=known.tolist(), known_uv=(h[:2]/h[2]).tolist(),
                  usd_camera_columns=usd.tolist(), convention="m, optical z, right/down/forward")
    return report


def main(run):
    start = time.perf_counter()
    out = run/"onboard"
    out.mkdir()
    sequence = poses(run/"dry")
    if len(sequence) != 602:
        raise ValueError("Unexpected number of decimated time steps")
    sensor = Mesh(run/"A/scene/scene.usda")
    pilot = [sequence[0]] + sequence[TICK//4:TICK//4+8]
    write(out/"views.json", manifest(sequence))
    write(out/"pilot.json", manifest(pilot))
    results = []
    for v in pilot:
        before = time.perf_counter()
        rgb, depth, valid = sensor(np.array(v["c2w"]), K, 640, 480)
        after = time.perf_counter()
        if valid.mean() <= 0 or not np.isfinite(depth).all():
            raise ValueError("No moving camera observation")
        results.append(dict(tick=v["tick"], seconds_from_launch=after-start, latency_s=after-before,
                            valid_fraction=float(valid.mean()), source=sensor.depth_source))
        write_rgb(out/(v["id"]+".png"), rgb)
        if v["tick"] == TICK:
            write(out/"pixel.json", witness(run, v, depth))
    report = read(run/"dry/physics_validation.json")
    write(out/"summary.json", dict(status="PASS", samples=results, backend=sensor.backend,
            frames=len(sequence), rate_hz=30, base_from_camera=BASE_FROM_CAMERA.tolist(),
            raw_states=sha(run/"dry/rigid_link_poses.jsonl"), source=report["engine"],
            usage="offline optical replay; no policy", robot_visible=False))
    print(results[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    cv2.setNumThreads(1)
    main(parser.parse_args().run)
