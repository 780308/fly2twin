"""Metric camera requests. Generate a *separate* calibration strip before preregistration."""
from pathlib import Path
import argparse
import math

import numpy as np

from scripts.phase12.runtime import write
from scripts.phase13.onboard import frame, K, BASE_FROM_CAMERA, manifest

HEIGHTS = (140, 80, 40, 18)
PAIR = (140, 18)


def camera(name, segment, xy, yaw, height_cm, t=0):
    a = math.radians(yaw)
    c, s = math.cos(a), math.sin(a)
    base = np.array([[c, -s, 0, xy[0]], [s, c, 0, xy[1]], [0, 0, 1, .01], [0, 0, 0, 1.]])
    pose = base @ BASE_FROM_CAMERA
    pose[2, 3] = height_cm / 100
    return frame(f"{name}_h{height_cm:03d}", t, pose, K, site=name, segment=segment,
                 base_xy_m=list(xy), yaw_deg=float(yaw % 360), height_m=height_cm / 100)


def spec(frames):
    rows = list(frames)
    if len({r["id"] for r in rows}) != len(rows) or not rows:
        raise ValueError("Duplicate or empty requests")
    return dict(manifest(rows), scene="icl", K=K.tolist(), width=640, height=480, unit="metre")


def pilot(out):
    # A calibration-only slanted strip. These coordinates and angles do not enter any official list.
    out.mkdir(parents=True)
    roles = {}
    train = []
    for j, x in enumerate((-2.031, -1.782, -1.543, -1.305)):
        for k in range(6):
            name = f"p{j*6+k:03d}"
            for h in PAIR:
                train.append(camera(name, "calibration", (x, x+.55), 17+60*k+3*j, h, (6*j+k)/30))
    roles["build"] = spec(train)
    roles["query"] = spec(camera(f"q{j}", "held", (-1.699, -1.149), angle, h, j/30)
                          for j, angle in enumerate((31, 133, 273)) for h in PAIR)
    roles["gallery"] = spec(camera(f"g{j}", "library", (-1.73, -1.18), 45*j+14, 18, j/30)
                            for j in range(8))
    roles["query_low"] = spec(r for r in roles["query"]["frames"] if r["height_m"] == .18)
    roles["all"] = spec(r for k in ("build", "query", "gallery") for r in roles[k]["frames"])
    for name, batch in roles.items():
        write(out / (name+".json"), batch)
    write(out / "groups.json", {"P": [r["id"] for i, r in enumerate(train)
                                     if i % 2 == (i//2) % 2]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    pilot(**vars(parser.parse_args()))
