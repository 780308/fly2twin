"""Propose stations using only the fixed observed grid, before any sensor preflight."""
import argparse
from pathlib import Path

import numpy as np

from scripts.phase6.dynamics.safety import MapGuard
from scripts.phase12.runtime import read, sha, write
from .poses import camera, spec, HEIGHTS, PAIR

ROUTES = {
    "dev": [((-2.10,-1.55),(-2.10,-1.43)), ((-2.10,-1.13),(-2.10,-1.045)),
            ((-1.825,-1.40),(-1.825,-1.30)), ((-1.825,-.98),(-1.825,-.89))],
    "confirm": [((-1.55,-1.075),(-1.475,-1.025)), ((-1.55,-.725),(-1.485,-.725)),
                ((-1.175,-.665),(-1.125,-.585)), ((1.775,-1.165),(1.775,-.99))],
    "explore": [((-1.36,-.874),(-1.265,-.815)), ((-1.75,-1.145),(-1.694,-1.11))],
}


def proposal(grid, model, protocol, out):
    guard = MapGuard(grid, read(model))
    with np.load(grid, allow_pickle=False) as data:
        allowed = np.argwhere(data["center_allowed"])
        components = data["components"]
    cells = []
    for i, j in allowed.tolist():
        xy = guard.origin + guard.cell * (np.array([i,j])+.5)
        cells.append(dict(i=i, j=j, xy=xy.tolist(), component=int(components[i,j]),
                          clearance_m=float(guard.clearance(xy,xy))))
    cells.sort(key=lambda r: (r["component"], r["j"], (-1)**r["j"] * r["i"]))
    requests = []
    for n, cell in enumerate(cells):
        for k in range(8):
            for h in PAIR:
                requests.append(camera(f"b{n:03d}a{k}", "candidate", cell["xy"], k*45, h))
                requests.append(camera(f"g{n:03d}a{k}", "candidate", cell["xy"], k*45+22.5, h))
    paths = {}
    for role, lines in ROUTES.items():
        for k, (a,b) in enumerate(lines):
            gap = guard.clearance(np.array(a), np.array(b))
            seg = f"{role}{k}"
            paths[seg] = dict(a=a, b=b, clearance_m=float(gap))
            if gap < guard.margin:
                raise ValueError(f"Query path failed MapGuard: {seg}")
            for i in range(10):
                base = np.array(a)+(np.array(b)-a)*((i+.5)/10)
                for h in (HEIGHTS if role != "explore" else (18,)):
                    requests.append(camera(f"{seg}_{i:02d}", seg, base, 9+90*k+9*(i-4.5), h, (k*10+i)/30))
    write(out/"proposal.json", dict(protocol=sha(protocol), map=sha(grid), model=sha(model),
          margin=guard.margin, radius=guard.radius, cells=cells, routes=paths))
    write(out/"candidates.json", spec(requests))
    print(len(cells), len(requests), "requests for camera feasibility only")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("grid", "model", "protocol", "out"):
        cli.add_argument(name, type=Path)
    proposal(**vars(cli.parse_args()))
