"""Score pose availability before retrieval and publish only low RGB to the task parent."""
import argparse
from pathlib import Path
import shutil

import numpy as np

from scripts.phase12.runtime import read, write, sha
from .localize.scoring import geometry
from .quality import table


def inventory(query, choices, asset):
    xyz, angles, xy = geometry(query, choices)
    for i, q in enumerate(query):
        nearest = int(np.argmin(xyz[i]))
        horizontal = int(np.argmin(xy[i]))
        joint = (xyz[i] <= .5) & (angles[i] <= 30)
        yield dict(query=q["id"], segment=q["segment"], set=asset, n=len(choices),
                   nearest_id=choices[nearest]["id"], distance_m=xyz[i,nearest], angle_deg=angles[i,nearest],
                   min_angle_deg=min(angles[i]), horizontal_m=xy[i,horizontal],
                   horizontal_angle_deg=angles[i,horizontal], within_3d=int((xyz[i] <= .5).sum()),
                   within_xy=int((xy[i] <= .5).sum()), within_rotation=int((angles[i] <= 30).sum()),
                   eligible=int(joint.sum()), eligible_xy=int(((xy[i] <= .5) & (angles[i] <= 30)).sum()))


def review(reference, query, low, high_gallery, low_gallery, build, groups, out):
    full = read(query)["frames"]
    queries = read(low)["frames"]
    if queries != [q for q in full if q["height_m"] == .18]:
        raise ValueError("The low task must be a view of the complete reference")
    pool = {r["id"]:r for r in read(build)["frames"]}
    source = read(reference/"manifest.json")
    if source["input_sha256"] != sha(query):
        raise ValueError("Different query source")
    (out/"rgb").mkdir()
    for q in queries:
        name = q["id"]+".png"
        item = next(r for r in source["frames"] if r["id"] == q["id"])
        if item["sha256"]["rgb"] != sha(reference/"rgb"/name):
            raise ValueError("Reference RGB mismatch")
        shutil.copyfile(reference/"rgb"/name, out/"rgb"/name)
    rows = []
    report = {}
    for name, path in (("high", high_gallery), ("low", low_gallery)):
        options = read(path)["frames"]
        tests = list(inventory(queries, options, "gallery_"+name))
        report[name] = dict(with_candidate=sum(r["eligible"] > 0 for r in tests), n=len(tests),
                            matches=sum(r["eligible"] for r in tests), gallery=sha(path))
        rows.extend(tests)
    for name, ids in read(groups).items():
        rows.extend(inventory(full, [pool[key] for key in ids], name))
    table(out/"distances.csv", rows)
    write(out/"availability.json",report)
    print(report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("reference", "query", "low", "high_gallery", "low_gallery", "build", "groups", "out"):
        cli.add_argument(k, type=Path)
    review(**vars(cli.parse_args()))
