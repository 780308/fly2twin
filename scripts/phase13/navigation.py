"""Build measured collision geometry and attempt one conservative plan on a new room."""
import argparse
import csv
import os
from pathlib import Path
import shutil

import numpy as np

from scripts.phase9.engineering import projective_map
from scripts.phase9.navigation import route, tum_map
from scripts.phase12 import navigation_assets as assets
from scripts.phase12.navigation import FIXED, MAP_CONFIG, MODEL
from scripts.phase12.runtime import read, sha, write


def observations(survey, raw):
    protocol = read(survey/"protocol.json")
    for name in ["mapping.npz", "split.json", "world.json", "associations.csv", "survey.npz", "survey.json"]:
        if sha(survey/name) != protocol["frozen_survey_sha256"][name]:
            raise ValueError(f"Changed construction record: {name}")
    with (survey/"associations.csv").open() as f:
        expected = [r for r in csv.DictReader(f) if r["group"]=="build"]
    with np.load(survey/"mapping.npz", allow_pickle=False) as d:
        entries = [(int(i),(float(t),str(name)),float(gap),p) for i,t,name,gap,p in zip(
            d["raw_ids"],d["timestamps"],d["names"],d["gaps"],d["c2w"],strict=True)]
    if len(entries) != len(expected) or len(entries) != protocol["eligible_training_pairs"]:
        raise ValueError("Map roster changed")
    for (i,(t,name),gap,pose), row in zip(entries,expected):
        if (i!=int(row["depth_index"]) or name!=row["depth"] or t!=float(row["depth_s"])
                or not (raw/name).resolve(strict=True).is_relative_to(raw)
                or not np.isfinite(pose).all() or gap>.04):
            raise ValueError("Invalid mapping frame")
        np.testing.assert_allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=1e-6)
    return entries, dict(depth_frames_used=len(entries), source="construction only",
                         roster_sha256=sha(survey/"mapping.npz"), scene=protocol["scene"])


def static(out, survey):
    """Preserve both collision layers on a static scene when a route cannot be certified."""
    base = out/"base"
    base.mkdir()
    mesh = survey/"registered_rgbd_tsdf.ply"
    assets.write_surface(base/"survey_visual.usdc",*assets.open_tsdf(mesh))
    grid = out/"map/observed_free_map.npz"
    with np.load(grid,allow_pickle=False) as cells:
        shapes = assets.tum_collision(mesh,cells)
    collision = base/"measured_collision.usdc"
    assets.write_collision(collision,*shapes)
    assets.add_collision_properties(collision,read(MODEL))
    stage = assets.stage_at(base/"tum_patrol.usda")
    stage.GetRootLayer().subLayerPaths = ["survey_visual.usdc",collision.name]
    stage.GetRootLayer().Save()
    shutil.copyfile(out/"map/conservative_navigation_map.npz",base/"costmap.npz")
    shutil.copyfile(out/"route.json",base/"route.json")
    shutil.copyfile(MODEL,base/"model.json")
    write(base/"package_receipt.json",dict(scene=read(survey/"survey.json")["scene"],
          stage="tum_patrol.usda",static_only=True,observed_map_sha256=sha(grid),survey_surface_sha256=sha(mesh),
          sha256={p.name:sha(p) for p in sorted(base.iterdir()) if p.is_file()}))


def make(run, raw):
    out, survey = run/"navigation",run/"survey"
    out.mkdir()
    frames = observations(survey,raw)
    safety = read(FIXED/"route.json")
    limits = {k:safety[k] for k in ("envelope_radius_m","min_margin_m")}
    tum_map.build(survey, MAP_CONFIG, out/"strict", raw=raw, safety=limits, observations=frames)
    projective_map.build(survey, out/"strict", out/"map", raw=raw, supplied_frames=frames)
    grid = out/"map/conservative_navigation_map.npz"
    with np.load(grid, allow_pickle=False) as g:
        biggest = np.bincount(g["components"].ravel())[1:].max(initial=0)
    if biggest<2:
        record = {"status":"NO_ROUTE", "reason":"No two connected centres with the registered reserve",
                  "largest_component_cells":int(biggest),"waypoints_xy_m":[]}
    else:
        try:
            record = route.plan(grid, MODEL, out/"plan")
        except ValueError as exc:
            record = {"status":"NO_ROUTE","reason":str(exc),"waypoints_xy_m":[]}
        else:
            record.update(status="PLANNED",map="costmap.npz", static_only=True)
    write(out/"route.json",record)
    metadata = read(survey/"survey.json")
    if record["status"]=="PLANNED":
        robot = assets.fixed_robot(Path(os.environ["TUM_ROBOT"]))
        assets.build_package(out,survey,metadata,record,robot,MODEL)
        receipt = out/"base/package_receipt.json"
        write(receipt,dict(read(receipt),scene=metadata["scene"],drive_validated=False))
    else:
        static(out,survey)
    summary = dict(scene=metadata["scene"],route_status=record["status"],drive="not executed",
                   package=sha(out/"base/package_receipt.json"),map_sha256=sha(grid),**{
                    k:v for k,v in frames[1].items() if k!="scene"})
    write(out/"receipt.json",summary)
    print(summary,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--raw",type=Path,required=True)
    make(**vars(parser.parse_args()))
