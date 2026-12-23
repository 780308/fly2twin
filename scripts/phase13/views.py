"""Separate rendered camera requests from references used only in scoring."""
import argparse
import csv
from pathlib import Path

import numpy as np

from scripts.phase9.visual.input_data import Survey, backproject
from scripts.phase12.appearance import open_survey, write_rgb
from scripts.phase12.runtime import read, write, sha, HERE
from .inputs import evenly
from .onboard import frame, manifest


def capture(dataset, i, name, group):
    r = dataset.rows[i]
    return frame(name, r["rgb_s"], dataset.rgb_poses[i], dataset.K, split=group,
                 index=int(i), rgb=r["rgb"], depth=r["depth"], depth_timestamp_s=float(r["depth_s"]),
                 depth_c2w=dataset.depth_poses[i].tolist())


def views(run, raw, split):
    scene = read(run/"run.json")["scene"]
    folder = run/"survey"
    if split=="gallery":
        survey = open_survey(run,raw)
        ids = evenly(survey.train,96)
        if len(set(ids))!=96:
            raise ValueError("Reference library size changed")
        requests = [capture(survey,i,f"g{j:03d}","gallery") for j,i in enumerate(ids)]
    elif scene=="fr1":
        from scripts.phase12.model_survey import open_surveys
        from scripts.phase12.cameras import development
        if split!="dev":
            raise ValueError("Freiburg1 Room has no independent confirmation split")
        datasets = open_surveys(run,raw)
        record = development(datasets,read(HERE/"fixed/cameras.json"))
        requests = []
        for r in record["frames"]:
            if r["split"]=="train":
                continue
            item = capture(datasets[r["split"]],r["frame"],r["label"],r["split"])
            if item["c2w"]!=r["pose_camera_to_world_optical"] or item["K"]!=r["intrinsic"]:
                raise ValueError("Camera does not reproduce the fixed native request")
            requests.append(item)
        if len(requests)!=20:
            raise ValueError("Expected twenty native regression cameras")
    else:
        with (folder/(split+".csv")).open() as f:
            rows = list(csv.DictReader(f))
        with np.load(folder/(split+".npz"),allow_pickle=False) as a:
            requests = [frame(f"{split}_{i:03d}", r["rgb_s"], p, a["K"], split=split, index=i,
                              rgb=r["rgb"],depth=r["depth"],depth_c2w=d.tolist(),
                              depth_timestamp_s=float(r["depth_s"]), raw_index=int(r["raw_index"]))
                        for i,(r,p,d) in enumerate(zip(rows,a["rgb_c2w"],a["depth_c2w"],strict=True))]
        if any(r["group"]!=split for r in rows):
            raise ValueError("Invalid query roster")
    with (run/"navigation/strict/input_depth_manifest.csv").open() as f:
        used = {r["depth_file"] for r in csv.DictReader(f)}
    with (folder/"frames.csv").open() as f:
        trained = {r["rgb"] for r in csv.DictReader(f) if r["training"] == "True"}
    if len(trained) != 362:
        raise ValueError("Expected 362 distinct training photos")
    for r in requests:
        r.update(engineering_depth=r["depth"] in used,training_rgb=r["rgb"] in trained)
    overlap = sum(r["engineering_depth"] for r in requests)
    if split!="gallery" and (overlap!=(12 if scene=="fr1" else 0) or any(r["training_rgb"] for r in requests)):
        raise ValueError(f"Unexpected overlap with engineering depths ({overlap}) or training RGB")
    if split=="gallery" and not all(r["training_rgb"] for r in requests):
        raise ValueError("All reference cameras must be training cameras")
    write(run/("poses_"+split)/"views.json",dict(manifest(requests),overlap=overlap))


class QueryMeasurements:
    """Use the same two-time z buffer as training, with a different read-only list."""
    registered_depth = Survey.registered_depth
    rgb = Survey.rgb

    def __init__(self, rows, raw, protocol):
        self.rows = rows
        self.root = raw
        self.config = protocol
        self.K = np.asarray(rows[0]["K"])
        self.native_rays = backproject(640,480,self.K).astype("f4")
        self.rgb_poses = np.asarray([r["c2w"] for r in rows])
        self.depth_poses = np.asarray([r["depth_c2w"] for r in rows])
        for r in rows:
            np.testing.assert_array_equal(r["K"],self.K)


def measure(run, raw, split):
    source = run/("poses_"+split)/"views.json"
    requests = read(source)["frames"]
    data = QueryMeasurements(requests, raw, read(run/"survey/protocol.json"))
    out = run/("real_"+split)
    (out/"frames").mkdir(parents=True)
    (out/"depth").mkdir()
    records=[]
    for i,r in enumerate(requests):
        name = r["id"]
        target = out/"frames"/(name+".png")
        write_rgb(target,data.rgb(i))
        row = dict(id=name,image=str(target.relative_to(out)),sha256=sha(target),status="PASS",
                   source=r["rgb"],source_sha256=sha(raw/r["rgb"]))
        if split!="gallery":
            z,valid = data.registered_depth(i,640,480)
            if not valid.any():
                raise ValueError(f"No measured pixels for {name}")
            path = out/"depth"/(name+".npy")
            np.save(path,z)
            row.update(depth=str(path.relative_to(out)),valid=int(valid.sum()),depth_source=r["depth"])
        records.append(row)
    write(out/"render_manifest.json",dict(frames=records,backend="raw RGB",requests_sha256=sha(source)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=["poses","reference"])
    cli.add_argument("split",choices=["gallery","dev","confirm"])
    cli.add_argument("--run",type=Path,required=True)
    cli.add_argument("--raw",type=Path,required=True)
    args=cli.parse_args()
    (views if args.mode=="poses" else measure)(args.run,args.raw,args.split)
