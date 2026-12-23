"""Replay the six preregistered FR3 oriented-geometry cases against composed USD."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from ..freeze import QUERIES, RADIUS, digest, write_frozen
from ..geometry import FLOOR_PRIM, SurfaceChecker
from .scene import OBSTACLES, Shape, read_scene, stable_pose
from .sweep import EROSION_M, MICRO_BRIDGE_M, TURN_STEP_DEG, Kernel, Motion, Triangles, aggregate, route_motions, sections


D_IDS = ("s4-13", "s4-04", "s2-02", "s2-05")


def compile_kernel(out):
    source = Path(__file__).with_name("distance.cpp")
    shared = out / "distance.so"
    command = ["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-shared", "-fPIC", str(source), "-o", str(shared)]
    start = perf_counter()
    with (out / "compiler.log").open("x") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        code = process.wait()
    write_frozen(out / "compiler.json", {"command":command,"pid":process.pid,"exit":code,
                                       "seconds":perf_counter()-start,"source_sha256":digest(source)})
    if code:
        raise SystemExit(code)
    return Kernel(shared)


def kernel_controls(kernel):
    at = np.zeros(3)
    checks = []
    for name, kind, xyz, x, start, end, expected, collision in (
        ("box_translation", "Cube", [.1,.1,.1], .5, at, np.array([.25,0.,0.]), .15, False),
        ("sphere_sweep", "Sphere", [.03,0,0], .04, at, np.array([.1,0.,0.]), 0., True),
        ("exact_cylinder_clear", "Cylinder", [.03,.05,0], .04, at, at, .01, False),
        ("exact_cylinder_overlap", "Cylinder", [.03,.05,0], .02, at, at, 0., True),
        ("box_above_triangle", "Cube", [.1,.1,.1], .1, np.array([0.,0.,.40]), np.array([0.,0.,.40]), .10, False),
    ):
        pose = Motion(name,start,end,0)
        polygon = np.array([[[x,-.2,-.2],[x,.2,-.2],[x,0.,.2]]])
        part = Shape(name,kind,2,np.array(xyz),at,np.eye(3),.003,0.,False)
        result = kernel.distances(part,pose,np.eye(3),Triangles(polygon),0.,0.)
        if not result["lower_m"] <= expected <= result["upper_m"] or result["certified_overlap"] != collision:
            raise ValueError(f"Invalid analytical distance witness {name}: {result}")
        checks.append({"test":name,"expected_gap_m":expected,"expected_overlap":collision,"result":result})
    return checks


def input_cases(fr3, root):
    query_path = fr3 / QUERIES
    d = root / "physical/admission_001/pass_01/fr3/dev/habitat"
    prior = root / "physical/run_001/fr3_dev_d/paths.json"
    route = fr3 / "A/scene/route.json"
    if digest(route) != digest(fr3 / "navigation/route.json"):
        raise ValueError("Frozen 0.25 m route differs from the A scene route")
    receipt = json.loads((d/"receipt.json").read_text())
    if receipt["queries_sha256"] != digest(query_path) or receipt["status"] != "PASS":
        raise ValueError("Expected locked FR3 development D proposals")
    frozen = {row["id"]:row for row in json.loads(query_path.read_text())["paths"] if row["split"] == "dev"}
    d_proposals = {row["id"]:row for row in json.loads((d/"paths.json").read_text())["paths"]}
    previous = {row["id"]:row for row in json.loads(prior.read_text())["paths"]}
    cases = []
    for key in D_IDS:
        request, proposal = frozen[key], d_proposals[key]
        if (not proposal["reachable"] or not proposal["waypoints"] or not all(request[side] == proposal[side]
                                                                            for side in ("start","goal"))):
            raise ValueError(f"FR3 D original endpoints changed: {key}")
        if proposal["waypoints"] != previous[key]["connectivity"]["external"]["waypoints"]:
            raise ValueError(f"FR3 D path differs from previous development appraisal: {key}")
        cases.append({"id":key,"source":"frozen_dev_D", "start":request["start"],"goal":request["goal"],
                      "waypoints":proposal["waypoints"]})
    cases.append({"id":"s1-04","source":"frozen_dev_straight_control","start":frozen["s1-04"]["start"],
                  "goal":frozen["s1-04"]["goal"],"waypoints":[]})
    auto = [point+[0.] for point in json.loads(route.read_text())["waypoints_xy_m"]]
    if len(auto) != 2 or abs(np.linalg.norm(np.subtract(*auto))-.25) > 1e-8:
        raise ValueError("The approved automatic route must be the two-point 0.25 m control")
    cases.append({"id":"automatic_025","source":"frozen_automatic_control","start":auto[0],"goal":auto[-1],"waypoints":[]})
    return cases, {str(path):digest(path) for path in (query_path,d/"receipt.json",d/"paths.json",prior,route)}


def native_reference(root, height):
    out = root / "physical/wheel_001/fr3"
    record = out / "record.json"
    poses = out / "drive/rigid_link_poses.jsonl"
    rows = [json.loads(line) for line in poses.read_text().splitlines()]
    samples = [row for row in rows if 101 <= row["tick"] <= 120]
    if json.loads(record.read_text())["status"] != "PASS" or len(samples) != 20:
        raise ValueError("The FR3 native control needs the approved rigid-link trajectory")
    bases = np.array([row["links_xyzw"]["Base"] for row in samples])
    rotation = Rotation.from_quat(bases[:,3:])
    links = {}
    for key in ("LeftWheel","RightWheel","Support0"):
        other = np.array([row["links_xyzw"][key][:3] for row in samples])
        offset = rotation.inv().apply(other-bases[:,:3])
        links[key] = {"stable_center_offset_in_base_m":np.median(offset,axis=0).tolist(), "range_m":np.ptp(offset,axis=0).tolist()}
    return {"status":"PASS", "record_sha256":digest(record),"rigid_poses_sha256":digest(poses),
            "FR3_stable_base_height_m":float(np.median(bases[:,2])), "FR1_reference_base_height_m":float(height),
            "FR3_minus_FR1_reference_height_m":float(np.median(bases[:,2])-height), "contacts":links}


def write_table(path, cases):
    with path.open("x",newline="") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(["case","source","circle_status","oriented_status","obstacle_gap_lower_m","obstacle_gap_upper_m",
                         "obstacle_shape","obstacle_triangle","non_support_floor_gap_lower_m","all_three_contacts_supported",
                         "full_projected_footprint_observed","start_turn_status","goal_turn_status","seconds"])
        for case in cases:
            summary = case["travel_summary"]
            witness = summary["obstacle_witness"] or {}
            writer.writerow([case["id"],case["source"],case["circular"]["status"],summary["status"],
                             summary["obstacle_gap_lower_m"],summary["obstacle_gap_upper_m"],witness.get("shape"),
                             witness.get("obstacle",{}).get("triangle"),summary["non_support_floor_gap_lower_m"],
                             summary["all_three_contacts_supported"],summary["full_projected_footprint_observed"],
                             case["terminal_summaries"]["start_turn"]["status"],case["terminal_summaries"]["goal_turn"]["status"],case["seconds"]])


def run(root,out,turn_step_deg):
    start = perf_counter()
    if not 0 < turn_step_deg <= TURN_STEP_DEG:
        raise ValueError(f"Angular sample spacing must be positive and at most {TURN_STEP_DEG} degrees")
    root = root.resolve(strict=True)
    out.mkdir(parents=True,exist_ok=False)
    if shutil.disk_usage(out).free < 50*1024**3:
        raise RuntimeError("50 GiB free disk reserve required")
    cpus = sorted(os.sched_getaffinity(0))[:5]
    os.sched_setaffinity(0,cpus)
    kernel = compile_kernel(out)
    write_frozen(out/"kernel_controls.json",kernel_controls(kernel))
    fr3 = root/"fr3/run_001"
    cases, inputs = input_cases(fr3, root)
    stage = fr3/"A/scene/scene.usda"
    floor, obstacles, composition, shapes, offsets, parked_yaw = read_scene(stage)
    nominal, uncertainty, pose_receipt = stable_pose(root/"fr1/run_002")
    offsets = {"floor":offsets[FLOOR_PRIM], "obstacles":offsets[OBSTACLES]}
    code = {path.name:digest(path) for path in Path(__file__).parent.iterdir() if path.suffix in (".py", ".cpp")}
    write_frozen(out/"inputs.json", {"pid":os.getpid(),"cpus":cpus,"source_git":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                                    "code_sha256":code,
                                    "input_sha256":inputs,"composition":composition,"shapes":[s.receipt() for s in shapes],
                                    "contact_offsets_m":offsets,"stable_pose":pose_receipt, "authored_base_parking_yaw_rad":parked_yaw,
                                    "native_FR3_control_readback":native_reference(root,nominal[0]),
                                    "micro_bridge_m":MICRO_BRIDGE_M,"turn_step_deg":turn_step_deg,"erosion_certificate_m":EROSION_M})
    obstacle_mesh = Triangles(obstacles)
    circle = SurfaceChecker(floor,obstacles)
    records = []
    for case in cases:
        started = perf_counter()
        travel, terminal, lengths = route_motions(case["start"],case["goal"],case["waypoints"],nominal[0],parked_yaw,turn_step_deg)
        def sweep(motions):
            return sections(motions,shapes,offsets,kernel,floor,obstacle_mesh,nominal[1],nominal[2],uncertainty)
        travel_rows = sweep(travel)
        terminal_rows = {key:sweep(motions) for key,motions in terminal.items()}
        circular = circle.sweep([case["start"],*case["waypoints"],case["goal"]],RADIUS)
        record = case | {"segment_lengths_m":lengths,"travel_summary":aggregate(travel_rows),
                         "terminal_summaries":{key:aggregate(rows) for key,rows in terminal_rows.items()},
                         "travel_headings_rad":[{"label":m.label,"yaw":m.yaw} for m in travel if m.unseen_half_angle==0],
                         "circular":circular,"seconds":perf_counter()-started}
        write_frozen(out/f"{case['id']}.json",record|{"travel":travel_rows,"terminal":terminal_rows})
        records.append(record)
        print(json.dumps({"case":case["id"],"circle":circular["status"],"oriented":record["travel_summary"]["status"],
                          "obstacle_lower_m":record["travel_summary"]["obstacle_gap_lower_m"],"seconds":record["seconds"]}),flush=True)
    write_frozen(out/"summary.json",{"cases":records,"seconds":perf_counter()-start,"pid":os.getpid()})
    write_table(out/"oriented_cases.csv",records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--turn-step-deg",type=float,default=TURN_STEP_DEG)
    run(**vars(parser.parse_args()))
