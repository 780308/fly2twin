"""Check the one shared drive from actual contacts, dynamics and rigid-body poses."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.phase14.review.development import sha
from scripts.phase14.review.freeze import REPO, git, read


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    scene=REPO.parent/"fly2twin_work/phase14_robot_view/icl"
    run=scene/"drive_001"
    folder=run/"drive"
    state=read(run/"record.json")
    old=REPO.parent/"fly2twin_work/phase13_real2sim/icl/run_001/A/scene"
    physical=read(folder/"physics_validation.json")
    spec=read(folder/"case_spec.json")
    with (folder/"trajectory_tum_patrol.csv").open() as f:
        rows=list(csv.DictReader(f))
    with (folder/"contacts_tum_patrol.csv").open() as f:
        contacts=list(csv.DictReader(f))
    with (folder/"rigid_link_poses.jsonl").open() as f:
        link_rows=[json.loads(line) for line in f]
    assert len(rows)==len(link_rows) and len(rows)==2094
    def field(name):
        return np.array([float(r[name]) for r in rows])
    clock=np.arange(len(rows))/120
    np.testing.assert_allclose(field("t_s"),clock,atol=1e-11)
    after=np.array([r["phase"]!="settle" for r in rows])
    forces=field("floor_force_N")
    contact_kinds=Counter(r["kind"] for r in contacts)
    assert set(contact_kinds)=={"ground"} and all(r["collider"]=="/World/Collision/Floor" for r in contacts)
    real_contact_ticks={int(r["tick"]) for r in contacts if float(r["normal_impulse_N_s"])>0}
    support=int(np.count_nonzero(after & (forces>.01)))
    assert set(np.flatnonzero(after & (forces>.01)))<=real_contact_ticks
    xy=np.column_stack([field("x_m"),field("y_m")])
    error=np.linalg.norm(xy[-1]-np.array(spec["case"]["waypoints_xy_m"][-1]))
    distance=np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()
    final=clock>=clock[-1]-.5
    vmax=np.max(np.hypot(field("vx_m_s")[final],field("vy_m_s")[final]))
    wmax=np.max(abs(field("wz_rad_s")[final]))
    clearance=field("map_swept_clearance_m").min()
    events=[r["event"] for r in read(folder/"events.json")["events"]]
    assert events==["waypoint_reached","final_stop"] and not any(r["collision_paths"] for r in rows)
    assert support/after.sum()>=.975 and clearance>=.12071067811865475 and error<=.025 and vmax<.02 and wmax<=.08
    assert state["source"]==str(old) and spec["assets"]==physical["stage_assets_sha256"]
    assert all(sha(old/k)==h for k,h in spec["assets"].items())
    rig=read(scene/"main_001/rig/rig.json")
    assert sha(folder/"trajectory_tum_patrol.csv")==rig["trajectory"]
    assert sha(folder/"contacts_tum_patrol.csv")==rig["contacts"]
    assert sha(folder/"rigid_link_poses.jsonl")==rig["body_poses"]
    assert sha(run/"requests.json")==sha(scene/"main_001/rig/motion.json")
    cameras=read(run/"requests.json")["frames"]
    extrinsic=np.array([[0,0,1,.055],[-1,0,0,0],[0,-1,0,.17],[0,0,0,1]])
    errors=[]
    for camera in cameras:
        tick=camera["tick"]
        row=link_rows[tick]
        assert row["tick"]==tick and abs(row["t_s"]-camera["timestamp_s"])<1e-12 and abs(row["t_s"]-clock[tick])<1e-12
        raw=row["links_xyzw"]["Base"]
        base=np.eye(4)
        base[:3,3]=raw[:3]
        base[:3,:3]=Rotation.from_quat(raw[3:]).as_matrix()
        errors.append(float(np.max(np.abs(base@extrinsic-np.array(camera["c2w"])))))
    assert len(cameras)==9 and max(errors)<1e-12
    result=dict(status="PASS",run="drive_001",checked_utc=datetime.now(timezone.utc).isoformat(),
                cwd=str(REPO),command=shlex.join([sys.executable,"-B","-m","scripts.phase14.review.drive",str(args.out)]),
                python=sys.version.split()[0],repo_revision=git("rev-parse","HEAD").decode().strip(),reviewer_sha256=sha(Path(__file__)),
                original_world=str(old),physical_report_scene_label=physical["scene"],case_id=spec["case"]["id"],
                provenance_note="Legacy tum/tum_patrol labels. All loaded dependency identities verify against the ICL package.",
                asset_hash_checks=len(spec["assets"]),hashes={n:sha(folder/n) for n in
                ("trajectory_tum_patrol.csv","contacts_tum_patrol.csv","rigid_link_poses.jsonl","events.json","case_spec.json")},
                drives=1,clock_hz=120,sampled_ticks=len(rows),supported_nonsettling=support,nonsettling=int(after.sum()),
                contact_kind=dict(contact_kinds),events=events,travelled_xy_m=distance,end_error_m=error,
                observed_min_guard_clearance_m=clearance,last_half_second_peak_planar_speed_m_s=vmax,
                last_half_second_peak_yaw_rad_s=wmax,camera_replays=len(cameras),maximum_camera_matrix_residual=max(errors))
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["status"],support,after.sum(),error,vmax,wmax)


if __name__=="__main__":
    main()
