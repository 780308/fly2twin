"""Read the actual wheel state, contacts and asset dependencies for both displays."""
import argparse
import csv
from pathlib import Path

import numpy as np

from scripts.phase12.runtime import read,sha,write
from .onboard import poses
from .wheels import both


def inspect(run):
    result = {}
    for arm,name in (("A","dry"),("B","dry_B")):
        root=run/name
        with (root/"trajectory_tum_patrol.csv").open() as f:
            records=list(csv.DictReader(f))
        def field(key):
            return np.array([float(r[key]) for r in records])

        trace=read(root/"physics_validation.json")
        for file, expected in trace["stage_assets_sha256"].items():
            if sha(run/arm/"scene"/file)!=expected:
                raise ValueError(f"Simulation did not consume the signed {file} for {arm}")
        n=trace["native_metrics"]
        duration=(len(records)-1)/120
        last=field("t_s")>=duration-.5
        xy=np.stack([field(k) for k in ("x_m","y_m")],axis=1)
        length=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum())
        clearance=float(field("map_swept_clearance_m").min())
        np.testing.assert_allclose(length,n["path_length_m"],atol=1e-8)
        np.testing.assert_allclose(clearance,n["min_map_swept_clearance_m"],atol=1e-8)
        support=n["supported_after_settling_samples_n"]/n["after_settling_samples_n"]
        wheels=both(field)
        checks=dict(wheel_joint_drive=all(min(w["accumulated_abs_rad"],w["integrated_speed_abs_rad"])>1
                                          for w in wheels.values()),
            length=abs(length/1.517112-1)<=.01, clearance=clearance>=.12071067811865475,
            waypoints=trace["criteria"]["completed_all_waypoints"] and n["end_error_m"]<=.025,
            clock=trace["trajectory_rate_hz"]==120 and len(records)==2408 and len(poses(root))==602,
            brake=bool(field("speed_m_s")[last].max()<.02 and abs(field("wz_rad_s")[last]).max()<=.08),
            support=support>=.975, guard=n["guard_stops_n"]==0,
            contacts=n["collision_events_n"]==0 and trace["all_nonsupport_contact_rows_n"]==0,
            engine_gates=trace["status"]=="PASS" and all(trace["criteria"].values()))
        if not all(checks.values()):
            raise ValueError(f"Motion checks failed: {checks}")
        result[arm]=dict(checks=checks, length_m=length, clearance_m=clearance, end_error_m=n["end_error_m"],
                         supported=n["supported_after_settling_samples_n"], denominator=n["after_settling_samples_n"],
                         final_speed_m_s=float(field("speed_m_s")[last].max()),
                         final_yaw_rad_s=float(abs(field("wz_rad_s")[last]).max()), ticks=len(records),
                         wheel_rotation=wheels,
                         hashes={file:sha(root/file) for file in
                                 ("trajectory_tum_patrol.csv","contacts_tum_patrol.csv","rigid_link_poses.jsonl")},
                         layers={file:sha(run/arm/"scene"/file) for file in
                                 ("measured_collision.usdc","costmap.npz","burger_dynamics.usda")})
    if result["A"]!=result["B"]:
        raise ValueError("Physical behavior changed when switching the display")
    write(run/"paired_physics/replay.json",dict(status="PASS",counted_physical_samples=1,**result))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",type=Path,required=True)
    inspect(cli.parse_args().run)
