"""Independently evaluate the engineering-map CPU PhysX ride pair."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from numba import njit
import numpy as np


@njit(cache=False)
def rectangle_dist(a,b,x0,y0,dx):
    """Exact distance from XY segment to a closed square."""
    d=b-a
    lo,hi=0.,1.
    for k, lower in enumerate((x0,y0)):
        if abs(d[k])<1e-14:
            if not lower<=a[k]<=lower+dx:
                lo,hi=1.,0.
        else:
            t0=(lower-a[k])/d[k]
            t1=(lower+dx-a[k])/d[k]
            lo=max(lo,min(t0,t1))
            hi=min(hi,max(t0,t1))
    if lo<=hi:
        return 0.
    minimum=1e12
    norm=np.dot(d,d)
    for p in (a,b):
        x=max(x0-p[0],0.,p[0]-x0-dx)
        y=max(y0-p[1],0.,p[1]-y0-dx)
        minimum=min(minimum,x*x+y*y)
    if norm>1e-16:
        for x in (x0,x0+dx):
            for y in (y0,y0+dx):
                t=min(1.,max(0.,((x-a[0])*d[0]+(y-a[1])*d[1])/norm))
                xx=x-a[0]-t*d[0]
                yy=y-a[1]-t*d[1]
                minimum=min(minimum,xx*xx+yy*yy)
    return np.sqrt(minimum)


@njit(cache=False)
def exact_clearance(xy,state,origin,cell,radius):
    out=np.empty(len(xy)-1)
    for k in range(len(xy)-1):
        a,b=xy[k],xy[k+1]
        xmin,xmax=min(a[0],b[0]),max(a[0],b[0])
        ymin,ymax=min(a[1],b[1]),max(a[1],b[1])
        d=min(.50,xmin-origin[0],ymin-origin[1],origin[0]+state.shape[0]*cell-xmax,
              origin[1]+state.shape[1]*cell-ymax)
        xx0=max(0,int(np.floor((xmin-.50-origin[0])/cell)))
        xx1=min(state.shape[0],int(np.ceil((xmax+.50-origin[0])/cell))+1)
        yy0=max(0,int(np.floor((ymin-.50-origin[1])/cell)))
        yy1=min(state.shape[1],int(np.ceil((ymax+.50-origin[1])/cell))+1)
        for i in range(xx0,xx1):
            for j in range(yy0,yy1):
                if state[i,j] != 0:
                    d=min(d,rectangle_dist(a,b,origin[0]+i*cell,origin[1]+j*cell,cell))
        out[k]=d-radius
    return out


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def cfg(path):
    with np.load(path) as a:
        return a["state_2d"],a["grid_origin_m"][:2],float(a["resolution_m"]),float(a["envelope_radius_m"])


def metrics(work, assets, strict, mapped, margin):
    p=json.loads((work/"physics_validation.json").read_text())
    summary=p["native_metrics"]
    with (work/summary["trajectory_file"]).open() as f:
        rows=list(csv.DictReader(f))
    with (work/summary["contact_file"]).open() as f:
        contacts=list(csv.DictReader(f))
    xy=np.array([[float(r[k]) for k in ("x_m","y_m")] for r in rows])
    speed=np.array([float(r["speed_m_s"]) for r in rows])
    yaw=np.array([float(r["wz_rad_s"]) for r in rows])
    time=np.array([float(r["t_s"]) for r in rows])
    settle=np.array([r["phase"]=="settle" for r in rows])
    support=np.array([float(r["floor_force_N"])>0 for r in rows])
    posit=[r for r in contacts if r["kind"]!="ground" and float(r["normal_impulse_N_s"])>0.]
    exact=exact_clearance(xy,*mapped)
    strict_d=exact_clearance(xy,*strict)
    still=(time>=time[-1]-.5)
    lengths=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    route=np.array(json.loads((assets/"route.json").read_text())["waypoints_xy_m"])
    measured_end=float(np.linalg.norm(xy[-1]-route[-1]))
    tracking=np.array([float(row["tracking_error_m"]) for row in rows if row["tracking_error_m"]!=""])
    serialized_guard=np.array([float(row["map_swept_clearance_m"]) for row in rows])
    assert (np.allclose(np.diff(time),1/120) and abs(summary["path_length_m"]-sum(lengths))<1e-10
            and abs(summary["end_error_m"]-measured_end)<1e-10)
    m={"rows_n":len(rows),"elapsed_s":float(time[-1]),"trajectory_sha256":sha(work/summary["trajectory_file"]),
       "contacts_sha256":sha(work/summary["contact_file"]),"positive_nonground_impulses":len(posit),
       "guard_stops_n":summary["guard_stops_n"],"waypoints_completed":len(summary["waypoints"]),
       "waypoints_planned":summary["planned_waypoints_n"],"exact_minimum_m":float(exact.min()),
       "logged_minimum_m":float(serialized_guard.min()),
       "strict_minimum_same_motion_m":float(strict_d.min()),
       "distance_in_sections_below_strict_margin_m":float(lengths[strict_d<margin].sum()),
       "terminal_distance_m":measured_end,
       "terminal_speed_05s_m_s":float(speed[still].max()),"terminal_yaw_05s_rad_s":float(abs(yaw[still]).max()),
       "supported_samples_after_settle":int(support[~settle].sum()),
       "samples_after_settle":int((~settle).sum()),
       "native_support_samples_after_settle":summary["supported_after_settling_samples_n"],
       "native_total_samples_after_settle":summary["after_settling_samples_n"],
       "tracking_rmse_m":summary["tracking_rmse_m"],"tracking_readback_rmse_m":float(np.sqrt(np.mean(tracking**2))),
       "slip_p95":summary["slip_abs_ratio_p95"],"slip_wheel_samples":summary["slip_wheel_samples_n"],
       "actual_xy_m":float(lengths.sum()),"drive_only_m":p["actual_xy_path_while_driving_m"]}
    m["gates"]={"zero_contact_and_guard":len(posit)==0 and m["guard_stops_n"]==0,
                "all_waypoints":m["waypoints_completed"]==m["waypoints_planned"],
                "sweep_clearance":min(m["exact_minimum_m"],m["logged_minimum_m"])>=margin,
                "goal_within_25mm":m["terminal_distance_m"]<=.025,
                "stopped":m["terminal_speed_05s_m_s"]<=.02 and m["terminal_yaw_05s_rad_s"]<=.08,
                "support_ge_975":summary["supported_after_settling_samples_n"]/summary["after_settling_samples_n"]>=.975}
    return m


def main(a):
    a.out.mkdir(parents=True,exist_ok=False)
    strict=cfg(a.strict)
    mapped=cfg(a.t0_assets/"costmap.npz")
    with np.load(a.map_evidence) as d:
        filled=d["interpolated_ground_mask"]
        direct=d["direct_new_free"]
    assert np.array_equal(mapped[0]==0,(strict[0]==0)|direct|filled)
    assert np.array_equal(mapped[0]==1,strict[0]==1)
    common_files=("route.json","costmap.npz","measured_collision.usdc","burger_dynamics.usda",
                  "dynamic_scene.usdc","model.json","replay.json")
    shared={n:sha(a.t0_assets/n) for n in common_files}
    assert all(sha(a.t2_assets/n)==v for n,v in shared.items())
    margin=.12071067811865475
    t0=metrics(a.t0_run,a.t0_assets,strict,mapped,margin)
    t2=metrics(a.t2_run,a.t2_assets,strict,mapped,margin)
    pair={"rmse_increase_m":t2["tracking_rmse_m"]-t0["tracking_rmse_m"],
          "terminal_error_increase_m":t2["terminal_distance_m"]-t0["terminal_distance_m"],
          "absolute_relative_path_difference":abs(t2["actual_xy_m"]-t0["actual_xy_m"])/t0["actual_xy_m"],
          "slip_p95_increase":t2["slip_p95"]-t0["slip_p95"]}
    gates={k:pair[k]<=limit for k,limit in zip(pair,(.005,.005,.02,.10))}
    passed=all(gates.values()) and all(t0["gates"].values()) and all(t2["gates"].values())
    report={"status":"PASS" if passed else "FAIL","t0":t0,"t2":t2,"pair_deltas":pair,
            "pair_gate_checks":gates,"common_physics_file_sha256":shared,
            "same_trajectory_bytes":t0["trajectory_sha256"]==t2["trajectory_sha256"],
            "same_contact_bytes":t0["contacts_sha256"]==t2["contacts_sha256"],
            "modeled_hole_cells":int(filled.sum()),"hole_dependent_path_length_m":0. if not filled.any() else None}
    (a.out/"pair_readback.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    if not passed:
        raise SystemExit(1)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("strict","map-evidence","t0-assets","t2-assets","t0-run","t2-run","out"):
        p.add_argument("--"+name,required=True,type=Path)
    main(p.parse_args())
