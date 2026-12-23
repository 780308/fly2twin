"""Recompute selected Phase XIII checks from the small files in Git. Python stdlib only."""
import argparse
import json
from math import dist, isclose
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]/"study/phase13/evidence"


def apply(matrix, vector):
    return [sum(a*b for a, b in zip(row, vector, strict=True)) for row in matrix]


def pixel():
    p = json.loads((HERE/"fr1_pixel.json").read_text())
    u, v = p["xy"]
    z = p["raw"]/5000.
    K = p["K"]
    xyz = [(u-K[0][2])*z/K[0][0], (v-K[1][2])*z/K[1][1], z]
    world = apply(p["depth_c2w"], xyz+[1])[:3]
    pose = p["camera_c2w"]
    r_inv = list(zip(*(row[:3] for row in pose[:3])))
    robot = apply(r_inv, [a-row[3] for a, row in zip(world, pose[:3])])
    x, y, depth = apply(p["camera_K"], robot)
    if depth <= 0 or dist(world, p["world_xyz"]) > 1e-6 or dist([x/depth, y/depth], p["projected_xy"]) > .001:
        raise ValueError("Calibration or pose mismatch")
    print(f"tick {p['tick']} at {p['tick']/120:.4f} s | raw {p['raw']} -> z {z:.3f} m")
    print("world m", [round(q, 5) for q in world])
    print(f"pixel ({x/depth:.3f}, {y/depth:.3f}) | z {depth:.5f} m | mesh {p['mesh_pixel_z_m']:.5f} m")


def photo():
    r = json.loads((HERE/"fr1_pilot.json").read_text())
    identical = sum(v["new"] == v["historical"] for v in r["checks"].values())
    traces = [v["trace"] for v in r["stages"].values() if "trace" in v] + [r["verify"]]
    forbidden = sum(len(v["forbidden_reads"]) for v in traces)
    m = r["physics"]["native_metrics"]
    if not (r["physics"]["status"] == "PASS" and isclose(m["path_length_m"], 1.517112, rel_tol=.01)):
        raise ValueError("Motion check failed")
    print(f"{identical}/{len(r['checks'])} matching assets and logs | forbidden reads {forbidden}")
    print(f"{m['samples_n']} ticks | {m['path_length_m']:.6f} m | {m['min_map_swept_clearance_m']*1000:.2f} mm")


def safety():
    data = json.loads((HERE/"icl_first.json").read_text())
    rows = data["rows"]
    for gt, wrong in (("BLOCKED","PASS"),("PASS","BLOCKED")):
        known = [r for r in rows if r["reference_body"] == gt]
        errors = [r["id"] for r in known if r["grid_body"] == wrong]
        print(f"GT {gt} -> grid {wrong}: {len(errors)}/{len(known)}", *errors)
    print(f"grid UNKNOWN {sum(r['grid_body']=='UNKNOWN' for r in rows)}/{len(rows)}")
    case = next(r for r in data["cases"] if r["id"] == "s2-08")
    radius = .134
    gap = case["reference"]["body"]["nearest_triangle_centerline_upper_m"] - radius
    grid = case["connectivity"]["grid"]["body"]
    print(f"s2-08 straight GT clearance {gap*1000:.2f} mm | grid {grid['status']} {grid['length_m']:.3f} m")


if __name__ == "__main__":
    topics = dict(photo=photo, pixel=pixel, safety=safety)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("topic", choices=topics)
    topics[cli.parse_args().topic]()
