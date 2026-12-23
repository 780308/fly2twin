"""Recompute selected Phase XIII checks from the small files in Git. Python stdlib only."""
import argparse
import csv
import json
from math import acos, degrees, dist, isclose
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


def pose_errors(q, g):
    # With world-from-camera rotation columns, tr(Rq^T Rg) is their Frobenius inner product.
    metres = dist([r[3] for r in q[:3]], [r[3] for r in g[:3]])
    trace = sum(q[i][j]*g[i][j] for i in range(3) for j in range(3))
    return metres, degrees(acos(min(1., max(-1., (trace - 1.)/2.))))


def retrieval():
    root = HERE.parent/"visual"
    def cameras(split):
        return {r["id"]: r["c2w"] for r in
                json.loads((root/f"cameras_fr3_{split}.json").read_text())["frames"]}
    g = cameras("gallery")
    if len(g) != 96:
        raise ValueError("Expected 96 gallery poses")
    for split in ("dev", "confirm"):
        q = cameras(split)
        with (root/f"fr3_{split}.csv").open() as f:
            rows = list(csv.DictReader(f))
        eligible = {}
        for key, pose in q.items():
            eligible[key] = {name for name, camera in g.items()
                             for t, r in [pose_errors(pose, camera)] if t <= .5 and r <= 30}
        n = len(q)
        available = sum(bool(v) for v in eligible.values())
        for arm in ("A", "B", "C"):
            scores = [row for row in rows if row["arm"] == arm]
            if len(scores) != n or {row["id"] for row in scores} != set(q):
                raise ValueError("Unexpected roster")
            top1 = top5 = 0
            for row in scores:
                key, ids = row["id"], row["first_five"].split()
                good = eligible[key]
                one, five = ids[0] in good, bool(set(ids) & good)
                if (str(one) != row["top1"] or str(five) != row["top5"]
                        or int(row["eligible_count"]) != len(good)):
                    raise ValueError(f"Incorrect label for {key}")
                top1 += one
                top5 += five
                if key == "dev_029" and arm == "A":
                    for name in ids[:2]:
                        m, deg = pose_errors(q[key], g[name])
                        print(f"{arm} {key} -> {name}  {m:.3f} m  {deg:.2f} deg  {name in good}")
            print(f"fr3 {split} {arm} top1 {top1}/{n} | matchable {top1}/{available} | top5 {top5}/{n}")


def conflict():
    sample = json.loads((HERE/"fr3_s4-13.json").read_text())
    x, y, z = sample["world_hit_m"]
    v = apply(sample["pose"]["c2w"], [a * sample["collision_z_m"] for a in sample["ray_camera"]] + [1])
    if dist(v[:3], [x, y, z]) > 1e-6:
        raise ValueError("Collision ray does not hit the reported point")
    foot = sample["paths"][-1][:2]
    gap = dist([x, y], foot) - sample["radius_m"]
    sweep = sample["sweep"]
    nearest = sweep["nearest_triangle_centerline_upper_m"] - sample["radius_m"]
    if not nearest <= gap < 0 or sweep["status"] != "BLOCKED":
        raise ValueError("Hit outside the expected footprint")
    print(f"s4-13 at {sample['pixel']} | ray hit z {1000*z:.2f} mm above floor")
    print(f"clearance at visible hit {1000*gap:.2f} mm | all triangles {1000*nearest:.2f} mm")
    print(f"optical z | A {sample['A_z_m']:.4f} m | C {sample['C_z_m']:.4f} m | USD {sample['collision_z_m']:.4f} m")


if __name__ == "__main__":
    topics = dict(photo=photo, pixel=pixel, safety=safety, retrieval=retrieval, conflict=conflict)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("topic", choices=topics)
    topics[cli.parse_args().topic]()
