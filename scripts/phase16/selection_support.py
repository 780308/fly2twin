"""Trace historical ICL low-view lost surfaces through each released build and atlas."""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from scripts.phase12.runner import lock
from scripts.phase12.runtime import read, sha, write
from scripts.phase14.support import trace
from scripts.phase15.loss import Inputs, by_id
from scripts.phase15.select_features import image_points
from scripts.phase15.select_verify import model_geometry
from scripts.phase15.select_worker import save_table
from scripts.phase16.selection import GROUPS, NEW, R16, rows
from scripts.phase16.selection_build import DEV_PLAN, REFERENCE, SelectionLab
from scripts.phase16.selection_evidence import OLD_BUILD


GRID = slice(6, None, 12)
TOLERANCE = .05


def diagnostics(root, group):
    return root / ("observe" if root == OLD_BUILD else "diagnostic") / group / "dev"


def observed(path, checked):
    doc = checked.json(path / "manifest.json")
    if doc["errors"] or doc["requests_sha256"] != checked.digest(DEV_PLAN):
        raise ValueError("Observation does not match the frozen ICL requests")
    return by_id(doc["frames"])


def checked_rgb(path, digest, checked):
    rgb = cv2.imdecode(np.frombuffer(checked.data(path, digest), dtype="uint8"), cv2.IMREAD_COLOR)
    if rgb is None or rgb.shape != (480, 640, 3):
        raise ValueError(f"Invalid RGB {path}")
    return rgb


def cohort(checked):
    """Old G36 Q20 success and old T36 Q20 failure on a fixed, independently sampled grid."""
    from scripts.phase13.mesh import rays as pixel_rays

    camera = [r for r in checked.json(DEV_PLAN)["frames"] if r["height_m"] == .18]
    reference = checked.json(REFERENCE / "manifest.json")
    if reference["input_sha256"] != checked.digest(DEV_PLAN):
        raise ValueError("Reference capture differs from the dev roster")
    gold = by_id(reference["frames"])
    histories = [diagnostics(OLD_BUILD, key) for key in ("G36", "T36")]
    renders = [observed(path, checked) for path in histories]
    y, x = (i[GRID, GRID].ravel() for i in np.mgrid[:480, :640])
    cells = defaultdict(list)
    total_lattice_valid = 0
    g_good_t_bad = 0
    t_good_g_bad = 0
    for req in camera:
        q = req["id"]
        if gold[q]["c2w"] != req["c2w"] or gold[q]["K"] != req["K"]:
            raise ValueError(f"Reference camera changed {q}")
        z = checked.npy(REFERENCE / gold[q]["z"], gold[q]["sha256"]["z"])[y, x]
        valid = np.isfinite(z) & (z > 0)
        total_lattice_valid += int(valid.sum())
        z_values = [checked.npy(folder / "z" / (q + ".npy"), manifest[q]["z_sha256"])[y, x]
                    for folder, manifest in zip(histories, renders, strict=True)]
        g_good, t_good = [(value > 0) & np.isfinite(value) & (np.abs(value - z) <= .20) for value in z_values]
        support = valid & g_good & ~t_good
        g_good_t_bad += int(support.sum())
        t_good_g_bad += int((valid & t_good & ~g_good).sum())
        u = x[support]
        v = y[support]
        z_ref = z[support]
        rgb = checked_rgb(REFERENCE / gold[q]["rgb"], gold[q]["sha256"]["rgb"], checked)[v, u]
        pose = np.asarray(req["c2w"])
        homogeneous = np.column_stack([u, v, np.ones(len(u))])
        world_rays = np.linalg.solve(req["K"], homogeneous.T).T @ pose[:3, :3].T
        xyz = pose[:3, 3] + world_rays * z_ref[:, None]
        render_dirs = pixel_rays(640, 480, np.asarray(req["K"]))[v, u] @ pose[:3, :3].astype("f4").T
        starts = pose[:3, 3].astype("f4") + .05 * render_dirs
        rays = np.column_stack([starts, render_dirs])
        cells[q] = dict(segment=req["segment"], u=u, v=v, z_ref=z_ref, rgb=rgb, xyz=xyz, rays=rays,
                        old_t_missing=z_values[1][support] == 0)
    assert len(camera) == 40 and (total_lattice_valid, g_good_t_bad, t_good_g_bad) == (84632, 19643, 216)
    return cells, dict(valid_low_lattice=total_lattice_valid, old_G36_good_T36_bad=g_good_t_bad,
                       old_T36_good_G36_bad=t_good_g_bad)


def support_at_input(raw, frame, xyz, checked):
    blob = checked.data(raw / frame["depth"], frame["sha256"]["depth"])
    image = cv2.imdecode(np.frombuffer(blob, dtype="uint8"), cv2.IMREAD_UNCHANGED)
    uv, z = image_points(xyz, np.asarray(frame["c2w"]), np.asarray(frame["K"]))
    inside = np.flatnonzero((z >= .5) & (z <= 6.) & (uv[:, 0] >= -.5) & (uv[:, 0] < 639.5)
                           & (uv[:, 1] >= -.5) & (uv[:, 1] < 479.5))
    u, v = np.rint(uv[inside]).astype(int).T
    measured = image[v, u] / 5000.
    support = np.zeros(len(xyz), dtype=bool)
    support[inside] = (measured > 0) & (np.abs(measured - z[inside]) <= TOLERANCE)
    return support


def trace_group(root, group, cells, added, checked):
    raw, model = root / "inputs" / group, root / "build" / group
    bundle = checked.json(raw / "manifest.json")
    audit = checked.json(model / "audit.json")
    if audit["input_sha256"] != checked.digest(raw / "manifest.json"):
        raise ValueError("Construction input digest mismatch")
    scene, labels, source_ordinals, layout = model_geometry(model)
    for path, key in (("survey/registered_rgbd_tsdf.ply", "mesh_sha256"), ("layout/layout.npz", "layout_sha256")):
        checked.digest(model / path, layout[key])
    frames = bundle["frames"]
    names = np.array([row["id"] for row in frames])
    xyz = np.concatenate([chunk["xyz"] for chunk in cells.values()])
    rays = np.concatenate([chunk["rays"] for chunk in cells.values()])
    z_targets = np.concatenate([chunk["z_ref"] for chunk in cells.values()])
    counts = trace(raw, frames, xyz)
    assert len(counts) == len(xyz)
    distance = scene.compute_distance(o3d.core.Tensor(xyz.astype("float32")), nthreads=4).numpy()
    actual = scene.cast_rays(o3d.core.Tensor(rays), nthreads=4)
    z_mesh = actual["t_hit"].numpy() + .05
    valid_mesh = (z_mesh >= .05) & (z_mesh <= 10.)
    q5 = valid_mesh & (np.abs(z_targets - z_mesh) <= .05)
    q20 = valid_mesh & (np.abs(z_targets - z_mesh) <= .20)
    face = actual["primitive_ids"].numpy()
    source = np.full(len(xyz), -1, dtype=int)
    face_labels = labels[face[q20]]
    source[q20] = np.where(face_labels >= 0, source_ordinals[np.maximum(face_labels, 0)], -1)
    source_is_low = (source >= 0) & np.char.endswith(names[np.maximum(source, 0)], "_h018")
    new_indices = [i for i, row in enumerate(frames) if row["site"] in added and row["height_m"] == .18]
    if len(new_indices) != len(added):
        raise ValueError("Missing frozen added low frame")
    new_support = np.zeros(len(xyz), dtype=np.uint8)
    source_added_agrees = np.zeros(len(xyz), dtype=bool)
    for ordinal in new_indices:
        support = support_at_input(raw, frames[ordinal], xyz, checked)
        new_support += support
        source_added_agrees |= support & (source == ordinal)
    source_is_added = np.isin(source, new_indices)
    observed_root = diagnostics(root, group)
    products = observed(observed_root, checked)
    rendered_error = np.full(len(xyz), np.nan, dtype="float32")
    reference_shift = 0
    for key, chunk in cells.items():
        keep = slice(reference_shift, reference_shift + len(chunk["u"]))
        reference_shift = keep.stop
        u, v = chunk["u"], chunk["v"]
        image_z = checked.npy(observed_root / "z" / (key + ".npy"), products[key]["z_sha256"])[v, u]
        np.testing.assert_array_equal(valid_mesh[keep], image_z > 0)
        np.testing.assert_allclose(np.where(valid_mesh[keep], z_mesh[keep], 0), image_z, atol=3e-5, rtol=0)
        rgb = checked_rgb(observed_root / "rgb" / (key + ".png"), products[key]["rgb_sha256"], checked)[v, u]
        values = np.abs(rgb.astype("f4") - chunk["rgb"]).mean(axis=1)
        rendered_error[keep] = np.where(q20[keep], values, np.nan)
    return dict(support=counts[:, 5], low_support=counts[:, 8], replacement_support=new_support,
                distance=distance, hit_valid=valid_mesh, q5=q5, q20=q20,
                source=np.where(source >= 0, names[np.maximum(source, 0)], ""),
                source_low=source_is_low, source_added=source_is_added, source_added_agrees=source_added_agrees,
                rendered_rgb_l1=rendered_error)


def summaries(cells, traced, out):
    selections = []
    start = 0
    for key, cell in cells.items():
        end = start + len(cell["u"])
        selections.append((key, cell["segment"], slice(start, end)))
        start = end
    t_no_support = traced["T36"]["support"] == 0
    assert int(t_no_support.sum()) == 17630
    summary, witnesses = [], []
    for group, values in traced.items():
        for key, segment, rng in [("all", "all", slice(None)), *selections]:
            cases = {name: v[rng] for name, v in values.items()}
            no_support = t_no_support[rng]
            mode = no_support & (cases["support"] > 0)
            agrees = mode & cases["q20"]
            assigned = agrees & (cases["source"] != "")
            summary.append(dict(group=group, id=key, segment=segment, historical_G_success_T_failure=len(no_support),
                                baseline_zero_support=int(no_support.sum()), zero_support=int((cases["support"] == 0).sum()),
                                one_or_two_support=int(((cases["support"] > 0) & (cases["support"] < 3)).sum()),
                                three_or_more_support=int((cases["support"] >= 3).sum()),
                                low_support=int((cases["low_support"] > 0).sum()), within_mesh_5cm=int((cases["distance"] <= .05).sum()),
                                first_hit_q5=int(cases["q5"].sum()), first_hit_q20=int(cases["q20"].sum()),
                                missing=int((~cases["hit_valid"]).sum()), any_texture=int((cases["source"] != "").sum()),
                                low_texture=int(cases["source_low"].sum()), added_station_texture=int(cases["source_added"].sum()),
                                added_station_support=int((cases["replacement_support"] > 0).sum()),
                                baseline_zero_new_support=int(mode.sum()),
                                baseline_zero_new_support_q20=int(agrees.sum()),
                                baseline_zero_new_support_q20_texture=int(assigned.sum()),
                                baseline_zero_new_support_q20_new_texture=int((assigned & cases["source_added"]).sum()),
                                baseline_zero_new_support_q20_new_texture_input_confirms=
                                int((assigned & cases["source_added_agrees"]).sum()),
                                mean_rgb_l1_on_q20=float(np.nanmean(cases["rendered_rgb_l1"])) if cases["q20"].any() else ""))
            if key == "all":
                continue
            for label, mask in (
                ("new_support_first_hit_added_texture", assigned & cases["source_added_agrees"]),
                ("new_support_but_first_hit_bad", mode & ~cases["q20"]),
                ("still_zero_support", no_support & (cases["support"] == 0)),
                ("texture_after_first_hit", assigned),
            ):
                hits = np.flatnonzero(mask)
                if hits.size:
                    i = hits[0]
                    cell = cells[key]
                    witnesses.append(dict(group=group, id=key, category=label,
                                          u=int(cell["u"][i]), v=int(cell["v"][i]),
                                          z_ref_m=float(cell["z_ref"][i]), xyz_m=cell["xyz"][i].tolist(),
                                          raw_support=int(cases["support"][i]),
                                          raw_low_support=int(cases["low_support"][i]),
                                          added_low_support=int(cases["replacement_support"][i]),
                                          mesh_distance_m=float(cases["distance"][i]),
                                          first_hit_q20=bool(cases["q20"][i]), texture_frame=str(cases["source"][i])))
    save_table(out / "support.csv", summary)
    save_table(out / "witnesses.csv", witnesses)
    identity = {
        "query_id": np.concatenate([np.full(len(chunk["u"]), key) for key, chunk in cells.items()]),
        **{k: np.concatenate([cell[k] for cell in cells.values()]) for k in ("u", "v", "z_ref", "xyz", "old_t_missing")},
    }
    np.savez_compressed(out / "cohort.npz", **identity,
                        **{f"{group}_{key}": values for group, v in traced.items() for key, values in v.items()})


def worker(config_path, out):
    cv2.setNumThreads(1)
    checked = Inputs()
    config = checked.json(config_path)
    cells, counts = cohort(checked)
    traced = {}
    for group, path in config["paths"].items():
        traced[group] = trace_group(Path(path), group, cells, config["added"].get(group, []), checked)
        print(group, len(traced[group]["support"]), "historical failed points traced", flush=True)
    summaries(cells, traced, out)
    write(out / "audit.json", dict(cohort=counts, support_tolerance_m=TOLERANCE,
                                  reopened_intersection_atol_m=3e-5,
                                  render_near_far_m=[.05, 10],
                                  model_faces="Registered TSDF triangles, identical to reopened USD triangles",
                                  read_and_checked_in_python=checked.opened))


def run(name, build_run):
    builder = (R16 / build_run).resolve()
    if builder.parent != R16 or not builder.name.startswith("build_"):
        raise ValueError("Expected new build root")
    lab = SelectionLab(name, False, None, purpose="support")
    arms = {"G36": str(OLD_BUILD), **{k: str(builder) for k in GROUPS}}
    locked = read(NEW / "preaudit.json")["net_changes"]
    config_path = lab.run / "inputs.json"
    write(config_path, {"paths": arms, "added": {k: v["add"] for k, v in locked.items()}})
    mounts = [config_path, DEV_PLAN, REFERENCE / "manifest.json", REFERENCE / "z", REFERENCE / "rgb",
              diagnostics(OLD_BUILD, "T36") / "manifest.json", diagnostics(OLD_BUILD, "T36") / "z"]
    for name, root in arms.items():
        root = Path(root)
        raw, model, obs = root / "inputs" / name, root / "build" / name, diagnostics(root, name)
        mounts.extend([raw / "manifest.json", raw / "depth", model / "audit.json",
                       model / "layout/layout.npz", model / "layout/layout.json",
                       model / "survey/registered_rgbd_tsdf.ply", obs / "manifest.json", obs / "z", obs / "rgb"])
    with lock(lab.run / ".lock"):
        result = lab.stage("trace", ["scripts.phase16.selection_support", "worker", config_path, lab.run / "trace"],
                           mounts)
    for key in ("support.csv", "witnesses.csv"):
        save_table(NEW / key, rows(result / key))
    audit = read(result / "audit.json")
    state = read(lab.run / "_state/trace.json")
    trace_result = lab.run / "_attempts" / state["attempt"] / "trace" / "open.trace"
    write(NEW / "support_audit.json", {
        "run": str(lab.run), "wall_s": state["seconds"], "worker_cpu_s": state["worker_cpu_s"],
        "peak_rss_kib": state["peak_rss_kib"], "read_count": state["read_count"],
        "read_trace": str(trace_result), "read_trace_sha256": sha(trace_result),
        "cohort_sha256": sha(result / "cohort.npz"), "cohort": audit["cohort"],
        "support_csv_sha256": sha(NEW / "support.csv"), "witnesses_csv_sha256": sha(NEW / "witnesses.csv"),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    primary = modes.add_parser("run")
    primary.add_argument("--name", default="support_001")
    primary.add_argument("--build-run", default="build_001")
    primary.set_defaults(action=run)
    child = modes.add_parser("worker")
    child.add_argument("config_path", type=Path)
    child.add_argument("out", type=Path)
    child.set_defaults(action=worker)
    options = vars(parser.parse_args())
    options.pop("action")(**options)


if __name__ == "__main__":
    main()
