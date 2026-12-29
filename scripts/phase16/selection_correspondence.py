"""Join sealed ICL LoFTR correspondences to original and reconstructed surfaces."""
import argparse
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from scripts.phase12.runner import lock
from scripts.phase12.runtime import read, sha, write
from scripts.phase14.localize.pnp import lift
from scripts.phase14.support import trace
from scripts.phase15.geometry import pose_error, validate, warp
from scripts.phase15.loss import Inputs, by_id
from scripts.phase15.select_verify import model_geometry
from scripts.phase15.select_worker import save_table
from scripts.phase16.selection import GROUPS, H14, NEW, OLD, R16, rows
from scripts.phase16.selection_build import DEV_PLAN, GALLERY_PLAN, REFERENCE, SelectionLab
from scripts.phase16.selection_evidence import OLD_BUILD
from scripts.phase16.selection_support import diagnostics, observed, support_at_input


WORLD_GALLERY = H14 / "capture/gallery_low/data"
LEGACY_FAILURES = ("dev2_08_h018", "dev2_09_h018", "dev3_00_h018",
                   "dev3_01_h018", "dev3_02_h018", "dev3_04_h018")
MODES = ("own", "fixed")


def indexed_fits(folder, checked):
    match = folder / "X/match"
    solve = folder / "X/solve"
    index = checked.json(match / "index.json")
    seal = checked.json(solve / "sealed.json")
    fits = checked.json(solve / "pairs.json", seal["candidates"])
    if seal["matches"] != index["output"]:
        raise ValueError("Matcher and solver use different correspondence bytes")
    with np.load(match / "matches.npz", allow_pickle=False) as data:
        checked.digest(match / "matches.npz", index["output"])
        points = data["points"]
        counts = data["counts"]
        slots = data["slots"]
    if len(fits) != len(index["pairs"]) or sum(counts) != len(points):
        raise ValueError("Invalid correspondence count")
    pieces = np.split(points, counts.cumsum()[:-1])
    cases = {}
    for row, fit, slot, array in zip(index["pairs"], fits, slots, pieces, strict=True):
        key = row["q"], row["g"]
        checksum = sha256(array.astype("<f8").tobytes()).hexdigest()
        if (key in cases or index["g"][slot] != key[1] or (fit["q"], fit["g"]) != key
                or len(array) != fit["matches"] or checksum != row["points_sha"] or checksum != fit["points_sha"]):
            raise ValueError("Inconsistent match inversion")
        cases[key] = fit, array
    return cases


def outcome(winner, target):
    if winner["status"] == "NO_POSE":
        return "NO_POSE", "", "", False, False
    if winner["status"] != "SOLVED":
        raise ValueError(f"Unexpected winner status: {winner['status']}")
    distance, angle = pose_error(np.asarray(winner["estimate_c2w"]), target)
    category = "CORRECT" if distance <= .5 and angle <= 30. else "WRONG"
    return category, distance, angle, distance <= .05 and angle <= 5., distance > 1. or angle > 60.


def depth_loader(root, manifest, checked, reference=False):
    cache = {}

    def render(key):
        if key not in cache:
            row = manifest[key]
            digest = row["sha256"]["z"] if reference else row["z_sha256"]
            cache[key] = checked.npy(root / "z" / (key + ".npy"), digest)
        return cache[key]
    return render


def nearest(uv, z):
    x, y = np.floor(uv + .5).astype(int).T
    if np.any(x < 0) or np.any(x >= z.shape[1]) or np.any(y < 0) or np.any(y >= z.shape[0]):
        raise ValueError("Matcher produced out-of-image coordinate")
    return z[y, x]


def depth_ok(z, reference):
    return np.isfinite(z) & (z > 0) & np.isfinite(reference) & (reference > 0) & (np.abs(z - reference) <= .20)


def texture_frames(scene, labels, slots, frame_ids, uv, c2w, k, observed_z):
    int_uv = np.floor(uv + .5).astype(np.float32)
    local = np.column_stack(((int_uv - k[:2, 2].astype("f4")) / k.diagonal()[:2].astype("f4"),
                             np.ones(len(uv), dtype="f4")))
    world = local @ c2w[:3, :3].astype("f4").T
    origins = c2w[:3, 3].astype("f4") + .05 * world
    cast = scene.cast_rays(o3d.core.Tensor(np.column_stack([origins, world])), nthreads=4)
    z_mesh = cast["t_hit"].numpy() + .05
    hit = (z_mesh >= .05) & (z_mesh <= 10.)
    np.testing.assert_array_equal(hit, observed_z > 0)
    np.testing.assert_allclose(np.where(hit, z_mesh, 0), observed_z, atol=3e-5, rtol=0)
    face = cast["primitive_ids"].numpy()
    label = labels[face[hit]]
    source = np.full(len(uv), "", dtype=frame_ids.dtype)
    source[hit] = np.where(label >= 0, frame_ids[slots[np.maximum(label, 0)]], "")
    return source


def query_fit(fit, points, query_pose, gallery_pose, k, q_world_z, g_world_z, rebuilt_g_z,
              g_diagnostic_q_z, t_diagnostic_q_z, rebuilt_q_z, geometry, source_names, added_records, checked):
    q_uv, g_uv = points[:, :2], points[:, 2:4]
    q_reference = nearest(q_uv, q_world_z)
    g_reference = nearest(g_uv, g_world_z)
    g_rebuilt = nearest(g_uv, rebuilt_g_z)
    in_baseline_loss = depth_ok(nearest(q_uv, g_diagnostic_q_z), q_reference)
    in_baseline_loss &= ~depth_ok(nearest(q_uv, t_diagnostic_q_z), q_reference)
    q_recovered = depth_ok(nearest(q_uv, rebuilt_q_z), q_reference)
    g_correct = depth_ok(g_rebuilt, g_reference)
    stats, world_good, _, _ = validate(points, query_pose, gallery_pose, q_world_z, g_world_z, k)
    matched_surface = in_baseline_loss & world_good
    with_asset_depth = matched_surface & q_recovered & g_correct
    idx, xyz = lift(g_uv, rebuilt_g_z, k, gallery_pose)
    if len(idx) != fit["depth"] or sha256(idx.astype("<i4").tobytes()).hexdigest() != fit["index_sha"]:
        raise ValueError("Evaluator did not reproduce the sealed 3D match admission")
    inlier = np.zeros(len(points), dtype=bool)
    if fit["status"] == "SOLVED":
        estimate = np.asarray(fit["estimate_c2w"])
        local = (xyz - estimate[:3, 3]) @ estimate[:3, :3]
        uv = local[:, :2] / np.maximum(local[:, 2:3], 1.e-10) * k.diagonal()[:2] + k[:2, 2]
        inlier[idx] = (local[:, 2] > 0) & (np.linalg.norm(uv - q_uv[idx], axis=1) <= 3.)
        if int(inlier.sum()) != fit["inliers"]:
            raise ValueError("Evaluator did not reproduce the sealed final consensus size")
    source = np.full(len(points), "", dtype=source_names.dtype)
    if np.any(with_asset_depth):
        source[with_asset_depth] = texture_frames(*geometry, source_names, g_uv[with_asset_depth], gallery_pose,
                                                   k, g_rebuilt[with_asset_depth])
    has_texture = with_asset_depth & (source != "")
    texture_low = has_texture & np.char.endswith(source, "_h018")
    replacement_ids = np.asarray([row["id"] for _, row in added_records], dtype=source_names.dtype)
    texture_added = has_texture & np.isin(source, replacement_ids)
    added_support = np.zeros(len(points), dtype=np.uint8)
    supported_indices = np.flatnonzero(matched_surface)
    if len(supported_indices) and added_records:
        _, _, qxyz = warp(q_uv[supported_indices], q_reference[supported_indices], query_pose, query_pose, k)
        for raw, item in added_records:
            added_support[supported_indices] += support_at_input(raw, item, qxyz, checked)
    count = dict(matches=len(points), pnp_depth=len(idx), pnp_inliers=int(inlier.sum()),
                 original_judged=stats["judged"], original_correct=stats["correct"],
                 old_lost_q20_matches=int(in_baseline_loss.sum()),
                 old_lost_q20_original_correct=int(matched_surface.sum()),
                 old_lost_q20_original_correct_with_added_support=int((matched_surface & (added_support > 0)).sum()),
                 old_lost_q20_geometry_restored_both=int(with_asset_depth.sum()), texture_assigned=int(has_texture.sum()),
                 texture_low=int(texture_low.sum()), texture_added=int(texture_added.sum()),
                 consensus_on_restored=int((with_asset_depth & inlier).sum()),
                 consensus_on_restored_with_texture=int((has_texture & inlier).sum()))
    witness_sets = (
        ("retained_consensus", has_texture & inlier),
        ("retained_match_without_consensus", has_texture & ~inlier),
        ("original_correct_without_both_reconstructed_depths", matched_surface & ~with_asset_depth),
    )
    witnesses = []
    for category, mask in witness_sets:
        possible = np.flatnonzero(mask)
        if not len(possible):
            continue
        i = possible[0]
        _, _, world = warp(q_uv[[i]], q_reference[[i]], query_pose, query_pose, k)
        witnesses.append(dict(category=category, query_px_x=float(q_uv[i, 0]), query_px_y=float(q_uv[i, 1]),
                              gallery_px_x=float(g_uv[i, 0]), gallery_px_y=float(g_uv[i, 1]),
                              query_reference_z=float(q_reference[i]), gallery_reference_z=float(g_reference[i]),
                              gallery_rebuilt_z=float(g_rebuilt[i]), belongs_to_pnp_inliers=bool(inlier[i]),
                              original_q_x=world[0, 0], original_q_y=world[0, 1], original_q_z=world[0, 2],
                              atlas_source=str(source[i]), added_observations_support=int(added_support[i])))
    return count, witnesses


def worker(config, out):
    cv2.setNumThreads(1)
    checked = Inputs()
    design = checked.json(config)
    cases = {r["id"]: r for r in checked.json(DEV_PLAN)["frames"] if r["height_m"] == .18}
    galleries = by_id(checked.json(GALLERY_PLAN)["frames"])
    target = checked.json(REFERENCE / "manifest.json", None)
    gallery_world = checked.json(WORLD_GALLERY / "manifest.json")
    assert target["input_sha256"] == checked.digest(DEV_PLAN)
    assert gallery_world["input_sha256"] == checked.digest(GALLERY_PLAN)
    gold = by_id(target["frames"])
    q_ref = depth_loader(REFERENCE, gold, checked, reference=True)
    g_ref = depth_loader(WORLD_GALLERY, by_id(gallery_world["frames"]), checked, reference=True)
    old_g, old_t = [
        depth_loader(p, observed(p, checked), checked)
        for p in (diagnostics(OLD_BUILD, key) for key in ("G36", "T36"))
    ]
    fixed = {}
    for q, rank, g in checked.json(OLD / "locks/frozen_pairs.json")["dev"]:
        fixed.setdefault(q, []).append(g)
        assert rank == len(fixed[q])
    outcomes, comparison = {}, []
    localization = Path(design["localization"])
    for group in design["paths"]:
        outcomes[group] = {}
        for mode in MODES:
            choice = localization / group / mode
            series = checked.json(localization / "series" / f"{group}_{mode}.json")
            election = checked.json(choice / "seal.json")
            if series["choice"] != str(choice) or series["asset"] != group or election["exit"]:
                raise ValueError("Unexpected selected series")
            winners = checked.json(choice / "winners.json", election["output"])
            if set(winners) != set(cases):
                raise ValueError("Missing sealed winner")
            outcomes[group][mode] = {q: (w, *outcome(w, np.asarray(cases[q]["c2w"])))
                                     for q, w in winners.items()}
            comparison.extend(dict(group=group, mode=mode, id=q, status=v[1], t_m=v[2], r_deg=v[3],
                                   strict=v[4], severe=v[5], selected_rank=v[0]["chosen"], selected_gallery=v[0]["g"])
                              for q, v in sorted(outcomes[group][mode].items()))
    coverage = set(LEGACY_FAILURES)
    for group, modes in outcomes.items():
        for mode, qstates in modes.items():
            coverage.update(q for q, v in qstates.items() if v[1] != "CORRECT"
                            and outcomes["T36"][mode][q][1] == "CORRECT")
    details, examples = [], []
    for group, source_root in design["paths"].items():
        folder = localization / group
        root = Path(source_root)
        model, raw = root / "build" / group, root / "inputs" / group
        match_data = indexed_fits(folder, checked)
        ranked = checked.json(folder / "rank/ranks.json")["ranking"]
        gallery = root / "observe" / group / "gallery"
        manifest = observed_gallery(gallery, checked)
        g_rendered = depth_loader(gallery, manifest, checked)
        diagnostic = diagnostics(root, group)
        q_rendered = depth_loader(diagnostic, observed(diagnostic, checked), checked)
        model_parts = model_geometry(model)
        raw_data = checked.json(raw / "manifest.json")
        names = np.asarray([frame["id"] for frame in raw_data["frames"]])
        added_records = [(raw, frame) for frame in raw_data["frames"] if frame["height_m"] == .18
                         and frame["site"] in design["added"].get(group, [])]
        group_examples = []
        for q in sorted(coverage):
            plan = cases[q]
            qp = np.asarray(plan["c2w"])
            k = np.asarray(plan["K"])
            source_lists = {"own": ranked[q][:5], "fixed": fixed[q]}
            for g in sorted(set(source_lists["own"]).union(source_lists["fixed"])):
                fit, coords = match_data[q, g]
                if manifest[g]["rgb_sha256"] != fit["g_sha"] or manifest[g]["z_sha256"] != fit["z_sha"]:
                    raise ValueError("Correspondence uses different gallery RGB-D")
                if fit["q_sha"] != gold[q]["sha256"]["rgb"]:
                    raise ValueError("Correspondence uses different query RGB")
                values, witnesses = query_fit(
                    fit, coords, qp, np.asarray(galleries[g]["c2w"]), k,
                    q_ref(q), g_ref(g), g_rendered(g), old_g(q), old_t(q), q_rendered(q),
                    model_parts[:3], names, added_records, checked
                )
                memberships = {f"{mode}_rank": items.index(g) + 1 if g in items else 0
                               for mode, items in source_lists.items()}
                memberships.update({f"{mode}_selected": outcomes[group][mode][q][0]["g"] == g for mode in MODES})
                details.append(dict(group=group, query=q, gallery=g, **memberships, status=fit["status"], **values))
                for item in witnesses:
                    group_examples.append(dict(group=group, query=q, gallery=g, **memberships, **item))
        if group_examples:
            witness_xyz = np.asarray([[r["original_q_x"], r["original_q_y"], r["original_q_z"]]
                                      for r in group_examples])
            votes = trace(raw, raw_data["frames"], witness_xyz)
            for item, vote in zip(group_examples, votes, strict=True):
                item.update(measured_support=int(vote[5]), measured_support_low=int(vote[8]))
            examples.extend(group_examples)
        print(group, "evaluated", len(coverage), "query IDs", flush=True)
    save_table(out / "local_case_outcomes.csv", [r for r in comparison if r["id"] in coverage])
    save_table(out / "local_surface_pairs.csv", details)
    save_table(out / "local_surface_witnesses.csv", examples)
    write(out / "audit.json", {"historical_T36_failures": LEGACY_FAILURES, "evaluated_query_ids": sorted(coverage),
                              "addition_rule": "Every query where any group fails and re-created T36 succeeds in that same order.",
                              "match_reference_rule": "Original bidirectional nearest-depth geometry within 3 pixels on smooth patches.",
                              "gallery_depth_rule": "Actual sealed solver depth checked at the matched pixel, and against native first hit.",
                              "atlas_rule": "Actual TSDF first-hit face's assigned image on the pair's gallery ray.",
                              "read_and_checked_in_python": checked.opened})


def observed_gallery(folder, checked):
    doc = checked.json(folder / "manifest.json")
    if doc["requests_sha256"] != checked.digest(GALLERY_PLAN) or doc["errors"]:
        raise ValueError("Gallery camera or execution errors")
    return by_id(doc["frames"])


def run(name, localize_run, build_run):
    root = (R16 / build_run).resolve()
    localization = (R16 / localize_run).resolve()
    if root.parent != R16 or localization.parent != R16 or not root.name.startswith("build_"):
        raise ValueError("Expected isolated Phase XVI ICL runs")
    lab = SelectionLab(name, False, None, purpose="support")
    paths = {"G36": str(OLD_BUILD), "M36": str(OLD_BUILD), **{key: str(root) for key in GROUPS}}
    locked = read(NEW / "preaudit.json")["net_changes"]
    config_path = lab.run / "inputs.json"
    write(config_path, {"paths": paths, "localization": str(localization),
                        "added": {k: v["add"] for k, v in locked.items()}})
    mounts = [config_path, DEV_PLAN, GALLERY_PLAN, OLD / "locks/frozen_pairs.json",
              REFERENCE / "manifest.json", REFERENCE / "z", WORLD_GALLERY / "manifest.json", WORLD_GALLERY / "z"]
    for key in ("G36", "T36"):
        old = diagnostics(OLD_BUILD, key)
        mounts.extend([old / "manifest.json", old / "z"])
    for key, source in paths.items():
        parent = Path(source)
        loc, model, raw = localization / key, parent / "build" / key, parent / "inputs" / key
        gallery, diag = parent / "observe" / key / "gallery", diagnostics(parent, key)
        mounts.extend([
            *(localization / "series" / f"{key}_{mode}.json" for mode in MODES),
            loc / "own/seal.json", loc / "fixed/seal.json",
            loc / "own/winners.json", loc / "fixed/winners.json", loc / "rank/ranks.json",
            loc / "X/match/matches.npz", loc / "X/match/index.json",
            loc / "X/solve/sealed.json", loc / "X/solve/pairs.json",
            model / "layout/layout.json", model / "layout/layout.npz", model / "survey/registered_rgbd_tsdf.ply",
            raw / "manifest.json", raw / "depth", gallery / "manifest.json", gallery / "z",
            diag / "manifest.json", diag / "z",
        ])
    with lock(lab.run / ".lock"):
        result = lab.stage("correspondence",
                           ["scripts.phase16.selection_correspondence", "worker", config_path, lab.run / "correspondence"],
                           mounts)
    files = ("local_case_outcomes.csv", "local_surface_pairs.csv", "local_surface_witnesses.csv")
    for key in files:
        save_table(NEW / key, rows(result / key))
    audit = read(result / "audit.json")
    state = read(lab.run / "_state/correspondence.json")
    write(NEW / "local_surface_audit.json", {
        "run": str(lab.run), "seals_sha256": {str(p): sha(p) for p in mounts if p.name == "sealed.json"},
        "wall_s": state["seconds"], "worker_cpu_s": state["worker_cpu_s"],
        "peak_rss_kib": state["peak_rss_kib"], "read_count": state["read_count"],
        "evaluated_query_ids": audit["evaluated_query_ids"], "tables_sha256": {p: sha(NEW / p) for p in files},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    primary = modes.add_parser("run")
    primary.add_argument("--name", default="support_correspondence_001")
    primary.add_argument("--localize-run", default="localize_001")
    primary.add_argument("--build-run", default="build_001")
    primary.set_defaults(action=run)
    child = modes.add_parser("worker")
    child.add_argument("config", type=Path)
    child.add_argument("out", type=Path)
    child.set_defaults(action=worker)
    options = vars(parser.parse_args())
    options.pop("action")(**options)


if __name__ == "__main__":
    main()
