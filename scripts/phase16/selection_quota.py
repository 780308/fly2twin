"""Run the precommitted quota-constrained selector using only the 72 high scouts."""
import argparse
from collections import Counter
from pathlib import Path
import shutil

import cv2
import numpy as np

from scripts.phase12.runner import lock
from scripts.phase12.runtime import REPO, files, read, sha, write
from scripts.phase15.select import approved_inputs
from scripts.phase15.select_features import predicted_visibility, sparse_features, surface_points
from scripts.phase15.select_worker import geometry_weights, load_scouts, save_table, task_marginal
from scripts.phase16.selection import NEW, OLD, R15, assignments
from scripts.phase16.selection_build import POOL, SelectionLab, committed


GEOMETRY_FRACTION = .95
STRATIFIED_SEED = 16018


def scaled_quota(source, budget):
    if budget == sum(source.values()):
        return dict(sorted(source.items()))
    total = sum(source.values())
    quota = {key: count * budget // total for key, count in source.items()}
    order = sorted(source, key=lambda key: (-(source[key] * budget % total), key))
    for key in order[:budget - sum(quota.values())]:
        quota[key] += 1
    return dict(sorted(quota.items()))


def choose(options, geometry, bins, quota, use_task):
    active = np.ones(len(options), dtype=bool)
    ground = np.zeros(geometry.shape[1], dtype=np.int32)
    feature = np.zeros(bins.shape[1], dtype=np.int32)
    found = [np.flatnonzero(row >= 0) for row in bins]
    strata = np.asarray([r["stratum"] for r in options])
    sites = np.asarray([r["site"] for r in options])
    remaining = quota.copy()
    selected, steps, scores = [], [], []
    for step in range(1, sum(quota.values()) + 1):
        available = Counter(strata[active])
        if any(available[k] < count for k, count in remaining.items()):
            raise ValueError("The remaining pool cannot exhaust the quotas")
        # Candidates belong to disjoint strata. Selecting one consumes a slot and a candidate in the same stratum.
        viable = {k for k, count in remaining.items() if count > 0 and available[k] - 1 >= count - 1}
        eligible = np.flatnonzero(active & np.isin(strata, list(viable)))
        geometric = (geometry @ (1. / (1. + ground)))[eligible]
        feature_gains, _ = task_marginal([found[i] for i in eligible], eligible, bins, feature)
        maximum = float(geometric.max())
        guarded = np.flatnonzero(geometric >= GEOMETRY_FRACTION * maximum)
        fallback = "disabled"
        if use_task:
            if maximum <= 0:
                fallback = "geometry_nonpositive"
            elif np.ptp(feature_gains[guarded]) == 0:
                fallback = "task_constant_in_guard"
            else:
                fallback = ""
        if fallback:
            winner = np.lexsort((sites[eligible], -geometric))[0]
        else:
            local_order = np.lexsort((sites[eligible[guarded]], -geometric[guarded], -feature_gains[guarded]))
            winner = guarded[local_order[0]]
        index = eligible[winner]
        selected.append(str(sites[index]))
        score_guard = set(guarded.tolist())
        scores.extend(dict(step=step, site=str(sites[j]), stratum=str(strata[j]),
                           geometry_gain=gd, task_gain=td, in_geometry_guard=i in score_guard, won=j == index)
                      for i, (j, gd, td) in enumerate(zip(eligible, geometric, feature_gains, strict=True)))
        steps.append({
            "step": step,
            "site": str(sites[index]),
            "stratum": str(strata[index]),
            "active_count": int(active.sum()),
            "feasible_count": int(eligible.size),
            "guard_count": int(guarded.size),
            "feasible_geometry_max": maximum,
            "chosen_geometry_gain": float(geometric[winner]),
            "chosen_task_gain": float(feature_gains[winner]),
            "first_geometry_targets": int(np.count_nonzero((geometry[index] > 0) & (ground == 0))),
            "first_feature_targets": int(np.count_nonzero(feature[found[index]] == 0)),
            "fallback": fallback,
            "remaining_quota_before": {k: v for k, v in remaining.items() if v > 0},
            "available_before": {k: available[k] for k, v in remaining.items() if v > 0},
        })
        ground += geometry[index] > 0
        feature[found[index]] += 1
        remaining[strata[index]] -= 1
        active[index] = False
    if any(remaining.values()):
        raise ValueError("Quota assignment did not terminate at zero")
    return selected, steps, scores


def stratum_sample(options, quota):
    rng = np.random.Generator(np.random.PCG64(STRATIFIED_SEED))
    selected = []
    for stratum, n in sorted(quota.items()):
        if n:
            pool = [row["site"] for row in options if row["stratum"] == stratum]
            selected.extend(rng.choice(pool, size=n, replace=False).tolist())
    return sorted(selected)


def worker(metadata, scout_root, out):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(13)
    design = read(metadata)
    k = np.asarray(design["K"])
    scouts, hashes = load_scouts(design, scout_root)
    scout_ids = {row["id"] for row in design["scouts"]}
    options = [dict(site["low"], site=site["site"], stratum=site["stratum"])
               for site in design["sites"] if site["high"]["id"] not in scout_ids]
    assert len(options) == 290 and [row["site"] for row in options] == sorted(row["site"] for row in options)
    poses = [np.asarray(row["c2w"]) for row in options]
    points, *_ = sparse_features(scouts, k)
    surface = surface_points(scouts, k)
    _, bins = predicted_visibility(points, surface, poses, k, design["width"], design["height"])
    geometry, _ = geometry_weights(scouts, poses, k, design["width"], design["height"], design["floor_z"])
    budget = design["budget"]
    quota = design["quota"]
    names = f"GQ{budget}", f"TQ{budget}", f"TQ{budget}_task_off"
    g, t, off = (choose(options, geometry, bins, quota, False),
                 choose(options, geometry, bins, quota, True),
                 choose(options, geometry, bins[:, :0], quota, True))
    if g[0] != off[0] or any(
        row["chosen_geometry_gain"] != other["chosen_geometry_gain"] or
        row["feasible_count"] != other["feasible_count"] or
        row["remaining_quota_before"] != other["remaining_quota_before"]
        for row, other in zip(g[1], off[1], strict=True)
    ):
        raise ValueError("Task-off run did not reproduce each geometry step")
    memberships = {names[0]: g[0], names[1]: t[0]}
    if budget == 18:
        memberships["MQ18"] = stratum_sample(options, quota)
    all_groups, acquisition, budgets = {}, {}, {}
    for name, selected in memberships.items():
        all_groups[name], acquisition[name], budgets[name] = assignments(design, selected)
        actual = Counter(row["stratum"] for row in options if row["site"] in set(selected))
        if actual != Counter(quota):
            raise ValueError(f"Invalid quotas for {name}")
    for name, (_, trace, scores) in zip(names, (g, t, off), strict=True):
        write(out / f"steps_{name}.json", trace)
        save_table(out / f"scores_{name}.csv", scores)
    write(out / "selected_sites.json", memberships)
    write(out / "groups.json", all_groups)
    write(out / "acquisition_order.json", acquisition)
    write(out / "budgets.json", budgets)
    write(out / "audit.json", {
        "sha256": hashes,
        "quota": quota,
        "scout_observations": len(scouts),
        "geometry_targets": geometry.shape[1],
        "scout_landmarks": len(points),
        "geometry_fraction_of_feasible_max": GEOMETRY_FRACTION,
        "feature_off_reproduces_geometry_each_step": True,
        "task_changes_list": all_groups[names[0]] != all_groups[names[1]],
        "different_low_stations_per_side": len(set(g[0]) - set(t[0])),
        "task_fallback_rounds": sum(bool(step["fallback"]) for step in t[1]),
    })


def isolate(lab, metadata, name, source, budget):
    decoded = read(metadata)
    image_paths = approved_inputs(source, decoded)
    release = lab.run / "choose" / name
    with lock(lab.run / ".lock"):
        result = lab.stage("choose/" + name,
                           ["scripts.phase16.selection_quota", "worker", metadata, source, release],
                           [metadata, *image_paths.values()])
    receipt = read(lab.run / "_state/choose" / (name + ".json"))
    accessed = read(lab.run / "_attempts" / receipt["attempt"] / "choose" / name / "reads.json")
    audit = read(result / "audit.json")
    oracle = R15 / "select_001/primary/worker/worker.json"
    oracle_hashes = read(oracle)["scout_sha256"]
    if set(accessed) != set(map(str, [metadata, *image_paths.values()])) or audit["sha256"] != oracle_hashes:
        raise ValueError("The worker did not read exactly the frozen scout bytes and admitted geometry")
    print(name, f"quota{budget}", len(accessed), "admitted data opens", flush=True)
    return result, image_paths, receipt


def run(name, budget):
    committed(REPO / "study/phase16/protocol.md")
    lab = SelectionLab(name, False, None, purpose="select")
    prior = OLD / "tables/selector_input.json"
    metadata = read(prior)
    m36 = set(metadata.pop("fixed_m36_sites"))
    quota = scaled_quota(Counter(row["stratum"] for row in metadata["sites"] if row["site"] in m36), budget)
    metadata.update(quota=quota, budget=budget)
    path = lab.run / "selector_input.json"
    write(path, metadata)
    primary, inputs, receipt = isolate(lab, path, "primary", POOL, budget)
    shadow = lab.run / "only_scout_observations"
    for relative, observation in inputs.items():
        destination = shadow / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copyfile(observation, destination)
    if len(files(shadow)) != 144:
        raise ValueError("The shadow root must contain only the admitted scout observations")
    replay, _, replay_receipt = isolate(lab, path, "hidden_absent", shadow, budget)
    products = files(primary)
    if products != files(replay):
        raise ValueError("Removing hidden observations changed selector outputs")
    audit = dict(selector_input=sha(path), historic_selector_input=sha(prior),
                 audit_sha256=sha(primary / "audit.json"), products=products,
                 removed_hidden_observations_replay_identical=True,
                 scout_files=144, primary_s=receipt["seconds"], replay_s=replay_receipt["seconds"],
                 max_kib=max(receipt["peak_rss_kib"], replay_receipt["peak_rss_kib"]))
    write(lab.run / "seal.json", audit)
    publication = {
        f"groups_quota{budget}.json": primary / "groups.json",
        f"sites_quota{budget}.json": primary / "selected_sites.json",
        f"budget_quota{budget}.json": primary / "budgets.json",
        f"order_quota{budget}.json": primary / "acquisition_order.json",
        f"audit_quota{budget}.json": primary / "audit.json",
        f"seal_quota{budget}.json": lab.run / "seal.json",
        **{file.name: file for file in primary.glob("steps_*.json")},
    }
    for target, source in publication.items():
        shutil.copyfile(source, NEW / target)
    print("ready for separate commit and observation release", name, budget, quota, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    select = modes.add_parser("run")
    select.set_defaults(action=run)
    select.add_argument("name")
    select.add_argument("--budget", type=int, required=True, choices=[36, 18])
    worker_parser = modes.add_parser("worker")
    worker_parser.set_defaults(action=worker)
    for name in ("metadata", "scout_root", "out"):
        worker_parser.add_argument(name, type=Path)
    options = vars(parser.parse_args())
    options.pop("action")(**options)


if __name__ == "__main__":
    main()
