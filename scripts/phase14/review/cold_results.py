"""Audit raw Phase XIV scores, sealed ranks, stage costs and the interrupted cold run."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shlex
from statistics import fmean
import sys

import numpy as np

SPLITS = ("dev", "confirm")
A = ("A_H", "A_M90", "A_M36", "A_L", "A_H_r", "A_M90_r", "A_M90_b")
C = ("C_H", "C_M90")
PNP = ("A_H", "A_M90", "A_H_r", "A_M90_r")
GATES = (45, 50, 55)
REPO = Path(__file__).resolve().parents[3]


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def rows(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def index(items, *fields):
    keyed = {tuple(i[f] for f in fields): i for i in items}
    assert len(keyed) == len(items), fields
    return keyed


def frames(run, tables):
    portable = index(rows(tables/"frames.csv"), "split", "asset", "id")
    repeat = index(rows(tables/"rescore.csv"), "split", "asset", "id")
    reviewed, reread = set(), set()
    pixel_samples = []
    for split in (*SPLITS, "explore"):
        sensor = run/f"capture/{split}/data"
        truth = index(read(sensor/"manifest.json")["frames"], "id")
        cameras = index(read(run/f"lists/{split}.json")["frames"], "id")
        assert cameras.keys() == truth.keys()
        for tag in (*A, *C) if split in SPLITS else ("A_M36", "A_G36"):
            observed = run/f"observe/{split}/{tag}/{split}"
            observed_rows = index(read(observed/"manifest.json")["frames"], "id")
            raw = index(rows(run/f"score/{split}/{tag}/frames.csv"), "id")
            assert raw.keys() == cameras.keys() == observed_rows.keys()
            low_id = next(k for k, v in cameras.items() if v["height_m"] == .18)
            for key, record in raw.items():
                ident = (split, tag, *key)
                tab = portable[ident]
                assert ident not in reviewed and all(tab[k] == v for k, v in record.items()), ident
                reviewed.add(ident)
                assert tab["run"] == run.name and tab["segment"] == cameras[key]["segment"]
                assert float(tab["height_cm"]) == round(cameras[key]["height_m"] * 100)
                assert tab["target_sha256"] == truth[key]["sha256"]["z"]
                obs = observed_rows[key]
                for k in ("status", "rgb_sha256", "z_sha256", "alpha_sha256", "mean_alpha"):
                    assert tab[k] == str(obs.get(k, "")), (ident, k)
                n, missing, excess, good, paired, g5, g10 = (
                    int(tab[k]) for k in ("reference", "missing", "excess", "good", "paired", "good05", "good10"))
                assert n == truth[key]["reference_valid"] > 0 and missing + excess + good == n
                assert n - missing == paired and 0 <= g5 <= g10 <= good <= paired
            if split == "confirm" and tag in ("A_H", "A_M90", *C):
                reopened = index(rows(run/f"rescore/{split}/{tag}/frames.csv"), "id")
                assert reopened.keys() == raw.keys()
                for key, rec in reopened.items():
                    ident = (split, tag, *key)
                    assert all(repeat[ident][k] == v for k,v in rec.items())
                    assert rec == raw[key] and repeat[ident]["identical"] == "True"
                    reread.add(ident)
                # First chronological low query, fixed across both runs and all four assets.
                ident = low_id[0]
                gt = sensor/truth[low_id]["z"]
                pred = observed/"z"/(ident+".npy")
                tab = portable[split, tag, ident]
                assert sha(gt) == tab["target_sha256"] and sha(pred) == tab["z_sha256"]
                z, p = (np.load(path, allow_pickle=False).astype(np.float64) for path in (gt,pred))
                reference = np.isfinite(z) & (z > 0)
                valid = np.isfinite(p) & (p > 0)
                if tag in C:
                    ap = observed/"alpha"/(ident+".npy")
                    assert sha(ap) == tab["alpha_sha256"]
                    valid &= np.load(ap, allow_pickle=False) >= .6
                absolute = np.abs(z[reference & valid] - p[reference & valid])
                counts = dict(reference=int(reference.sum()), paired=int(absolute.size),
                              good=int((absolute <= .2).sum()), good05=int((absolute <= .05).sum()),
                              good10=int((absolute <= .1).sum()))
                assert all(int(tab[k]) == v for k,v in counts.items())
                pixel_samples.append(dict(arm=tag, id=ident, **counts))
    assert reviewed == portable.keys() and reread == repeat.keys()
    return portable, dict(score_rows=len(reviewed), exact_rescore_rows=len(reread), pixel_samples=pixel_samples)


def paired_effect(data, split, left, right, height):
    segments = defaultdict(list)
    for (s, a, q), base in data.items():
        if (s, a, int(base["height_cm"])) != (split, left, height):
            continue
        arm = data[s, right, q]
        assert all(base[k] == arm[k] for k in ("reference", "segment", "target_sha256"))
        segments[base["segment"]].append((int(arm["good"]) - int(base["good"])) / int(base["reference"]))
    assert len(segments) == 4 and all(len(v) == 10 for v in segments.values())
    values = {s: fmean(v) for s, v in sorted(segments.items())}
    return dict(delta=fmean(values.values()), segments=values)


def visual(data, split):
    effects = {arm:paired_effect(data, split, "A_H", arm, 18) for arm in A if arm != "A_H"}
    primary = effects["A_M90"]["delta"]
    repeat = paired_effect(data, split, "A_H_r", "A_M90_r", 18)["delta"]
    repeat_noise = max(abs(effects["A_H_r"]["delta"]), abs(primary-effects["A_M90_r"]["delta"]), abs(repeat-primary))
    return dict(A_low=effects, A_repeat_effect=repeat, A_repeat_noise=repeat_noise,
                A_high=paired_effect(data, split, "A_H", "A_M90", 140),
                C_low=paired_effect(data, split, *C, 18), C_high=paired_effect(data, split, *C, 140))


def locations(run, tables):
    exported = index(rows(tables/"ranks.csv"), "split", "asset", "id")
    pnp = index(rows(tables/"pnp.csv"), "split", "asset", "id")
    checks, pnp_checks = set(), set()
    results = {}
    for split in SPLITS:
        qs = read(run/f"lists/{split}_low.json")["frames"]
        results[split] = {}
        for arm in (*A, *C, "A_H_high", "world"):
            gs = read(run/("lists/gallery_high.json" if arm == "A_H_high" else "lists/gallery_low.json"))["frames"]
            gallery = {r["id"]:np.array(r["c2w"]) for r in gs}
            root = run/f"local/{split}/{arm}/results"
            audit = read(root/"audit.json")
            sealed = root/"ranking_opaque.npz"
            assert sha(sealed) == audit["ranking_sealed"]["sha256"]
            assert audit["ranking_sealed"]["monotonic_ns"] < audit["pose_unseal_start_monotonic_ns"]
            slots = read(root/"unseal.json")["slot_ids"]
            with np.load(sealed, allow_pickle=False) as packet:
                order = {k:[slots["gallery"][j] for j in rr] for k,rr in zip(slots["query"],packet["ranks"],strict=True)}
            raw = read(root/"retrieval.json")["by_threshold_m"]
            raw_pnp = index(read(root/"pnp.json")["rows"], "id") if arm in PNP else {}
            hits = {g:[0,0] for g in GATES}
            segments = Counter()
            solved = p_hits = 0
            assert len(qs) == 40 and len(gs) == 96
            for i, q in enumerate(qs):
                key = q["id"]
                ident = (split, arm, key)
                tab = exported[ident]
                checks.add(ident)
                rank = order.get(key, [])
                assert tab["ranking"].split() == rank and len(rank) == len(set(rank))
                m = np.array(q["c2w"])
                pose_errors = {g:pose_error(m, p) for g, p in gallery.items()}
                for gate in GATES:
                    eligible = {g for g,(t,r) in pose_errors.items() if t <= gate/100 and r <= 30}
                    one, five = bool(set(rank[:1]) & eligible), bool(set(rank[:5]) & eligible)
                    report = raw[f"{gate/100:.2f}"]["rows"][i]
                    assert report["id"] == key and [report["top1"],report["top5"]] == [one,five]
                    assert int(tab["top1" if gate == 50 else f"top1_{gate}"]) == one
                    if gate == 50:
                        assert int(tab["top5"]) == five and int(tab["eligible"]) == len(eligible)
                        assert int(tab["available"]) == len(eligible & set(slots["gallery"]))
                        segments[q["segment"]] += one
                    hits[gate][0] += one
                    hits[gate][1] += five
                if arm in PNP:
                    row, portable = raw_pnp[key,], pnp[ident]
                    attempts = row["attempts"]
                    assert [a["gallery_id"] for a in attempts] == rank[:5]
                    valid = [a for a in attempts if a["status"] == "SOLVED"]
                    selected = min(valid,key=lambda a:(-a["inliers"],a["median_px"],a["coarse_rank"]),default=None)
                    assert bool(selected) == (row["status"] == portable["status"] == "SOLVED")
                    hit = False
                    if selected:
                        assert selected["gallery_id"] == row["selected_gallery_id"] == portable["selected"]
                        assert selected["inliers"] >= max(12,.25*selected["depth_matches"])
                        assert json.loads(portable["estimated_c2w"]) == selected["estimate_c2w"]
                        t, r = pose_error(m, np.array(selected["estimate_c2w"]))
                        assert abs(t - float(portable["t_m"])) < 1e-7 and abs(r - float(portable["r_deg"])) < 1e-5
                        hit = t <= .5 and r <= 30
                    else:
                        assert row["status"] == portable["status"] and portable["estimated_c2w"] == ""
                    assert hit == row["hit"] == int(portable["hit"])
                    pnp_checks.add(ident)
                    solved += bool(selected)
                    p_hits += hit
            results[split][arm] = dict(queries=len(qs), top1_top5_by_cm=hits, top1_50_segments=dict(segments))
            if arm in PNP:
                results[split][arm]["pnp"] = dict(solved=solved, hits=p_hits)
    assert checks == exported.keys() and pnp_checks == pnp.keys()
    return results


def pose_error(q, g):
    translation = np.linalg.norm(q[:3,3]-g[:3,3])
    relative = q[:3,:3].T @ g[:3,:3]
    angle = math.degrees(math.acos(np.clip((np.trace(relative)-1) / 2,-1,1)))
    return translation, angle


def inventory(run, tables, other):
    costs = index(rows(tables/"costs.csv"), "stage")
    lineage = read(tables/"lineage.json")
    assert Path(lineage["root"]) == run
    checked = {}
    reads = 0
    normalized = {}
    drive = run.parent/("drive_002" if run.name == "cold_001" else "drive_001")
    categories = defaultdict(float)
    for path in sorted((run/"_state").rglob("*.json")):
        rec = read(path)
        stage, attempt = rec["stage"], rec["attempt"]
        assert stage not in checked and rec["status"] == "complete" and rec["exit"] == 0
        log = run/"_attempts"/attempt/stage
        digest = sha(path)
        assert digest == sha(log/"receipt.json") == lineage["stages"][stage]["receipt"]
        assert sha(log/"reads.json") == lineage["stages"][stage]["paths"]
        opened = read(log/"reads.json")
        assert not any(Path(p).is_relative_to(other) for p in (*opened,*rec["parents"]))
        assert len(set(opened)) == len(opened) == rec["read_count"]
        tab = costs[stage,]
        for k in ("stage","attempt","start","end","pid","wrapper_pid","exit","seconds","peak_rss_kib",
                  "worker_cpu_s","read_count","disk_gib","product"):
            assert str(rec[k]) == tab[k], (stage, k)
        assert tab["run"] == run.name and rec["source"]["head"] == tab["source"]
        if stage.startswith(("train/", "pilot_C/")):
            segments = read(run/stage/"receipt.json")["segments"]
            for k in ("peak_allocated_mib", "peak_reserved_mib"):
                assert float(tab[k]) == max(s[k] for s in segments)
        if rec["gpu"]:
            assert float(tab["gpu_start_free_mib"]) == rec["gpu"]["free_mib"]
        checked[stage] = digest
        def norm(name):
            p = Path(name)
            if p.is_relative_to(run):
                return "@run/" + str(p.relative_to(run))
            if p.is_relative_to(run.parent):
                assert stage == "rig" and p.is_relative_to(drive), (stage, p)
                return "@drive/" + str(p.relative_to(drive))
            return name
        normalized[stage] = (sorted(norm(p) for p in opened), sorted(norm(p) for p in rec["parents"]),
                             {k:v for k,v in rec["parents"].items() if not Path(k).is_absolute()}, rec["code"])
        reads += len(opened)
        categories[stage.split("/")[0]] += rec["seconds"]
    assert set(checked) == {k for (k,) in costs} == set(lineage["stages"])
    signature = hashlib.sha256(json.dumps(normalized,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return checked, dict(stages=len(checked), file_opens=reads, crossed_other_run=0, drive=str(drive),
                         normalized_open_paths_parents_and_code=signature,
                         seconds_by_stage_family=dict(categories),
                         successful_stage_seconds=math.fsum(categories.values()),
                         worker_cpu_seconds=math.fsum(float(v["worker_cpu_s"]) for v in costs.values()),
                         max_worker_rss_kib=max(int(v["peak_rss_kib"]) for v in costs.values()),
                         minimum_disk_gib=min(float(v["disk_gib"]) for v in costs.values()))


def allocation(main, cold):
    sizes = {}
    for label in ("build","dev","confirm","gallery_low","explore"):
        def captured(run):
            data = read(run/f"capture/{label}/data/manifest.json")["frames"]
            return [{k:v for k,v in f.items() if k != "seconds"} for f in data]
        rows_main = captured(main)
        assert rows_main == captured(cold)
        sizes[label] = len(rows_main)
    replacements = read(cold/"lists/replacement.json")
    low = {k:set(v) for k,v in replacements.items()}
    assert len(low["M90"]) == len(low["M90_b"]) == 90 and len(low["M36"]) == 36
    assert low["M36"] <= low["M90"] and low["M90_b"] != low["M90"]
    lists = read(cold/"lists/groups.json")
    for k in ("replacement", "groups", "dev", "confirm", "gallery_low", "gallery_high"):
        assert sha(cold/f"lists/{k}.json") == sha(main/f"lists/{k}.json")
    builds = {}
    for arm in A:
        group = arm[2:]
        roster = group.removesuffix("_r")
        manifests = [root/f"inputs/{roster}/manifest.json" for root in (main, cold)]
        assert sha(manifests[0]) == sha(manifests[1])
        picks = read(manifests[1])["frames"]
        assert len(picks) == len({f["site"] for f in picks}) == 362
        assert [f["id"] for f in picks] == lists[roster]
        assert {i for i, f in enumerate(picks) if f["height_m"] == .18} == low[roster]
        for run, manifest in zip((main, cold), manifests, strict=True):
            state = read(run/f"_state/build/{group}.json")
            assert set(state["parents"]) == {str(manifest.parent), "worker_env"}
            assert read(run/f"build/{group}/audit.json")["input_sha256"] == sha(manifest)
            opened = read(run/f"_attempts/{state['attempt']}/build/{group}/reads.json")
            assert {str(manifest.parent/f[k]) for f in picks for k in ("rgb","depth")} == {p for p in opened if p.endswith(".png")}
        builds[group] = dict(selected=len(picks), low=len(low[roster]), selected_manifest=sha(manifests[1]))
    return dict(acquired_frames=sizes, builds=builds,
                M90_alternate_shared_low=len(low["M90_b"] & low["M90"]))


def model(run, group):
    specfile = run/f"train/{group}/training_spec.json"
    spec = read(specfile)
    seedfile = run/f"seed/{group}/H2.json"
    seed = read(seedfile)
    cachefile = run/f"seed/{group}/cache/receipt.json"
    cache = read(cachefile)
    inputs = spec["inputs"]
    assert inputs.pop("initializer_receipt_sha256") == sha(seedfile)
    assert inputs.pop("cache_receipt_sha256") == seed.pop("cache_receipt_sha256") == sha(cachefile)
    assert inputs.pop("survey_protocol_sha256") == cache.pop("survey_protocol_sha256") == sha(run/f"build/{group}/survey/protocol.json")
    assert inputs["initializer_sha256"] == seed["output_sha256"] == sha(seedfile.with_suffix(".npz"))
    assert inputs["source_cameras_sha256"] == sha(run/f"build/{group}/survey/survey.npz")
    assert inputs["raw_manifest_sha256"] == sha(run/f"build/{group}/survey/raw_inputs.sha256")
    fit = read(run/f"train/{group}/receipt.json")
    witness = read(run/f"witness/{group}/receipt.json")
    stage = read(run/f"_state/train/{group}.json")
    assert not stage["resume"] and fit["first_iteration_this_invocation"] == 0
    assert fit["training_spec_sha256"] == sha(specfile) == witness["training_spec_sha256"]
    assert fit["iteration"] == fit["segments"][-1]["total_visits"] == 50000 and fit["active_sh_degree"] == 3
    assert fit["checkpoint_sha256"] == witness["checkpoint_sha256"] == stage["files"]["fit/checkpoint_050000.pt"]
    assert fit["export_sha256"]["gaussians.ply"] == stage["files"]["model/export/gaussians.ply"]
    assert fit["export_sha256"] == witness["export_sha256"] and witness["status"] == "PASS"
    cache.pop("seconds")
    seed.pop("seconds")
    result = dict(count=fit["gaussian_count"], checkpoint=fit["checkpoint_sha256"],
                  ply=fit["export_sha256"]["gaussians.ply"], train_seconds=fit["segments"][-1]["train_seconds"])
    return (spec, seed, cache), result


def interruption(run, receipts):
    ops = run.parent.parent/"ops/resume_cold_001"
    kept = read(ops/"completed.json")
    old, new = "1798081377208709352", "1798084631577951715"
    oldlog, newlog = (run/"_attempts"/attempt for attempt in (old, new))
    stage = "score/confirm/A_M90_r"
    before = read(ops/"interrupted_worker.json")
    done = read(newlog/"run.json")
    assert sha(ops/"interrupted_run.json") == sha(oldlog/"run.json")
    assert sha(ops/"interrupted_worker.json") == sha(oldlog/stage/"receipt.json")
    assert before["status"] == "running" and "exit" not in before and "product" not in before
    assert before["attempt"] == old and before["stage"] == stage and stage not in kept
    assert len(kept) == 115 and set(kept) == set(done["reused"])
    assert all(receipts[k] == digest == sha(oldlog/k/"receipt.json") for k,digest in kept.items())
    assert done["status"] == "complete" and done["command"][1] == "resume"
    computed = done["computed"]
    assert len(computed) == len(set(computed)) and set(computed) == receipts.keys() - kept.keys()
    assert computed[0] == stage and {"train/H","train/M90","pilot_C/H"} <= kept.keys()
    assert not any(k.startswith(("train/", "build/", "pilot_C/")) for k in computed)
    targets = {str(p.relative_to(newlog).parent) for p in newlog.rglob("receipt.json")}
    assert targets == set(computed)
    now = read(newlog/stage/"receipt.json")
    assert now["attempt"] == new and now["identity"] == before["identity"] and now["parents"] == before["parents"]
    assert now["why"] == "incomplete" and not now["resume"] and now["status"] == "complete"
    assert now["command"][now["command"].index("-m"):] == before["command"][before["command"].index("-m"):]
    originals = dict(line.split()[::-1] for line in (ops/"interrupted_files.sha256").read_text().splitlines())
    for name,digest in originals.items():
        assert sha(run/"_superseded"/new/stage/name) == digest == sha(run/stage/name)
    assert now["files"] == originals
    return dict(interrupted=old, resumed=new, status=done["status"], kept=len(kept), computed=len(computed),
                computed_stages=computed, stage_restarted=stage, unchanged_recipe=now["identity"],
                archived_and_recomputed_sha256=originals, completed_snapshot_sha256=sha(ops/"completed.json"),
                model_or_build_stage_restarts=0, resume_start=done["started"], resume_end=done["ended"],
                interrupted_worker_elapsed_seconds=None)


def cold_spread(values):
    (h, m), (hr, mr) = values
    return dict(main=[h,m], cold=[hr,mr], effect=[m-h,mr-hr],
                twice_run_spread=max(abs(h-hr), abs(m-mr), abs((m-h)-(mr-hr))))


def assemble(main, cold, main_tables, cold_tables):
    assert main != cold and main_tables != cold_tables
    report = dict(allocation=allocation(main,cold), by_run={}, training={}, across_runs={})
    tables, receipts, tasks = [], [], []
    for run, tab, other in ((main,main_tables,cold),(cold,cold_tables,main)):
        data, counts = frames(run, tab)
        state, cost = inventory(run, tab, other)
        ranks = locations(run, tab)
        tables.append(data)
        receipts.append(state)
        tasks.append(ranks)
        report["by_run"][run.name] = dict(quality=counts, paired={s:visual(data, s) for s in SPLITS},
              retrieval_and_pnp=ranks, costs=cost, inventory_sha256=sha(tab/"inventory.json"),
              frames_sha256=sha(tab/"frames.csv"), root=str(run))
    assert receipts[0].keys() == receipts[1].keys() and all(receipts[0][k] != receipts[1][k] for k in receipts[0])
    signatures = [v["costs"]["normalized_open_paths_parents_and_code"] for v in report["by_run"].values()]
    assert signatures[0] == signatures[1], "Logged paths, software or dependencies changed"
    report["interruption"] = interruption(cold, receipts[1])
    for g in ("H","M90"):
        (a, ra), (b, rb) = (model(run,g) for run in (main, cold))
        assert a == b and ra["checkpoint"] != rb["checkpoint"]
        report["training"][g] = dict(recipe_seed_cache_equal=True, main=ra, cold=rb)
    left, right = tables
    assert left.keys() == right.keys()
    different = defaultdict(Counter)
    for key,row in left.items():
        other = right[key]
        assert all(row[k] == other[k] for k in ("segment","site","height_cm","reference","target_sha256"))
        for k in ("good","rgb_sha256","z_sha256","alpha_sha256","status"):
            different[key[1]][k] += row[k] != other[k]
    report["cross_run_frame_differences"] = different
    for s in SPLITS:
        report["across_runs"][s] = {}
        for rep in ("A", "C"):
            arms = [f"{rep}_H",f"{rep}_M90"]
            z = []
            for table in tables:
                q20 = []
                for arm in arms:
                    groups = defaultdict(list)
                    for (split, tag, _), r in table.items():
                        if split == s and tag == arm and r["height_cm"] == "18":
                            groups[r["segment"]].append(int(r["good"])/int(r["reference"]))
                    assert len(groups) == 4 and all(len(v) == 10 for v in groups.values())
                    q20.append(fmean(fmean(v) for v in groups.values()))
                z.append(q20)
            retrieval = {g:{f"top{k}":cold_spread([
                [run[s][arm]["top1_top5_by_cm"][g][ix] for arm in arms] for run in tasks])
                for ix,k in enumerate((1,5))} for g in GATES}
            report["across_runs"][s][rep] = dict(q20=cold_spread(z), retrieval=retrieval)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("main", "cold", "main_tables", "cold_tables", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = assemble(*(p.resolve() for p in (args.main,args.cold,args.main_tables,args.cold_tables)))
    report.update(status="PASS", checked_utc=datetime.now(timezone.utc).isoformat(),
                  command=shlex.join([sys.executable,"-B","-m","scripts.phase14.review.cold_results",*sys.argv[1:]]),
                  cwd=str(REPO), reviewer_sha256=sha(Path(__file__)), python=sys.version.split()[0], numpy=np.__version__,
                  cost_basis="Successful stage times; the interrupted unsigned worker lacks a recorded elapsed time.")
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(report["status"], report["across_runs"]["confirm"], report["interruption"]["computed"])


if __name__ == "__main__":
    main()
