"""Summarize sealed Phase 17 deployment timings without running inference."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics


SCHEMA = "fly2twin.phase17.deployment_costs.v1"
PAIR_SOURCE = {"match": "match_s", "filter": "filter_s", "fit": "pnp_s",
               "bgeo": "geo_s", "meshloc": "mesh_s"}
VISUAL_SOURCE = {"render": "render_s", "shared_score": "score_s", "inloc": "inloc_s"}


def require(test, message):
    if not test:
        raise ValueError(message)


def seconds(value):
    require(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0,
            f"invalid timing {value}")
    return value


def digest(data):
    return sha256(data).hexdigest()


class ReceiptReader:
    """Read only named records and verify their sealed launch digests."""

    def __init__(self, run, *, historical_trigger=False):
        self.run = run
        if historical_trigger:
            name = "seal.json"
            data = (run / name).read_bytes()
            self.launch = None
            self.seal = json.loads(data)
            self.products = self.seal["files"]
        else:
            path = run.with_suffix(".launch.json")
            name = "../" + path.name
            data = path.read_bytes()
            self.launch = json.loads(data)
            require(self.launch["status"] == "complete" and self.launch["exit"] == 0,
                    f"deployment incomplete: {run.name}")
            self.products = self.launch["products"]
        self.sha256 = {name: digest(data)}
        self.bytes = {}
        for name in self.products:
            self.bytes[name] = (run / name).stat().st_size

    def read(self, name):
        data = (self.run / name).read_bytes()
        self.sha256[name] = digest(data)
        require(self.sha256[name] == self.products[name], f"changed deployment record: {name}")
        return data

    def json(self, name):
        return json.loads(self.read(name))

    def clock(self, name):
        fields = dict(line.strip().split(": ", 1) for line in self.read(name).decode().splitlines()
                      if ": " in line)
        elapsed = fields["Elapsed (wall clock) time (h:mm:ss or m:ss)"]
        total = sum(float(unit) * (60 ** i) for i, unit in enumerate(reversed(elapsed.split(":"))))
        require(fields["Exit status"] == "0", f"worker failed: {name}")
        return {"wall_s": seconds(total), "peak_rss_kib": int(fields["Maximum resident set size (kbytes)"])}

    def exists(self, name):
        return name in self.products


def pick_s(src, fields):
    return {dst: seconds(src[key]) for dst, key in fields.items() if key in src}


def collect_match(reader, path):
    receipt = reader.json(path + "/receipt.json")
    index = reader.json(path + "/match/index.json")
    audit = reader.json(path + "/match/pixels/audit.json")
    stage = reader.json(path + "/match.receipt.json")
    rows = reader.json(path + "/pairs.json")
    n = len(rows)
    require(n == receipt["pairs"] and sorted(index["order"]) == list(range(n)) and
            stage["status"] == "complete" and receipt["match"] == stage["digest"] and
            audit["exit"] == 0 and audit["sha256"] == index["raw"], f"matcher mismatch: {path}")
    execution = {idx: i for i, idx in enumerate(index["order"])}
    pairs = []
    for i, (row, match) in enumerate(zip(rows, index["pairs"], strict=True)):
        qg = [row["q"], row["g"]]
        require(qg == [match["q"], match["g"]] and row["slot"] == i and
                all(row[k] == match[k] for k in ("match_s", "filter_s")), f"pair mismatch: {qg}")
        pairs.append({"q": qg[0], "g": qg[1], "solve_order": i,
                      "match_order": execution[i], "solved": row["status"] == "SOLVED",
                      **pick_s(row, PAIR_SOURCE)})
    if path.endswith("SIFT"):
        seen_q, seen_g = set(), set()
        for row in sorted(pairs, key=lambda r: r["match_order"]):
            q, g = row["q"], row["g"]
            row["cache_misses"] = int(q not in seen_q) + int(g not in seen_g)
            seen_q.add(q)
            seen_g.add(g)
    return {
        "pairs": pairs,
        "localize_wall_s": seconds(receipt["seconds"]),
        "match_stage_wall_s": seconds(stage["seconds"]),
        "match_sandbox_wall_s": seconds(audit["seconds"]),
        "match_model_load_s": seconds(index["load_s"]),
        "match_process": reader.clock(path + "/match/pixels/time"),
        "fit_process": reader.clock(path + "/pnp/time"),
        "cuda_preflight": audit.get("gpu"),
        "cuda_peak_allocated_mib": index["peak_mib"],
        "cuda_peak_reserved_mib": index["reserved_mib"],
    }


def collect_visual(reader, path):
    value = reader.json(path + "/blind/values.json")
    join = reader.json(path + "/join.json")
    pool = path[:-len("visual")] + "pool/mapping.json"
    ordered = reader.json(pool)["order"]
    labels = {str(render): ordered[slot] for slot, half, render in join["renders"] if half == -1}
    require(len(labels) == len(join["renders"]) and set(labels) == value["renders"].keys(),
            f"unmapped render: {path}")
    comparison_q = {}
    for queries in join["assignments"].values():
        for q, plans in queries.items():
            for number in plans.values():
                if number is not None:
                    require(comparison_q.setdefault(str(number), q) == q, "query association mismatch")
    require(comparison_q.keys() == value["comparisons"].keys(), f"unmapped comparison: {path}")
    return {
        "worker_wall_s": seconds(value["total_s"]),
        "scene_load_and_rays_s": seconds(value["open_s"]),
        "worker_peak_rss_kib": value["peak_kib"],
        "process": reader.clock(path + "/blind/time"),
        "preprocess_order": join["names"],
        "preprocess": dict(zip(join["names"], map(seconds, value["preprocess"]), strict=True)),
        "renders": [
            {"q": labels[i][1], "g": labels[i][2], "tool": labels[i][0],
             "full": pick_s(full, VISUAL_SOURCE),
             "extra_clip_score": pick_s(clip, VISUAL_SOURCE) if "render_s" not in clip else None}
            for i, (full, clip) in value["renders"].items()
        ],
        "comparisons": [
            {"q": comparison_q[i], "full": seconds(full["seconds"]),
             "extra_clip_score": seconds(clip["seconds"]) if clip != full else None}
            for i, (full, clip) in value["comparisons"].items()
        ],
    }


def collect_trigger(reader, rule):
    root = "trigger_" + rule
    value = reader.json(root + "/result.json")
    require(value["rule"] == rule and value["triggered"] == len({q for q, _ in value["pairs"]}),
            f"invalid trigger: {rule}")
    reasons, returned = defaultdict(int), defaultdict(int)
    for row in value["decisions"].values():
        plan = row["plan"]
        reasons[plan["reason"]] += 1
        if plan["rank"]:
            returned[plan["tool"]] += 1
    values = {"wall_s": seconds(value["seconds"]), "localize_outer_wall_s": seconds(value["local_s"]),
              "selection": {q: seconds(row["selection_s"]) for q, row in value["decisions"].items()},
              "reasons": dict(reasons), "returned_by_tool": dict(returned)}
    if value["pairs"]:
        values["matcher"] = collect_match(reader, root + "/SIFT")
        require([[p["q"], p["g"]] for p in values["matcher"]["pairs"]] == value["pairs"],
                f"actual trigger calls disagree: {rule}")
    else:
        empty = reader.json(root + "/SIFT/empty.json")
        require(empty["status"] == "NOT_TRIGGERED" and empty["n"] == 0, f"empty trigger mismatch: {rule}")
    if reader.exists(root + "/visual/empty.json"):
        reader.json(root + "/visual/empty.json")
    if reader.exists(root + "/visual/blind/values.json"):
        values["visual"] = collect_visual(reader, root + "/visual")
    return values


def read_run(run):
    reader = ReceiptReader(run)
    launch = reader.launch
    blind = reader.json("blind.json")
    require(launch["parents"]["parameters"] == blind["parameters"], "parameter drift")
    rank = reader.json("rank/ranks.json")
    rank_rec = reader.json("rank.receipt.json")
    rank_audit = reader.json("rank/features/audit.json")
    require(rank_rec["status"] == "complete" and rank_audit["exit"] == 0 and
            rank_audit["sha256"] == rank["output_sha"], "invalid retrieval receipt")
    order = [sorted(rank["ranking"])[i] for i in rank["opaque_q"]]
    require(len(order) == blind["queries"] == len(set(order)), "invalid query order")
    gallery = reader.json("gallery/receipt.json")
    gallery_sandbox = reader.json("gallery/sandbox.json")
    require(gallery["status"] == "PASS", "invalid gallery receipt")
    cache = {
        "final_run_logical_bytes": sum(reader.bytes.values()),
        "gallery_rgb_bytes_by_variant": gallery["rgb_bytes_by_variant"],
        "gallery_masks_bytes": gallery["masks_bytes"],
        "rank_descriptor_stream_bytes": reader.bytes["rank/features/result"],
        "rank_output_bytes": reader.bytes["rank/ranks.json"],
        "match_cache_bytes_by_stage": {},
        "visual_saved_renders_bytes": 0,
        "visual_saved_renders_count": 0,
    }
    for name, size in reader.bytes.items():
        if name.endswith("/match/matches.npz"):
            cache["match_cache_bytes_by_stage"][name] = size
        if name.startswith("visual/blind/") and name.endswith(".npz"):
            cache["visual_saved_renders_bytes"] += size
            cache["visual_saved_renders_count"] += 1
    output = {
        "run": run.name,
        "parameter": blind["parameters"],
        "timing_environment": gallery["versions"],
        "git": launch["git"]["head"],
        "started": launch["started"],
        "ended": launch["ended"],
        "worker_wall_s": seconds(blind["wall_s"]),
        "launch_wall_s": seconds(launch["seconds"]),
        "gallery_camera_s": [[r["id"], seconds(r["seconds"])] for r in gallery["frames"]],
        "gallery": {
            "sandbox_wall_s": seconds(gallery_sandbox["wall_s"]),
            "worker_wall_s": seconds(gallery["wall_seconds"]),
            "scene_load_s": seconds(gallery["load_seconds"]),
            "cameras": gallery["total"],
            "camera_mean_s": seconds(gallery["per_camera_seconds"]["mean"]),
            "camera_p95_s": seconds(gallery["per_camera_seconds"]["p95"]),
            "peak_rss_kib": gallery["peak_rss_kib"],
        },
        "retrieval": {
            "stage_wall_s": seconds(rank_rec["seconds"]),
            "sandbox_wall_s": seconds(rank_audit["seconds"]),
            "gallery_descriptors": len(rank["active"]),
            "worker": {k: seconds(v) for k, v in rank["timing"].items()},
            "process": reader.clock("rank/features/time"),
            "query_order": order,
            "per_query": {q: {k: seconds(v) for k, v in rank["query_s"][q].items()} for q in order},
        },
        "matchers": {tool: collect_match(reader, tool) for tool in ("X", "SIFT")
                     if reader.exists(tool + "/receipt.json")},
        "triggers": {rule: collect_trigger(reader, rule) for rule in ("fallback", "compare")
                     if reader.exists("trigger_" + rule + "/result.json")},
        "cache": cache,
    }
    if reader.exists("visual/blind/values.json"):
        output["visual"] = collect_visual(reader, "visual")
    if reader.exists("decisions.json"):
        output["selection"] = {
            tag: {q: seconds(r["selection_s"]) for q, r in queries.items()}
            for tag, queries in reader.json("decisions.json").items()
        }
    else:
        output["selection"] = {"deployed": {q: seconds(r["selection_s"])
                               for q, r in reader.json("poses.json").items()}}
    output["source_sha256"] = reader.sha256
    return output


def confirmation_source(runtime, lock_path):
    lock_bytes = lock_path.read_bytes()
    blind_bytes = (runtime / "sealed_001/seal.json").read_bytes()
    scored_bytes = (runtime / "confirm_eval_001/seal.json").read_bytes()
    lock, blind, scored = map(json.loads, (lock_bytes, blind_bytes, scored_bytes))
    require(digest(lock_bytes) == blind["lock"] and digest(blind_bytes) == scored["blind"] and
            blind["time"] == scored["started_after"], "broken confirmation seal chain")
    runs = []
    for job in lock["jobs"]:
        name = job[job.index("--run") + 1]
        path = runtime / "deploy" / name
        launch = path.with_suffix(".launch.json").read_bytes()
        require(digest(launch) == blind["jobs"][name]["launch"] and
                json.loads(launch)["cli"][1:] == job[4:], f"unsealed or changed launch: {name}")
        row = read_run(path)
        require(row["source_sha256"]["blind.json"] == blind["jobs"][name]["blind"], "unsealed worker result")
        runs.append(row)
    require(len(runs) == len(blind["jobs"]) == len({r["run"] for r in runs}) == 8,
            "confirmation run roster mismatch")
    return {"schema": SCHEMA, "runs": runs, "confirmation_digests": {
        "confirmation_lock": digest(lock_bytes), "blind_seal": digest(blind_bytes),
        "evaluation_seal": digest(scored_bytes),
    }}


def historical_trigger_source(root):
    rows = []
    for batch in ("dev", "confirm", "icl"):
        for descriptor in ("AlexNet", "NetVLAD"):
            for variant in ("V00", "V11"):
                tag = f"{descriptor}_{variant}"
                reader = ReceiptReader(root / batch / tag, historical_trigger=True)
                primary = reader.json("X/selected.json")
                require(len(primary) == 40 and all(len(five) == 5 for five in primary.values()),
                        "historical candidate coverage mismatch")
                triggers = {rule: collect_trigger(reader, rule) for rule in ("fallback", "compare")}
                expected = {"fallback": [], "compare": []}
                for q, five in primary.items():
                    solved = [r for r in five if r["status"] == "SOLVED"]
                    if solved:
                        best = min(solved, key=lambda r: (-r["inliers"], r["median_px"], r["rank"]))
                        expected["compare"].append((q, best["g"]))
                    else:
                        expected["fallback"].extend((q, r["g"]) for r in five)
                for rule, trigger in triggers.items():
                    pairs = trigger.get("matcher", {}).get("pairs", [])
                    require(sorted((p["q"], p["g"]) for p in pairs) == sorted(expected[rule]) and
                            set(trigger["selection"]) == set(primary), f"trigger roster {batch}/{tag}/{rule}")
                rows.append({"run": f"{batch}/{tag}", "queries": len(primary),
                             "historical_x_sha256": reader.seal["x"],
                             "historical_rank_sha256": reader.seal["rank"],
                             "source_sha256": reader.sha256, "triggers": triggers})
    return {"schema": SCHEMA, "runs": rows, "scope": "historical_trigger_only"}


def distribution(values):
    values = list(values)
    if not values:
        return {"n": 0, "sum": 0.0, "median": None, "p95": None}
    median = statistics.median(values)
    p95 = statistics.quantiles(values, n=20, method="inclusive")[18] if len(values) > 1 else median
    return {"n": len(values), "sum": math.fsum(values), "median": median,
            "p95": p95, "min": min(values), "max": max(values)}


def first_and_warm(values):
    values = list(values)
    return {"first": values[0] if values else None, "all": distribution(values),
            "warm": distribution(values[1:])}


def matcher_stats(matcher):
    pairs = matcher["pairs"]
    pair_stats = {}
    for component in PAIR_SOURCE:
        order = "match_order" if component == "match" else "solve_order"
        ordered = sorted(pairs, key=lambda row: row[order])
        pair_stats[component] = first_and_warm(p[component] for p in ordered if component in p)
    stages = {k: v for k, v in matcher.items() if k != "pairs"}
    if pairs and "cache_misses" in pairs[0]:
        pair_stats["SIFT_cache_hit_match"] = distribution(p["match"] for p in pairs if p["cache_misses"] == 0)
        pair_stats["SIFT_cache_miss_match"] = distribution(p["match"] for p in pairs if p["cache_misses"] > 0)
    return {**stages, "pairs": len(pairs), "queries": len({p["q"] for p in pairs}),
            "solved": sum(p["solved"] for p in pairs), "per_pair_s": pair_stats}


def visual_stats(visual):
    summary = {k: v for k, v in visual.items() if k not in ("renders", "comparisons", "preprocess", "preprocess_order")}
    per_candidate = {k: first_and_warm(r["full"][k] for r in visual["renders"] if k in r["full"])
                     for k in VISUAL_SOURCE}
    clips = [r["extra_clip_score"] for r in visual["renders"] if r["extra_clip_score"] is not None]
    return {**summary, "candidates": len(visual["renders"]), "compared_groups": len(visual["comparisons"]),
            "query_preprocess_s": first_and_warm(visual["preprocess"][q] for q in visual["preprocess_order"]),
            "per_candidate_s": per_candidate,
            "comparison_s": first_and_warm(r["full"] for r in visual["comparisons"]),
            "additional_clip_candidate_score_s": {
                k: distribution(r[k] for r in clips if k in r) for k in ("shared_score", "inloc")},
            "additional_clip_comparison_s": distribution(r["extra_clip_score"] for r in visual["comparisons"]
                                                         if r["extra_clip_score"] is not None)}


def sum_fields(samples):
    parts = defaultdict(list)
    for sample in samples:
        for k, v in sample.items():
            parts[k].append(v)
    return {k: math.fsum(values) for k, values in parts.items()}


def assign_frames(run, name, matcher=None, visual=None):
    """Group measured work by query without allocating batch startup or idle time."""
    if matcher is not None:
        grouped = defaultdict(list)
        for pair in matcher["pairs"]:
            grouped[pair["q"]].append(pair)
        for q, rows in grouped.items():
            run[q][name] = {"pairs": len(rows), "solved": sum(row["solved"] for row in rows),
                            **sum_fields({k: r[k] for k in ("match", "filter", "fit") if k in r}
                                         for r in rows)}
    if visual is not None:
        grouped = defaultdict(list)
        for q, timing in visual["preprocess"].items():
            grouped[q].append({"preprocess": timing})
        for rec in visual["renders"]:
            grouped[rec["q"]].append({"candidates": 1, **rec["full"]})
            if rec["extra_clip_score"] is not None:
                grouped[rec["q"]].append({"clip_" + k: v for k, v in rec["extra_clip_score"].items()})
        for rec in visual["comparisons"]:
            grouped[rec["q"]].append({"comparison": rec["full"]})
            if rec["extra_clip_score"] is not None:
                grouped[rec["q"]].append({"clip_comparison": rec["extra_clip_score"]})
        for q, rows in grouped.items():
            run[q][name] = sum_fields(rows)


def frame_work(run):
    query = run["retrieval"]["per_query"]
    frames = {q: {"retrieval": parts} for q, parts in query.items()}
    for tool, data in run["matchers"].items():
        assign_frames(frames, tool, matcher=data)
    if "visual" in run:
        assign_frames(frames, "visual", visual=run["visual"])
    for tag, queries in run["selection"].items():
        for q, value in queries.items():
            frames[q].setdefault("selection", {})[tag] = value
    for rule, data in run["triggers"].items():
        assign_frames(frames, "trigger_" + rule + "_SIFT", matcher=data.get("matcher"))
        assign_frames(frames, "trigger_" + rule + "_visual", visual=data.get("visual"))
        for q, value in data["selection"].items():
            frames[q].setdefault("trigger_selection", {})[rule] = value
    return frames


def trigger_stats(triggers, n):
    result = {}
    for rule, actual in triggers.items():
        spent = actual["wall_s"]
        executed = matcher_stats(actual["matcher"]) if "matcher" in actual else None
        checked = visual_stats(actual["visual"]) if "visual" in actual else None
        count = executed["queries"] if executed else 0
        result[rule] = {"wall_s": spent, "localize_outer_wall_s": actual["localize_outer_wall_s"],
                        "pairs": executed["pairs"] if executed else 0, "queries": count,
                        "trigger_fraction": count / n, "wall_s_per_input_query": spent / n,
                        "matcher": executed, "visual": checked,
                        "per_query_selection_s": distribution(actual["selection"].values())}
        for key in ("reasons", "returned_by_tool"):
            if key in actual:
                result[rule][key] = actual[key]
    return result


def summarize_historical_trigger(run):
    return {"queries": run["queries"],
            "actual_triggers": trigger_stats(run["triggers"], run["queries"])}


def summarize_run(run):
    n = len(run["retrieval"]["query_order"])
    matches = {k: matcher_stats(v) for k, v in run["matchers"].items()}
    visual = visual_stats(run["visual"]) if "visual" in run else None
    trigger = trigger_stats(run["triggers"], n)
    peaks = [run["gallery"]["peak_rss_kib"], run["retrieval"]["process"]["peak_rss_kib"]]
    all_matches = list(matches.values()) + [t["matcher"] for t in trigger.values() if t["matcher"]]
    all_visual = ([visual] if visual else []) + [t["visual"] for t in trigger.values() if t["visual"]]
    for matcher in all_matches:
        peaks.extend([matcher[k]["peak_rss_kib"] for k in ("match_process", "fit_process")])
    for worker in all_visual:
        peaks.append(worker["process"]["peak_rss_kib"])
    retrieval = {k: v for k, v in run["retrieval"].items() if k not in ("per_query", "query_order")}
    first_n = 8 if run["parameter"]["descriptor"] == "AlexNet" else 1
    order = run["retrieval"]["query_order"]
    times = [math.fsum(run["retrieval"]["per_query"][q].values()) for q in order]
    retrieval["per_query_measured_s"] = {"first_group_queries": first_n,
                                          "first_group": distribution(times[:first_n]),
                                          "warm": distribution(times[first_n:])}
    frames = frame_work(run)
    frame_data = defaultdict(list)
    for frame in frames.values():
        for name, source in frame.items():
            frame_data[name].append(math.fsum(v for k, v in source.items() if k not in ("candidates", "pairs", "solved")))
    main_scope = [run["gallery"]["sandbox_wall_s"], retrieval["stage_wall_s"]]
    main_scope += [m["localize_wall_s"] for m in matches.values()]
    main_scope += [visual["process"]["wall_s"]] if visual else []
    main_scope += [row["wall_s"] for row in trigger.values()]
    return {
        "queries": n, "parameter": run["parameter"], "launch_wall_s": run["launch_wall_s"],
        "worker_wall_s": run["worker_wall_s"], "launch_wall_s_per_input_query": run["launch_wall_s"] / n,
        "unattributed_worker_wall_s_approx": run["worker_wall_s"] - math.fsum(main_scope),
        "gallery": {**run["gallery"], "per_camera_s": first_and_warm(s for _, s in run["gallery_camera_s"])},
        "retrieval": retrieval, "full_matchers": matches,
        "visual": visual, "actual_triggers": trigger, "cache": run["cache"],
        "observed_largest_individual_worker_rss_kib": max(peaks),
        "cuda_peak_allocated_mib": max(m["cuda_peak_allocated_mib"] for m in all_matches),
        "cuda_peak_reserved_mib": max(m["cuda_peak_reserved_mib"] for m in all_matches),
        "frame_measured_work_s": {name: distribution(s) for name, s in frame_data.items()},
        "each_query": frames,
    }


def formatted(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    collect = sub.add_parser("collect", help="read explicit sealed run directories")
    collect.add_argument("--output", type=Path, required=True)
    collect.add_argument("runs", type=Path, nargs="+")
    confirm = sub.add_parser("collect-confirmation", help="verify the confirmation seal chain, then collect")
    confirm.add_argument("--runtime", type=Path, required=True)
    confirm.add_argument("--lock", type=Path, required=True)
    confirm.add_argument("--output", type=Path, required=True)
    triggers = sub.add_parser("collect-old-triggers", help="collect the 12 sealed historical triggered runs")
    triggers.add_argument("--root", type=Path, required=True)
    triggers.add_argument("--output", type=Path, required=True)
    check = sub.add_parser("recheck", help="recompute and verify a portable summary")
    check.add_argument("evidence", type=Path)
    args = parser.parse_args()
    if args.mode == "collect":
        require(len({p.name for p in args.runs}) == len(args.runs), "duplicate run name")
        source = {"schema": SCHEMA, "runs": [read_run(path) for path in args.runs]}
    elif args.mode == "collect-confirmation":
        source = confirmation_source(args.runtime, args.lock)
    elif args.mode == "collect-old-triggers":
        source = historical_trigger_source(args.root)
    else:
        out = args.evidence
        compressed = (out / "samples.json.gz").read_bytes()
        source = json.loads(gzip.decompress(compressed))
    if args.mode != "recheck":
        out = args.output
        out.mkdir(parents=True, exist_ok=True)
        compressed = gzip.compress(formatted(source), compresslevel=9, mtime=0)
        (out / "samples.json.gz").write_bytes(compressed)
    require(source["schema"] == SCHEMA, "wrong schema")
    summarize = (summarize_historical_trigger if source.get("scope") == "historical_trigger_only"
                 else summarize_run)
    summary = {"schema": SCHEMA, "samples_sha256": digest(compressed),
               "runs": {run["run"]: summarize(run) for run in source["runs"]}}
    if "confirmation_digests" in source:
        summary["confirmation_digests"] = source["confirmation_digests"]
    if args.mode != "recheck":
        (out / "summary.json").write_bytes(formatted(summary))
    else:
        require(json.loads((out / "summary.json").read_bytes()) == summary, "summary drift")
    for name, row in summary["runs"].items():
        actual = [f"{k} {v['queries']} frames/{v['pairs']} pairs, {v['wall_s']:.3f}s"
                  for k, v in sorted(row["actual_triggers"].items())]
        prefix = f"{name} {row['queries']} queries. "
        if "launch_wall_s" in row:
            prefix += f"Launch {row['launch_wall_s']:.3f}s, retrieval {row['retrieval']['stage_wall_s']:.3f}s. "
        print(prefix + ", ".join(actual))


if __name__ == "__main__":
    main()
