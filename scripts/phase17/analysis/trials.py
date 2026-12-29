"""Read-only cold trial audit, numeric accounting and per-net-result costs."""

import argparse
from pathlib import Path
from statistics import median
from ..portable import E, MAIN, require, sha, load
from ..tables import ratio


def verify_server(runtime, trial, group):
    name = trial["name"]
    base = runtime / "deploy" / name
    job = runtime / "operations" / name
    launch = base.with_suffix(".launch.json")
    summary = load(launch)
    sample = load(runtime / "benchmark" / (name + ".json"))
    require(
        summary["status"] == "complete"
        and summary["exit"] == 0
        and (job / "exit").read_text().strip() == "0"
        and "Exit status: 0" in (job / "time").read_text()
        and sample["launch"] == sha(launch.read_bytes())
        and all(trial[k] == v for k, v in sample.items()),
        ("receipt", name),
    )
    require(
        not any(p.is_symlink() for p in base.rglob("*"))
        and {
            p.relative_to(base).as_posix(): sha(p.read_bytes())
            for p in base.rglob("*")
            if p.is_file()
        }
        == summary["products"],
        ("artifact", name),
    )
    status = load(base / "blind.json")
    params = status["parameters"]
    method = (
        "C/" + params["second"]
        if params["second"]
        else "B/V-held"
        if params["reject"]
        else params["strategy"]
    )
    require(
        method == trial["method"]
        and not params["research"]
        and f"{params['descriptor']}_{params['variant']}_{params['tool']}" == MAIN
        and params == summary["parents"]["parameters"]
        and status["poses"] == sha((base / "poses.json").read_bytes())
        and status["queries"] == 40
        and status["wall_s"] == trial["inner_s"]
        and summary["seconds"] == trial["cold_s"],
        ("trial", name),
    )
    poses = load(base / "poses.json")
    require(
        [f["component_s"] for f in poses.values()] == trial["components"]
        and set(poses) == set(group[MAIN]),
        ("roster", name),
    )
    ranking = load(base / "rank/ranks.json")
    require(set(ranking["ranking"]) == set(poses), "ranking queries")
    matches = {(r["q"], r["g"]): r for r in load(base / "X/pairs.json")}
    require(len(matches) == 200, "incomplete matches")
    for q, response in poses.items():
        compressed = group[MAIN][q]
        plan = compressed["plans"][method]
        original = compressed["plans"]["B0"]["rank"]
        require(
            [r["g"] for r in compressed["five"]] == ranking["ranking"][q][:5],
            ("top five", name, q),
        )
        for r in compressed["five"]:
            real = matches[q, r["g"]]
            require(
                all(
                    real.get(key) == r.get(key)
                    for key in (
                        "status",
                        "g_sha",
                        "q_sha",
                        "points_sha",
                        "index_sha",
                        "support_sha",
                        "estimate_c2w",
                        "inliers",
                        "median_px",
                        "z_sha",
                    )
                ),
                ("fit", name, q),
            )
        row = (
            group["AlexNet_V11_" + (plan["tool"] or "X")][q]["five"][plan["rank"] - 1]
            if plan["rank"]
            else None
        )
        expected = (
            "REJECTED"
            if plan["rejected"]
            else "NO_POSE"
            if not row
            else "VERIFIED_RETURN"
            if plan["verified"]
            else "UNVERIFIED_RETURN"
        )
        require(
            response["status"] == expected
            and response["pose"] == (row["estimate_c2w"] if row else None)
            and response["final"] == (row["g"] if row else None)
            and response["final_tool"] == ((plan["tool"] or "X") if row else None)
            and response["original"]
            == (compressed["five"][original - 1]["g"] if original else None)
            and [
                response[k]
                for k in ("evidence", "reason", "score", "threshold", "rejected")
            ]
            == [plan[k] for k in ("verified", "reason", "d", "tau", "rejected")],
            ("delivered pose", name, q),
        )


def trials(summaries):
    totals = {
        (v["batch"], v["strategy"]): v
        for v in summaries
        if v["tag"] == MAIN and v["subset"] == "all"
    }
    for batch, k in [("dev", 4), ("icl", 9)]:
        data = load(E / "costs" / ("dedicated_" + batch + ".json"))
        first, second = data[:k], data[k:]
        require(
            len(data) == k * 2
            and [d["method"] for d in first] == [d["method"] for d in reversed(second)]
            and all(d["repetition"] == 1 for d in first)
            and all(d["repetition"] == 2 for d in second),
            "counterbalance",
        )
        for r in data:
            m = r["method"]
            require(
                r["batch"] == batch
                and r["verified"] == len(r["components"]) == 40
                and r["seconds"] >= r["cold_s"] >= r["inner_s"] > 0
                and r["denied"] == 0
                and r["samples"] > 0
                and r["median_components_s"] == median(r["components"])
                and r["p95_components_s"] == sorted(r["components"])[37],
                r["name"],
            )
            (ctrl,) = [
                s
                for s in data
                if s["method"] == "B0" and s["repetition"] == r["repetition"]
            ]
            extra = r["cold_s"] - ctrl["cold_s"]
            base = totals[batch, "B0"]
            result = totals[batch, m]
            strict = result["strict"] - base["strict"]
            avoided = base["severe"] - result["severe"]
            yield dict(
                run=r["name"],
                batch=batch,
                strategy=m,
                repeat=r["repetition"],
                inputs=40,
                total_s=r["seconds"],
                cold_s=r["cold_s"],
                worker_s=r["inner_s"],
                gallery_s=r["gallery_s"],
                med_component_s=r["median_components_s"],
                p95_component_s=r["p95_components_s"],
                peak_summed_rss_mib=r["peak_rss_sum"] / 2**20,
                peak_allocated_disk_mib=r["max_allocated_disk"] / 2**20,
                retained_mib=r["final_disk"] / 2**20,
                cuda_allocated_mib=r["gpu_alloc_mib"],
                cuda_reserved_mib=r["gpu_reserved_mib"],
                delta_vs_B0_s=extra,
                strict_gain_net=strict,
                severe_avoided_net=avoided,
                seconds_per_additional_strict=ratio(extra, strict)
                if strict > 0
                else None,
                seconds_per_severe_avoided=ratio(extra, avoided)
                if avoided > 0
                else None,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime", required=True, type=Path)
    root = p.parse_args().runtime
    for batch in ["dev", "icl"]:
        parent = root / "operations" / ("benchmark_" + batch + "_001")
        require(
            (parent / "exit").read_text().strip() == "0"
            and "Exit status: 0" in (parent / "time").read_text(),
            "benchmark parent",
        )
        bank = load(E / "blind" / (batch + ".json.gz"))["groups"]
        records = load(E / "costs" / ("dedicated_" + batch + ".json"))
        for trial in records:
            verify_server(root, trial, bank)
        print(
            batch,
            "PASS",
            len(records),
            "processes,",
            len(records) * 200,
            "candidates,",
            len(records) * 40,
            "outputs",
        )
