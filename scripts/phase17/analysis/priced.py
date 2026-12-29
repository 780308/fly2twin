"""Compute same-batch costs without making a cold-wall claim for shared work."""

from math import fsum
from ..portable import E, load, sha, require
from ..costs import summarize_run, summarize_historical_trigger, SCHEMA


def records(scope):
    root = E / "costs" / scope
    src = load(root / "samples.json.gz")
    result = load(root / "summary.json")
    require(
        sha((root / "samples.json.gz").read_bytes()) == result["samples_sha256"]
        and src["schema"] == result["schema"] == SCHEMA
        and len(src["runs"]) == len(result["runs"]),
        "timing container",
    )
    summarize = (
        summarize_historical_trigger if scope == "old_triggers" else summarize_run
    )
    if scope == "confirmation":
        require(
            src["confirmation_digests"] == result["confirmation_digests"],
            "cost lineage",
        )
    for raw in src["runs"]:
        row = summarize(raw)
        require(
            row == result["runs"][raw["run"]], ("drift in cost summary", raw["run"])
        )
        yield raw, row


def accounting(summaries):
    totals = {
        (v["batch"], v["tag"], v["strategy"]): v
        for v in summaries
        if v["subset"] == "all"
    }
    for scope in ("old", "confirmation", "old_triggers"):
        for raw, row in records(scope):
            name = raw["run"]
            if scope == "old_triggers":
                batch, tag = name.split("/")
            else:
                p = row["parameter"]
                tag = p["descriptor"] + "_" + p["variant"]
                batch = name.split("_")[1] if scope == "old" else name.split("_")[0]
            tag += "_X"
            base = totals[batch, tag, "B0"]

            def cost(method, label, seconds, pairs, renders):
                got = totals[batch, tag, method]
                added = got["correct"] - base["correct"]
                strict = got["strict"] - base["strict"]
                severe = base["severe"] - got["severe"]
                return dict(
                    batch=batch,
                    tag=tag,
                    run=name,
                    scope=scope,
                    basis=label,
                    method=method,
                    extra_pairs=pairs,
                    renders=renders,
                    charged_s=seconds,
                    net_correct=added,
                    net_strict=strict,
                    avoided_severe=severe,
                    added_severe=got["added_severe"],
                    s_per_correct=seconds / added if added > 0 else None,
                    s_per_strict=seconds / strict if strict > 0 else None,
                    s_per_severe_avoided=seconds / severe if severe > 0 else None,
                )

            for rule, charge in row["actual_triggers"].items():
                pairs = charge["pairs"]
                require(
                    pairs
                    == (
                        base["no_pose"] * 5 if rule == "fallback" else base["returned"]
                    ),
                    "trigger volume",
                )
                n_rendered = (
                    charge["visual"]["candidates"] if charge.get("visual") else 0
                )
                yield cost(
                    "C/" + rule,
                    "actual_trigger_wall",
                    charge["wall_s"],
                    pairs,
                    n_rendered,
                )
            if scope == "old_triggers":
                continue
            # These are recorded timers, not a simulated full online latency.
            # Charge the shared open and all 40 query preparations to each
            # hypothetical comparison. Exclude sandbox, disk, and scoring the
            # other tool. The shared V scorer also evaluates exclusion masks.
            v = raw["visual"]
            fixed = v["scene_load_and_rays_s"] + fsum(v["preprocess"].values())
            views = [x["full"] for x in v["renders"] if x["tool"] == "X"]
            x = row["full_matchers"]["X"]
            require(len(views) == x["solved"], "wrong render count")
            for method, key in [("B-geo", "bgeo"), ("MeshLoc", "meshloc")]:
                yield cost(
                    method,
                    "occupied_cells_only",
                    x["per_pair_s"][key]["all"]["sum"],
                    0,
                    0,
                )
            for method, key in [("V-held", "shared_score"), ("InLoc", "inloc")]:
                amount = fixed + fsum(x["render"] + x[key] for x in views)
                yield cost(
                    method,
                    "open_plus_preprocess_plus_render_and_score",
                    amount,
                    0,
                    len(views),
                )
