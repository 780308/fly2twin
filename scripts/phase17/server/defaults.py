"""Check unflagged deployments against the seen ICL V00 archive, without labels."""

import math
from collections import Counter
from pathlib import Path

from scripts.phase12.runtime import files, read, sha

from ..paths import E, R
from ..portable import load, require

PARAMS = {
    "descriptor": "AlexNet",
    "variant": "V00",
    "tool": "X",
    "strategy": "B0",
    "reject": False,
    "second": None,
    "research": False,
}
INPUT_OPTIONS = {"--run", "--scene", "--local", "--cameras", "--query"}


def check(folder, archive):
    doc = folder.with_suffix(".launch.json")
    launch = read(doc)
    require(
        launch["status"] == "complete" and launch["exit"] == 0, "partial deployment"
    )
    require(files(folder) == launch["products"], "deployment files")
    command = launch["cli"][1:]
    require(
        len(command) == 10 and set(command[::2]) == INPUT_OPTIONS,
        "unexpected CLI flags",
    )
    parents = launch["parents"]
    require(parents["parameters"] == PARAMS, "changed defaults")
    require(
        not any(Path(k).name == "tau.json" for k in parents["config"]),
        "calibration mounted",
    )
    for name in (
        "visual",
        "SIFT",
        "trigger_compare",
        "trigger_fallback",
        "decisions.json",
    ):
        require(not (folder / name).exists(), "unexpected optional stage")
    blind = read(folder / "blind.json")
    require(
        blind["poses"] == sha(folder / "poses.json") and blind["parameters"] == PARAMS,
        "responses",
    )
    reference = archive["groups"]["AlexNet_V00_X"]
    ref_rank = archive["rankings"]["AlexNet_V00"]
    ranks = read(folder / "rank/ranks.json")
    poses = read(folder / "poses.json")
    require(len(poses) == len(reference) == blind["queries"] == 40, "roster size")
    require(
        set(poses) == set(reference) == set(ranks["ranking"]) == set(ranks["scores"]),
        "query IDs",
    )
    require(
        ranks["active"] == ref_rank["active"]
        and ranks["variant"] == "V00"
        and ranks["descriptor"] == "AlexNet",
        "gallery",
    )
    rows = read(folder / "X/pairs.json")
    require(len(rows) == 200, "missing pairs")
    count = Counter()
    for qi, q in enumerate(sorted(reference)):
        ref = reference[q]
        top = [
            [g, d]
            for g, d in zip(
                ranks["ranking"][q][:5], ranks["scores"][q][:5], strict=True
            )
        ]
        require(top == ref_rank["data"][q] and len(top) == 5, "ranking")
        for j, row in enumerate(ref["five"]):
            slot = qi * 5 + j
            current = rows[slot]
            # A slot is the local offset into this run's array. Historical arrays
            # combine tools and are indexed separately. Compare physical pairs.
            require(
                current["slot"] == slot
                and current["q"] == q
                and current["g"] == top[j][0],
                "slot",
            )
            expected = {
                k: v
                for k, v in row.items()
                if k
                not in {
                    "slot",
                    "rank",
                    "similarity",
                    "indices",
                    "indices_digest",
                    "source",
                    "render_id",
                    "render",
                }
                and not k.endswith("_s")
            }
            actual = {
                k: v for k, v in current.items() if k != "slot" and not k.endswith("_s")
            }
            require(actual == expected, (q, j, "candidate"))
        solved = [r for r in ref["five"] if r["status"] == "SOLVED"]
        best = min(
            solved,
            key=lambda r: (-r["inliers"], r["median_px"], r["rank"]),
            default=None,
        )
        require(
            (best["rank"] if best else 0) == ref["plans"]["B0"]["rank"], "B0 winner"
        )
        g = best["g"] if best else None
        expected = {
            "status": "UNVERIFIED_RETURN" if best else "NO_POSE",
            "pose": best["estimate_c2w"] if best else None,
            "original": g,
            "final": g,
            "final_tool": "X" if best else None,
            "evidence": None,
            "score": 0 if best else None,
            "threshold": None,
            "rejected": False,
            "reason": "SELECTED" if best else "NO_POSE",
        }
        out = poses[q].copy()
        component, selection = out.pop("component_s"), out.pop("selection_s")
        require(
            math.isfinite(component)
            and component >= selection >= 0
            and out == expected,
            (q, "output"),
        )
        count[out["status"]] += 1
    print(
        "PASS",
        folder.name,
        sha(doc),
        len(poses),
        "rankings,",
        len(rows),
        "pairs,",
        dict(count),
    )
    return parents


if __name__ == "__main__":
    source = E / "blind/icl.json.gz"
    require(
        sha(source) == read(E / "inventory.json")["blind/icl.json.gz"],
        "archive identity",
    )
    data = load(source)
    first, second = [check(R / "deploy" / f"default_icl_{i:03}", data) for i in (1, 2)]
    require(first == second, "parents changed")
