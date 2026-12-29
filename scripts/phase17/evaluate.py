"""Truth-side evaluation only. This module is never imported by deployment."""

import math
from .paths import R, F, H, REPO, NEW, read


def truth(batch):
    if batch in NEW:
        from pathlib import Path

        path = Path(read(R / "scene/inputs.json")[batch]["truth"])
    else:
        path = {
            "dev": F / "room/prep_001/lists/confirm_low.json",
            "confirm": REPO / "study/phase16/evidence/locks/new_poses.json",
            "icl": H / "lists/confirm_low.json",
        }[batch]
    rows = read(path)["frames"]
    result = {r["id"]: r["c2w"] for r in rows}
    assert len(result) == len(rows) == 40
    return result


def error(a, b):
    t = math.dist([v[3] for v in a[:3]], [v[3] for v in b[:3]])
    trace = sum(a[i][j] * b[i][j] for i in range(3) for j in range(3))
    angle = math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1) / 2))))
    return dict(
        t=t,
        r=angle,
        correct=t <= 0.5 and angle <= 30,
        strict=t <= 0.05 and angle <= 5,
        severe=t > 1 or angle > 60,
    )


def assess(bank, decisions, gt):
    result = {}
    for tag, queries in bank.items():
        assert set(queries) == set(gt) == set(decisions[tag])
        result[tag] = {}
        for q, v in queries.items():
            rows = v["five"]
            candidates = [
                error(r["estimate_c2w"], gt[q]) if r["status"] == "SOLVED" else None
                for r in rows
            ]
            methods = {}
            for method, decision in decisions[tag][q]["plans"].items():
                rank = decision["rank"]
                if rank:
                    selected = (
                        bank[tag[:-1] + "SIFT"][q]["five"]
                        if decision["tool"] == "SIFT"
                        else rows
                    )
                    r = selected[rank - 1]
                    assert (
                        r["rank"] == rank
                        and r["status"] == "SOLVED"
                        and not decision["rejected"]
                    )
                    methods[method] = error(r["estimate_c2w"], gt[q])
                else:
                    methods[method] = None
            result[tag][q] = dict(candidates=candidates, methods=methods)
    return result
