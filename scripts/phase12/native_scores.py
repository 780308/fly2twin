"""One C0/C1 comparison on the same unwarped hidden-robot views."""
import csv
from scripts.phase10.film.score_dev import compare, mean, run as evaluate
from .runtime import read, write


def paired(data, stats, new, old):
    def samples(arm):
        return {(r["label"], r["region"]): {k: float(r[k]) for k in ("psnr_db", "lpips_alex", "rmse_8bit")}
                for r in data if r["arm"] == arm and r["split"] != "train" and r["region"] != "center"}

    a, b = samples(old), samples(new)
    if set(a) != set(b):
        raise ValueError(f"Unpaired native views in {new} vs {old}")
    full = [key for key in a if key[1] == "full"]
    rois = [key for key in a if key[1] != "full"]
    if len(full) != 20 or len(rois) != 8:
        raise ValueError("Expected exactly 20 development cameras and 8 named regions")

    def details(ids):
        rows = [{"view": key[0], "region": key[1], **compare(a[key], b[key])} for key in ids]
        return {**compare(mean([a[i] for i in ids]), mean([b[i] for i in ids])),
                "n": len(ids), "lower_lpips": sum(r["lpips_change"] < 0 for r in rows),
                "higher_psnr": sum(r["psnr_gain_db"] > 0 for r in rows),
                "worst_lpips_change": max(rows, key=lambda r: r["lpips_change"]),
                "best_lpips_change": min(rows, key=lambda r: r["lpips_change"]),
                "worst_psnr_change": min(rows, key=lambda r: r["psnr_gain_db"])}

    tail = sorted(full, key=lambda k: a[k]["lpips_alex"], reverse=True)[:4]
    return {**details(full), "roi": details(rois),
            "tail": {"views": [i[0] for i in tail], **details(tail)},
            "center": compare(stats[old]["known_dev_center"], stats[new]["known_dev_center"])}


def score(run, raw, variant, assets):
    out = run / f"score_{variant}"
    variants = ["C0", "C1"] if variant == "C1" else ["C0"]
    arms = [f"{v}_{s}" for v in variants for s in ("RGB", "H2")]
    paths = [f"{arm}={assets(run, arm, 'dev')}" for arm in arms]
    evaluate(run / "cameras/dev_plan.json", raw, out, paths)
    stats = read(out / "appearance.json")["arms"]
    with (out / "per_view_roi.csv").open(newline="") as stream:
        data = list(csv.DictReader(stream))
    comparisons = [("C0_H2", "C0_RGB")]
    if variant == "C1":
        comparisons += [("C1_RGB", "C0_RGB"), ("C1_H2", "C0_H2"),
                        ("C1_H2", "C1_RGB"), ("C1_H2", "C0_RGB")]
        control = read(run / "score_C0/appearance.json")["arms"]
        if any(stats[k] != v for k, v in control.items()):
            raise ValueError("Re-scored C0 controls differ from the original scores")
    pairs = {f"{new}_vs_{old}": paired(data, stats, new, old) for new, old in comparisons}
    record = [s for s in ("RGB", "H2") if variant == "C1" and pairs[f"C1_{s}_vs_C0_{s}"]["pass"]]
    eligible = [f"C1_{s}" for s in record if pairs[f"C1_{s}_vs_C0_RGB"]["pass"]]
    candidate = min(eligible, key=lambda k: stats[k]["known_dev_full"]["lpips_alex"], default=None)
    write(out / "decision.json", {
        "pairs": pairs, "record": record, "candidate": candidate,
        "decision_basis": "Full-image development means only. Candidates also require full live take and visual review.",
        "scope": "Fixed renderer, camera, map and geometry. Photo and H2 texture comparison, one training recipe.",
    })
    print("Record C1:", record, "Eligible for review:", candidate, flush=True)
