"""Case panels remain beside the licensed images. Numeric selection is public."""

import argparse
from functools import lru_cache
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from scripts.phase12.runtime import sha, write
from scripts.phase16.gallery import read_rgb
from .paths import R, E, inputs, PRIMARY, NEW
from .portable import batch_data
from .visual import X, Y, digest, masks

matplotlib.rcParams.update(
    {"font.family": "Noto Sans CJK SC", "axes.unicode_minus": False}
)
INK = "#172D40"
BLUE = "#166980"
RED = "#AE412F"


@lru_cache(maxsize=5)
def get(batch):
    return batch_data(batch)


def selected(old_only=False):
    examples = [
        ("304 与 117", "confirm", PRIMARY, "new2_01_h018"),
        ("严重错解被拦截", "icl", PRIMARY, "confirm1_08_h018"),
        ("严重错解通过", "icl", "NetVLAD_V00_X", "confirm3_08_h018"),
        ("同一查询另一图库", "icl", "NetVLAD_V11_X", "confirm3_08_h018"),
    ]
    if not old_only:
        for batch in NEW:
            bank, labels = get(batch)
            seen = {}
            for q, f in sorted(bank["groups"][PRIMARY].items()):
                s = labels["results"][PRIMARY][q]["methods"]
                b = s["B0"]
                h = s["V-held"]
                a = f["plans"]["V-held"]
                r = f["plans"]["B/V-held"]
                for key, yes in [
                    ("首个救回", b and not b["strict"] and h["strict"]),
                    ("首个退步", b and b["strict"] and not h["strict"]),
                    ("首个误拒", b and b["correct"] and r["rejected"]),
                    (
                        "首个证据不足",
                        a["reason"] == "INSUFFICIENT_EVIDENCE"
                        or r["reason"] == "INSUFFICIENT_EVIDENCE",
                    ),
                ]:
                    if yes:
                        seen.setdefault(key, q)
            for name in ("首个救回", "首个退步", "首个误拒", "首个证据不足"):
                examples.append((name, batch, PRIMARY, seen.get(name)))
    return examples


def panel(label, batch, tag, q, dest):
    bank, labels = get(batch)
    frame = bank["groups"][tag][q]
    entries = [r for r in frame["five"] if r["status"] == "SOLVED"]
    query = inputs(batch)["query"] / "rgb" / (q + ".png")
    assert bank["queries"][q] == sha(query)
    prefix = tag.rsplit("_", 1)[0]
    path = (
        R / "deploy" / (batch + "_" + prefix + "_001") / "visual"
        if batch in NEW
        else R / "visual_001" / batch / (prefix if batch == "icl" else "hall")
    )
    actual = []
    for r in entries:
        with np.load(path / "blind" / (str(r["render_id"]) + ".npz")) as z:
            a = {k: z[k] for k in ("rgb", "z", "safe", "clear", "unused", "distance")}
        assert (
            digest(a["rgb"]) == r["render"][0]["rgb"]
            and digest(a["distance"]) == r["render"][0]["dist"]
        )
        actual.append(a)
    scope = masks(actual)
    held = scope["V-held"]
    common = scope["V-common"]
    b = frame["plans"]["B0"]
    best = frame["plans"]["V-held"]
    check = frame["plans"]["B/V-held"]
    fig, axes = plt.subplots(
        len(actual),
        4,
        figsize=(14.6, 1.6 + 3.55 * len(actual)),
        squeeze=False,
        facecolor="#F7F9FA",
    )
    fig.subplots_adjust(
        left=0.025,
        right=0.975,
        top=1 - 0.97 / fig.get_figheight(),
        bottom=0.67 / fig.get_figheight(),
        wspace=0.055,
        hspace=0.25,
    )
    fig.text(
        0.025,
        1 - 0.32 / fig.get_figheight(),
        f"{batch}   /   {q}    ·    {label}",
        color=INK,
        size=16,
        weight="bold",
    )
    fig.text(
        0.025,
        1 - 0.61 / fig.get_figheight(),
        f"{tag}     B0  #{b['rank']}    V-held  #{best['rank']}    "
        f"共同安全窗 {common.sum()}    保留 {held.sum()}    单解核验 {check['reason']}    τ = {check['tau']:.4f}",
        color=BLUE,
        size=11,
    )
    for i, (ax, a, r, s) in enumerate(
        zip(axes, actual, entries, frame["A"][0]["scores"]["V-held"], strict=True)
    ):
        assert digest(held) == s["mask"]
        rank = r["rank"]
        err = labels["results"][tag][q]["candidates"][rank - 1]
        visible = np.zeros((480, 640, 3), np.uint8)
        visible[:] = [31, 47, 62]
        for y, x, ok, show in zip(Y, X, common, held):
            if ok:
                visible[y - 3 : y + 4, x - 3 : x + 4] = (
                    [71, 200, 182] if show else [245, 160, 75]
                )
        ax[0].imshow(read_rgb(query))
        ax[1].imshow(a["rgb"])
        ax[2].imshow(visible)
        ax[3].imshow(np.zeros((480, 640)), vmin=0, vmax=1, cmap="gray")
        ax[3].scatter(
            X[held],
            Y[held],
            c=a["distance"][held],
            s=7,
            cmap="magma",
            marker="s",
            vmin=0,
            vmax=1.4142,
            linewidths=0,
        )
        for aa in ax:
            aa.set_axis_off()
        distance = "NA" if s["d"] is None else f"{s['d']:.4f}"
        titles = [
            f"原图   ·   #{rank}  {r['g'][:4]}   {r['inliers']} 内点",
            f"A 首交   ·   {err['t'] * 100:.2f} cm  /  {err['r']:.2f}°",
            "青绿保留   /   橙色排除",
            f"保留窗距离   ·   中位 {distance}",
        ]
        for aa, title in zip(ax, titles):
            aa.set_title(title, fontsize=11, color=INK)
    fig.text(
        0.025,
        0.19 / fig.get_figheight(),
        "橙色为与拟合支持相交的窗口。深蓝为共同核验前已排除的区域。右列越亮距离越大（0–1.414），黑底不计分。",
        color=INK,
        fontsize=10,
    )
    fig.savefig(dest, dpi=125, metadata={"Software": "Fly2Twin"})
    plt.close(fig)
    return dict(
        path=dest.name,
        sha256=sha(dest),
        original=b["rank"],
        winner=best["rank"],
        single=check["reason"],
        candidates=[
            dict(
                g=r["g"],
                inliers=r["inliers"],
                d=s["d"],
                windows=s["n"],
                **labels["results"][tag][q]["candidates"][r["rank"] - 1],
            )
            for r, s in zip(entries, frame["A"][0]["scores"]["V-held"])
        ],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--old", action="store_true")
    args = ap.parse_args()
    out = R / args.run
    out.mkdir()
    index = []
    for i, (label, batch, tag, q) in enumerate(selected(args.old)):
        item = dict(label=label, batch=batch, tag=tag, q=q)
        if q:
            item.update(panel(label, batch, tag, q, out / f"case_{i:02d}.png"))
        index.append(item)
    write(out / "index.json", index)
    if not args.old:
        write(E / "cases.json", index)
