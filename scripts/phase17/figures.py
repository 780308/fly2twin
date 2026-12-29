"""Deterministic, image-free report figures. No raw scene images or labels enter inference."""

import csv
import gzip
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from .portable import E, MAIN, BATCHES, load, batch_data

ROOT = E / "figures"
INK = "#132F45"
FAINT = "#587080"
GREEN = "#007F78"
GOLD = "#EFB243"
RED = "#BA4B34"
BLUE = "#27689A"
PAPER = "#F7FAFB"
GRAY = "#D6E3E9"
plt.rcParams.update(
    {
        "font.family": "Noto Sans CJK SC",
        "font.size": 11,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRAY,
        "text.color": INK,
        "xtick.color": FAINT,
        "ytick.color": INK,
        "axes.labelcolor": FAINT,
        "axes.titleweight": "bold",
        "axes.facecolor": PAPER,
        "figure.facecolor": PAPER,
    }
)


def table(name):
    with gzip.open(E / "tables" / (name + ".csv.gz"), "rt") as f:
        return list(csv.DictReader(f))


def heading(fig, label, subtitle):
    fig.text(0.052, 0.935, label, size=21, weight="bold")
    fig.text(0.052, 0.88, subtitle, size=12, color=FAINT)


def save(fig, name):
    ROOT.mkdir(exist_ok=True)
    fig.savefig(ROOT / (name + ".png"), dpi=150, metadata={"Software": "Fly2Twin"})
    plt.close(fig)


def loss(summary):
    fig = plt.figure(figsize=(13.5, 6.6))
    heading(
        fig,
        "前五已有严格解，最后选对了多少？",
        "AlexNet V11 + X     /     每批 40 帧，严格门为 5 cm 且 5°。右侧逐帧比较 V-held 与 B0。",
    )
    ax = fig.add_axes([0.155, 0.21, 0.49, 0.55])
    labels = [
        "大厅 1 · 已见",
        "大厅 2 · 已见",
        "客厅 · 已见",
        "新房间 · 确认",
        "客厅 · 新路线",
    ]
    for i, batch in enumerate(BATCHES):
        b = summary[batch, MAIN, "B0"]
        a = summary[batch, MAIN, "V-held"]
        c = int(b["strict"])
        upper = int(b["R_strict"])
        for start, width, color in (
            (0, c, BLUE),
            (c, upper - c, GOLD),
            (upper, 40 - upper, GRAY),
        ):
            if width:
                ax.barh(i, width, left=start, color=color, height=0.53)
                ax.text(
                    start + width / 2,
                    i,
                    str(width),
                    ha="center",
                    va="center",
                    weight="bold",
                    size=11,
                    color="white" if color == BLUE else INK,
                )
        for x, key in (
            (42, "R_strict"),
            (47, "gain"),
            (52, "loss"),
            (57, "strict"),
            (62, "positive_segments"),
        ):
            color = GREEN if key == "gain" else RED if key == "loss" else INK
            ax.text(
                x,
                i,
                a[key] + ("/4" if key == "positive_segments" else ""),
                ha="center",
                va="center",
                color=color,
                weight="bold" if key == "strict" else "normal",
                size=12,
                clip_on=False,
            )
    ax.set_xlim(0, 40)
    ax.set_ylim(4.55, -0.55)
    ax.set_xticks(range(0, 41, 5))
    ax.set_yticks(range(5), labels)
    ax.tick_params(length=0, pad=8)
    ax.spines["left"].set_visible(False)
    ax.axhline(2.5, ls="--", color=FAINT, lw=0.7, xmin=-0.25, xmax=1.63, clip_on=False)
    for x, name in zip(
        (42, 47, 52, 57, 62), ("上限 R", "救回", "丢失", "V-held", "净增段")
    ):
        ax.text(
            x,
            -0.75,
            name,
            ha="center",
            va="bottom",
            color=FAINT,
            fontsize=10,
            clip_on=False,
        )
    ax.legend(
        handles=[
            Patch(color=c, label=l)
            for c, l in [
                (BLUE, "B0 严格正确"),
                (GOLD, "可重排救回"),
                (GRAY, "前五无严格解"),
            ]
        ],
        ncol=3,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.075),
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.052,
        0.065,
        "新房间有 6 帧可改善，分布在两段。V-held 救回 3 帧、丢失 1 帧，净增只来自一段。",
        size=12,
        weight="bold",
        color=GREEN,
    )
    save(fig, "loss")


def risk(summary):
    risk_rows = table("risk")
    fig = plt.figure(figsize=(13.5, 7.2))
    heading(
        fig,
        "拒绝单解时，哪些严重错误仍会通过？",
        "左图为两批新数据及旧客厅的单解。右图只看客厅新路线的 SIFT 对照，原始 30 帧无解一直计入分母。",
    )
    ax = fig.add_axes([0.175, 0.245, 0.34, 0.49])
    tau = load(E / "tau.json")["tau"]["V-held"]
    cases = [
        ("icl", MAIN, "旧客厅 · X"),
        ("icl", "NetVLAD_V11_X", "旧客厅 · Net + X"),
        ("room17", MAIN, "新房间 · X"),
        ("route17", MAIN, "新路线 · X"),
        ("route17", "AlexNet_V11_SIFT", "新路线 · SIFT"),
    ]
    paired = table("paired")
    counts = []
    for i, (b, t, _) in enumerate(cases):
        singles = [
            r
            for r in paired
            if r["batch"] == b
            and r["tag"] == t
            and r["strategy"] == "B/V-held"
            and r["solved"] == "1"
        ]
        if not singles:
            ax.text(0.72, i, "0 单解", va="center", color=FAINT)
        counts.append(
            tuple(sum(int(r[x]) for r in singles) for x in ("b0_correct", "b0_severe"))
            + (len(singles),)
        )
        # Offset near-coincident marks only vertically, keeping all d values exact.
        columns = []
        for r in sorted(singles, key=lambda r: float(r["score"])):
            if (
                not columns
                or float(r["score"]) - float(columns[-1][0]["score"]) >= 0.024
            ):
                columns.append([])
            columns[-1].append(r)
        for offset, r in [
            (0.28 * (j - (len(grid) - 1) / 2), r)
            for grid in columns
            for j, r in enumerate(grid)
        ]:
            c = RED if int(r["b0_severe"]) else GREEN if int(r["b0_correct"]) else BLUE
            ax.scatter(
                float(r["score"]),
                i + offset,
                marker="X" if c == RED else "o",
                color=c,
                s=90 if c == RED else 58,
                zorder=3,
                edgecolor="white",
                lw=0.65,
            )
    ax.axvline(tau, color=INK, ls="--", lw=1.3)
    ax.axvspan(tau, 1.265, color=RED, alpha=0.07)
    ax.text(tau - 0.012, -0.6, f"τ = {tau:.4f}", ha="right", size=10)
    ax.text(tau + 0.02, -0.6, "拒绝", size=10, color=RED)
    ax.set(
        yticks=range(5),
        yticklabels=[
            v[2] + ("\n%d 对 · %d 普通错 · %d 严重" % (a, n - a - m, m) if n else "")
            for v, (a, m, n) in zip(cases, counts)
        ],
        ylim=(4.55, -0.85),
        xlim=(0.62, 1.265),
        xlabel="V-held 中位距离  d     →   更不相似",
    )
    ax.tick_params(axis="y", labelsize=9.5)
    ax.grid(axis="y", color=GRAY)
    ax.annotate(
        "两点相差 0.000021",
        xy=(1.0911, 1.0),
        xytext=(0.66, 1.55),
        size=9,
        color=RED,
        arrowprops=dict(arrowstyle="->", color=RED, connectionstyle="arc3,rad=.1"),
    )
    ax.set_title("每点一个单解，重叠点沿纵向错开", loc="left", size=12, pad=17)
    ax.legend(
        handles=[
            Line2D([], [], color=c, ls="", marker=m, label=l, markersize=8)
            for c, m, l in [
                (GREEN, "o", "常规正确"),
                (BLUE, "o", "一般错解"),
                (RED, "X", "严重错解"),
            ]
        ],
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.19),
        frameon=False,
        fontsize=10,
    )
    ax = fig.add_axes([0.60, 0.245, 0.35, 0.49])

    def curve(method):
        return [
            r
            for r in risk_rows
            if r["batch"] == "route17"
            and r["tag"] == "AlexNet_V11_SIFT"
            and r["scope"] == "B"
            and r["method"] == method
            and int(r["returned"])
        ]

    for method, color, style in [
        ("count", BLUE, "--"),
        ("median", GOLD, ":"),
        ("V-held", GREEN, "-"),
    ]:
        values = curve(method)
        ax.plot(
            [float(r["return_rate"]) for r in values],
            [float(r["risk"]) for r in values],
            ls=style,
            color=color,
            marker="o",
            ms=4,
            lw=2,
            label={"median": "重投影中位", "count": "内点数"}.get(method, method),
        )
    op = summary["route17", "AlexNet_V11_SIFT", "B/V-held"]
    x, y = float(op["return_rate"]), float(op["risk"])
    ax.scatter([x], [y], edgecolor=GREEN, facecolor="none", s=175, lw=2, zorder=5)
    ax.annotate(
        "冻结点  9/40 返回\n4/9 错，其中 2 个严重",
        xy=(x, y),
        xytext=(0.124, 0.74),
        arrowprops=dict(arrowstyle="->", color=GREEN),
        color=GREEN,
        size=10,
        weight="bold",
    )
    ax.set(
        xlim=(0, 0.265),
        ylim=(-0.035, 1.025),
        xlabel="返回数 / 40",
        ylabel="返回错误数 / 返回数",
    )
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title("相同返回率下，错误风险仍可相同", loc="left", size=12, pad=17)
    ax.grid(color=GRAY, lw=0.7)
    ax.legend(
        ncol=3,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        fontsize=10,
    )
    fig.text(
        0.052,
        0.036,
        "点表示实际可达返回数，连线仅为导读。相同分数整组进退，无返回时风险未定义。新房间主条件没有自然严重单解。",
        size=10,
        color=FAINT,
    )
    save(fig, "risk")


def numeric_case():
    fig = plt.figure(figsize=(13.5, 6.2))
    heading(
        fig,
        "304 个内点，为什么仍可能选错？",
        "已见大厅 2    /    new2_01_h018    /    三个有效解均通过常规门，纹理核验共用 577 个保留窗。",
    )
    packet, labels = batch_data("confirm")
    f = packet["groups"][MAIN]["new2_01_h018"]
    vals = labels["results"][MAIN]["new2_01_h018"]["candidates"]
    rows = [r for r in f["five"] if r["status"] == "SOLVED"]
    panels = [
        ("最终内点 · 越多越优", [r["inliers"] for r in rows], 0),
        ("重投影中位 · px", [r["median_px"] for r in rows], 3),
        ("V-held 距离 · 越小越优", [r["d"] for r in f["A"][0]["scores"]["V-held"]], 4),
        ("真实位置误差 · cm", [100 * vals[r["rank"] - 1]["t"] for r in rows], 2),
    ]
    for col, (name, values, prec) in enumerate(panels):
        ax = fig.add_axes([0.105 + col * 0.225, 0.27, 0.18, 0.45])
        high = max(values)
        for y, v in enumerate(values):
            color = [BLUE, RED, GREEN][y]
            ax.barh(y, v, color=color, height=0.40)
            ax.text(
                v + high * 0.04,
                y,
                f"{v:.{prec}f}",
                va="center",
                fontsize=11,
                color=color,
                weight="bold",
            )
        ax.set(
            ylim=(2.6, -0.6),
            xlim=(0, high * 1.4),
            xticks=[],
            yticks=range(3),
            yticklabels=[r["g"][:4] for r in rows] if col == 0 else [],
        )
        ax.tick_params(length=0, pad=8)
        ax.spines["bottom"].set_visible(False)
        ax.set_title(name, size=11, loc="left", pad=17)
        if col == 3:
            ax.axvline(5, ls="--", lw=1, color=FAINT)
            ax.text(5, 2.78, "5 cm", ha="center", fontsize=10, color=FAINT)
    fig.text(
        0.052,
        0.145,
        "B0 选 g067，误差 10.60 cm。InLoc 迁移版选 g052，误差 0.79 cm。V-held 选 g051，误差 1.88 cm。",
        fontsize=12,
        weight="bold",
    )
    fig.text(
        0.052,
        0.062,
        "四列各用独立横轴并从零起。真实误差只在封存后计算，不能用于选择。",
        color=FAINT,
    )
    save(fig, "anchor")


def route():
    """Plot separate denominators for truth coverage, five-view support and pose counts."""
    from collections import Counter
    from statistics import median

    fig = plt.figure(figsize=(13.5, 6.3))
    heading(
        fig,
        "同为零解，问题出在同一环节吗？",
        "ICL 新路线  /  每段 10 张查询、50 对匹配。左侧为解封后的几何诊断，右侧为实际前五的求解结果。",
    )
    ax = fig.add_axes([0.12, 0.235, 0.375, 0.48])
    right = fig.add_axes([0.59, 0.235, 0.31, 0.48])
    pixel = {
        r["subset"]: r
        for r in table("asset_strata")
        if r["batch"] == "route17" and r["field"] == "segment"
    }
    support = load(E / "scene/forensic_gallery.json")
    bank = batch_data("route17")[0]["groups"][MAIN]
    for i, seg in enumerate(sorted(pixel)):
        q20 = float(pixel[seg]["q20_pixel"])
        best = median(
            max(r["a_surface_match_ratio"] for r in f["ratios"])
            for f in support["records"][seg]
        )
        assert best == support["summary"][seg]["best_of_5_median"]
        for h, x, color in ((-0.15, q20, BLUE), (0.15, best, GREEN)):
            ax.barh(i + h, 100 * x, height=0.255, color=color)
            ax.text(
                100 * x + 1.5,
                i + h,
                f"{x:.2%}",
                color=color,
                ha="left",
                va="center",
                fontsize=10,
                weight="bold",
            )
        counts = Counter(
            r["status"]
            for q, frame in bank.items()
            if q.startswith(seg + "_")
            for r in frame["five"]
        )
        solved = counts["SOLVED"]
        missing = counts["INSUFFICIENT_MATCHES"]
        total = 0
        for num, color in (
            (solved, GREEN),
            (50 - solved - missing, GOLD),
            (missing, GRAY),
        ):
            if num:
                right.barh(i, num, left=total, height=0.59, color=color)
                right.text(
                    total + num / 2,
                    i,
                    str(num),
                    color="white" if color == GREEN else INK,
                    weight="bold",
                    va="center",
                    ha="center",
                    fontsize=10,
                )
            total += num
        assert total == sum(counts.values()) == 50
        right.text(
            54.5,
            i,
            pixel[seg]["solved"] + "/10",
            ha="center",
            va="center",
            weight="bold",
            color=GREEN if solved else RED,
            clip_on=False,
        )
    for a, x, names, inks in [
        (ax, 120, ["真值视角 Q20", "前五最佳共视"], [BLUE, GREEN]),
        (right, 50, ["求解成功", "几何未过", "匹配不足"], [GREEN, GOLD, GRAY]),
    ]:
        a.set_xlim(0, x)
        a.set_ylim(3.57, -0.57)
        a.set_yticks(range(4), sorted(pixel) if a is ax else [""] * 4)
        a.tick_params(length=0, pad=7)
        a.spines["left"].set_visible(False)
        a.legend(
            handles=[Patch(color=c, label=t) for t, c in zip(names, inks)],
            loc="lower left",
            bbox_to_anchor=(-0.035, 1.025),
            frameon=False,
            ncol=len(names),
            fontsize=10,
            columnspacing=1.15,
        )
    ax.set_xticks(range(0, 101, 20))
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    right.text(
        54.5,
        -0.79,
        "有解帧",
        va="bottom",
        ha="center",
        color=FAINT,
        size=10,
        clip_on=False,
    )
    fig.text(
        0.052,
        0.096,
        "new1 的网格覆盖较高，但前五最佳参考的共视中位数只有 25.65%。new3 的共视达到 71.65%，仍没有一个位姿通过。",
        weight="bold",
        color=INK,
        fontsize=11,
    )
    fig.text(
        0.052,
        0.037,
        "Q20 按 W 有效像素合计。共视按 20 px 采样，对照参考光轴深度，差值 ≤5 cm。逐帧取前五最大值，再取段中位数。",
        size=10,
        color=FAINT,
    )
    save(fig, "route")


if __name__ == "__main__":
    index = {
        (r["batch"], r["tag"], r["strategy"]): r
        for r in table("summary")
        if r["subset"] == "all"
    }
    loss(index)
    risk(index)
    numeric_case()
    route()
