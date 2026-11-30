import collections
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

BLUE = "#0072B2"
GREEN = "#1a9850"
GRAY = "#9a9a9a"
MARK = {"informed": "o", "epsilon_random": "^", "uninformative": "D"}
LABEL = {
    "informed": "informed (fitted sampler)",
    "epsilon_random": "epsilon-random",
    "uninformative": "uninformative (no mixed fit yet; counted as not-random)",
}


def load(path):
    return [json.loads(l) for l in open(path)]


def practice_panel(ax, draws, floor, floor_label, ncyc):
    by_cycle = collections.defaultdict(list)
    for r in draws:
        by_cycle[r["cycle"]].append(r)
    for c, rs in by_cycle.items():
        rs.sort(key=lambda r: r["elapsed_seconds"])
        n = len(rs)
        for i, r in enumerate(rs):
            x = c + (-0.35 + 0.7 * i / (n - 1) if n > 1 else 0)
            ax.scatter(
                x,
                r["params"][0],
                marker=MARK[r["consultation"]],
                s=46 if ncyc <= 10 else 16,
                facecolor=GREEN if r["success"] else GRAY,
                edgecolor=BLUE if r["consultation"] == "informed" else "black",
                linewidth=0.9 if ncyc <= 10 else 0.5,
                zorder=3,
            )
    ax.axhline(floor, color="black", ls=":", lw=1)
    ax.axhline(2.6, color="black", ls=":", lw=1)
    ax.text(ncyc - 0.5, floor, floor_label, va="bottom", ha="right", fontsize=8, bbox=dict(fc="white", alpha=0.8, lw=0, pad=1))
    ax.text(ncyc - 0.5, 2.6, "draw bound 2.6", va="bottom", ha="right", fontsize=8, bbox=dict(fc="white", alpha=0.8, lw=0, pad=1))
    ax.axhspan(2.15, 2.7, color=BLUE, alpha=0.08, lw=0)
    ax.text(-0.45, 2.17, "deep-bin eval range (standoff >= 2.15)", fontsize=8, color=BLUE, va="bottom", bbox=dict(fc="white", alpha=0.8, lw=0, pad=1))
    ax.set_ylim(floor - (0.32 if ncyc <= 10 else 0.28), 2.7)
    ax.set_ylabel("toss standoff (m)")
    kinds = [k for k in MARK if any(r["consultation"] == k for r in draws)]
    handles = [
        Line2D([], [], marker=MARK[k], ls="", mfc="white",
               mec=BLUE if k == "informed" else "black", label=LABEL[k])
        for k in kinds
    ]
    ns = sum(r["success"] for r in draws)
    handles += [
        Patch(facecolor=GREEN, label=f"scored ({ns}/{len(draws)})"),
        Patch(facecolor=GRAY, label=f"missed ({len(draws) - ns}/{len(draws)})"),
    ]
    ax.legend(handles=handles, fontsize=7.5, loc="lower center", ncol=3, framealpha=0.95)
    counts = collections.Counter(r["consultation"] for r in draws)
    return counts


def main(run_dir, out10, run50, out50):
    draws = load(run_dir + "/sampler_draws.jsonl")
    dec = load(run_dir + "/pomdp_decisions.jsonl")
    prog = load(run_dir + "/progress.jsonl")
    ncyc = 10

    fig, axes = plt.subplots(3, 1, figsize=(11, 11.5), sharex=True,
                             gridspec_kw={"height_ratios": [2.4, 1.3, 1.1]})
    ns = sum(r["success"] for r in draws)
    c = collections.Counter(r["consultation"] for r in draws)
    practice_panel(axes[0], draws, 1.25, "draw bound 1.25", ncyc)
    axes[0].set_title(
        f"Practice tosses: {len(draws)} draws, {ns}/{len(draws)} scored; "
        f"{c['informed']} informed, {c['epsilon_random']} epsilon-random, "
        f"{c['uninformative']} uninformative (cycle 0)", fontsize=10)

    # panel 2
    ax = axes[1]
    disp = collections.defaultdict(collections.Counter)
    stop = set()
    for r in dec:
        if r["event"] == "dispatch":
            disp[r["cycle"]][r["skill"]] += 1
        if r["event"] == "decision" and not isinstance(r["action"], dict) and "STOP" in str(r["action"]):
            stop.add(r["cycle"])
    tsucc = collections.Counter(r["cycle"] for r in draws if r["success"])
    w = 0.2
    for cyc in range(ncyc):
        d = disp[cyc]
        nt = d["MoveToTossLocationAndToss"]
        ax.bar(cyc - 1.5 * w + w / 2, nt, w, facecolor="white", edgecolor=BLUE, lw=1.2)
        ax.bar(cyc - 1.5 * w + w / 2, tsucc[cyc], w, facecolor=GREEN, edgecolor=BLUE, lw=1.2)
        ax.text(cyc - w, nt + 0.3, f"{tsucc[cyc]}/{nt}", ha="center", fontsize=8, color=BLUE,
                fontweight="bold")
        ax.bar(cyc, d["PickCube"], w, facecolor="#555555")
        ax.text(cyc, d["PickCube"] + 0.3, str(d["PickCube"]), ha="center", fontsize=7.5)
        hr = d["ask_for_reset_cube_bin_only"]
        nr = d["non_human_reset_cube_bin_only"]
        ax.bar(cyc + w, nr, w, facecolor="#bbbbbb", edgecolor="black", lw=0.5)
        ax.bar(cyc + w, hr, w, bottom=nr, facecolor="white", edgecolor="black", hatch="////", lw=0.5)
        ax.text(cyc + w, nr + hr + 0.3, str(nr + hr), ha="center", fontsize=7.5)
        total = sum(d.values())
        tag = f"STOP\nafter {total}/20" if cyc in stop else f"no STOP\n{total}/20 used"
        ax.text(cyc, 11.6, tag, ha="center", fontsize=7.5,
                color="#b2182b" if cyc in stop else "black",
                fontweight="bold" if cyc in stop else "normal")
    ax.set_ylim(0, 13.8)
    ax.set_ylabel("actions per cycle")
    ax.set_title("Per-cycle dispatched actions (practice budget 20 per cycle); "
                 "toss label = scored/attempted", fontsize=10)
    ax.legend(handles=[
        Patch(facecolor="white", edgecolor=BLUE, label="toss attempts (green = scored)"),
        Patch(facecolor="#555555", label="PickCube"),
        Patch(facecolor="#bbbbbb", edgecolor="black", label="non-human reset"),
        Patch(facecolor="white", edgecolor="black", hatch="////", label="ask-for-reset (human)"),
    ], fontsize=7.5, loc="upper left", ncol=4, bbox_to_anchor=(0, 0.83))

    # panel 3
    ax = axes[2]
    xs = [p["sweeps_completed"] - 1 - 0.5 for p in prog]
    ys = [p["num_solved"] for p in prog]
    ax.plot(xs, ys, color=BLUE, lw=2.3, marker="o", label="eval solved, seed 0, n=1")
    for x, y, p in zip(xs, ys, prog):
        ax.text(x, y + 0.35, f"{y}/{p['num_total']}", ha="center", fontsize=8, color=BLUE)
    ax.axvline(0.5, color="black", ls="--", lw=1)
    ax.text(0.58, 3.6, "first mixed-label fit\n(cycle 0: 2/9 scored)\n-> informed draws from cycle 1",
            fontsize=7.5, va="top")
    ax.set_ylim(-0.3, 5.8)
    ax.set_ylabel("solved per checkpoint")
    ax.set_title("Eval tasks solved (of 10); checkpoint k plotted after cycle k-1 "
                 "(checkpoint 0 = before practice)", fontsize=10)
    ax.set_xticks(range(ncyc))
    ax.set_xlim(-0.8, ncyc - 0.3)
    ax.set_xlabel("practice cycle")
    ax.legend(fontsize=8, loc="upper center")
    fig.suptitle("Tossing3D graded-region verification run (2026-09-24): practice timeline, "
                 "seed 0, n=1", fontsize=12)
    fig.tight_layout()
    fig.savefig(out10, dpi=140)

    # 50-cycle secondary
    d50 = load(run50 + "/sampler_draws.jsonl")
    fig, ax = plt.subplots(figsize=(14, 5))
    ns = sum(r["success"] for r in d50)
    c = collections.Counter(r["consultation"] for r in d50)
    practice_panel(ax, d50, 1.61, "draw floor 1.61 (from run name; observed min 1.610)", 50)
    ax.set_xlim(-0.8, 49.8)
    ax.set_xlabel("practice cycle")
    ax.set_title(
        "PRE-graded-region run (floor161-50cycle, 2026-09-23), seed 0, n=1: "
        f"{len(d50)} practice tosses, {ns}/{len(d50)} scored; {c['informed']} informed, "
        f"{c['epsilon_random']} epsilon-random, {c['uninformative']} uninformative (cycles 0-2)",
        fontsize=10)
    fig.tight_layout()
    fig.savefig(out50, dpi=130)


main(*sys.argv[1:5])
