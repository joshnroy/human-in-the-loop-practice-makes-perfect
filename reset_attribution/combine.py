"""Join step-event attribution with recording geometry; print the table, draw the figure.

Usage: python combine.py <attribution.json> <geometry.json> <figure.png> <table.json>
"""

import collections
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

THETA = 0.08  # m, cube centre to the box's outer edge; see calibration in the report
COLORS = {"EES": "#009E73", "determinized": "#0072B2", "expectimax d6": "#E69F00",
          "expectimax d7": "#D55E00"}
ARMS = ["EES", "determinized", "expectimax d6", "expectimax d7"]


def geom_key(path):
    parts = path.split("/")
    run = "r2" if parts[-5].endswith("-r2") else "old"
    return f"{run}|{parts[-4]}"


def main():
    att = json.load(open(sys.argv[1]))
    geo_raw = json.load(open(sys.argv[2]))
    geo = {geom_key(p): [r for r in d["rows"] if r["kind"] == "reset_cubes"]
           for p, d in geo_raw.items()}
    table = []
    for key, r in att.items():
        run, arm = key.split("|")
        if run == "aborted":
            continue
        resets = r["resets"]
        g = geo.get(key)
        aligned = g is not None and len(g) == len(resets)
        n = len(resets)
        row = {
            "run": run, "arm": r["arm"], "p": r["p"], "n": n,
            "d1": sum(x["d1"] for x in resets),
            "d1_same_session": sum(x["d1_same_session"] for x in resets),
            "d2_strict": sum(x["d2_strict"] for x in resets),
            "d2_last_robot": sum(x["d2_last_robot"] for x in resets),
            "episodes": sum(x["first_in_streak"] for x in resets),
            "episodes_d1": sum(x["d1"] for x in resets if x["first_in_streak"]),
            "geom_aligned": aligned, "geom_n": len(g) if g is not None else None,
            "wiper": len(r["wipers"]),
            "returns": r["returns"],
        }
        if aligned:
            near = [bool(x["in_box"]) and min(x["in_box"].values()) < THETA for x in g]
            any_in_box = [bool(x["in_box"]) for x in g]
            row["d3"] = sum(near)
            row["any_cube_in_box"] = sum(any_in_box)
            row["d1_and_d3"] = sum(a["d1"] and b for a, b in zip(resets, near))
            row["d1_not_d3"] = sum(a["d1"] and not b for a, b in zip(resets, near))
            row["d3_not_d1"] = sum(b and not a["d1"] for a, b in zip(resets, near))
            row["d3_not_d1_noreturn"] = sum(
                b and not a["d1"] and a["returns_tried_in_window"] == 0
                for a, b in zip(resets, near))
        row["wiper_prev"] = dict(collections.Counter(
            (w["prev_wiper"][0] + ": " + (w["prev_wiper"][1] or "ok")[:60]) if w["prev_wiper"]
            else "none" for w in r["wipers"]))
        table.append(row)
    order = {a: i for i, a in enumerate(ARMS)}
    table.sort(key=lambda t: (t["run"] != "old", order[t["arm"]], -t["p"]))
    json.dump(table, open(sys.argv[4], "w"), indent=1)

    hdr = ("run", "arm", "p", "D1 attributed", "other", "D1 same-session", "D2 strict",
           "D3 geometric", "episodes D1", "returns ok/attempted")
    print(" | ".join(hdr))
    for t in table:
        n = t["n"]
        print(" | ".join(str(x) for x in (
            t["run"], t["arm"], t["p"], f"{t['d1']}/{n}", f"{n - t['d1']}/{n}",
            f"{t['d1_same_session']}/{n}", f"{t['d2_strict']}/{n}",
            f"{t.get('d3', '-')}/{t.get('geom_n', '-')}",
            f"{t['episodes_d1']}/{t['episodes']}",
            f"{t['returns'].get('ok', 0)}/{t['returns'].get('attempt', 0)}")))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=False)
    for ax, run, title in zip(axes, ["old", "r2"],
                              ["first stage-5 run (f4df04da5, old controllers)",
                               "r2 on 1b2eda3f8 (still running; snapshot 2026-10-15 09:45)"]):
        rows = [t for t in table if t["run"] == run]
        xs, labels = [], []
        for i, t in enumerate(rows):
            x = i
            c = COLORS[t["arm"]]
            ax.bar(x, t["d1"], color=c, edgecolor=c)
            ax.bar(x, t["n"] - t["d1"], bottom=t["d1"], color="white", edgecolor=c, hatch="//",
                   linewidth=1.2)
            if t.get("d3") is not None and t["n"]:
                ax.plot([x - 0.4, x + 0.4], [t["d3"], t["d3"]], color="black", lw=1.6,
                        ls=(0, (1, 1)))
            ax.text(x, t["n"] * 1.04 + 0.3, f"D1 {t['d1']}/{t['n']}\nD3 {t.get('d3', '-')}"
                    f"/{t['n']}", ha="center", va="bottom", fontsize=8)
            xs.append(x)
            short = {"determinized": "determ.", "expectimax d6": "d6", "expectimax d7": "d7"}
            labels.append(f"{short.get(t['arm'], t['arm'])}\np={t['p']}")
        ax.set_yscale("symlog", linthresh=10)
        ax.set_ylim(0, 600)
        ax.set_xticks(xs, labels, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("reset_cubes calls")
        ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor="grey", edgecolor="grey",
                     label="after an unreachable box pick (D1)"),
               Patch(facecolor="white", edgecolor="grey", hatch="//", label="other"),
               plt.Line2D([], [], color="black", lw=1.6, ls=(0, (1, 1)),
                          label="D3: a cube within 8 cm of the box edge (recording)")]
    axes[1].legend(handles=handles, loc="upper right", fontsize=9, frameon=False)
    fig.suptitle("SweepOffShelf3D, seed 0: reset_cubes calls attributed to an unreachable "
                 "ReturnCubeToShelfFromBox pick\n(label: attributed/total; colour = method; "
                 "y axis symlog)", fontsize=11)
    fig.tight_layout()
    fig.savefig(sys.argv[3], dpi=150)


if __name__ == "__main__":
    main()
