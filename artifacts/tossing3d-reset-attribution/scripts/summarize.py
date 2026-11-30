"""Per-run and per-arm attribution table (x/y) and the stacked-bar figure.

Usage: python summarize.py attribution.json table.json figure.png
"""

import collections
import json
import sys

DOCUMENTED = {"tipped bin", "beside barrier", "in bin near wall", "between bin and room wall"}

ARMS = {  # label prefix -> (display, colour, era)
    "exp22c/ModelB-lam3e-6": ("ours, Model B, λ=3e-6", "#0072B2", "EXP-22c"),
    "exp22c/ModelB-lam3e-4": ("ours, Model B, λ=3e-4", "#00446B", "EXP-22c"),
    "exp22c/ModelA-lam3e-6": ("ours, Model A, λ=3e-6", "#56B4E9", "EXP-22c"),
    "exp22c/EES-gpoff": ("EES, goal pursuit off", "#009E73", "EXP-22c"),
    "exp22c/EES-gpon": ("EES, goal pursuit on", "#00694C", "EXP-22c"),
    "current/EES-scorer": ("EES, coded scorer", "#009E73", "current"),
    "current/EES-sampler": ("EES, coded sampler", "#00694C", "current"),
    "current/astar-scorer": ("ours, det. A*, coded scorer", "#CC79A7", "current"),
    "current/astar-sampler": ("ours, det. A*, coded sampler", "#8E4F78", "current"),
}


def classify(r, kind):
    """Return dict of booleans/labels for one reset."""
    g = r["geom"]
    out = {"d1": bool(r.get("failed_picks_since_move")),
           "d2": bool(r.get("prev_robot") and r["prev_robot"][0] == "PickCube"
                      and r["prev_robot"][1] is False),
           "d4": r["d4"] in DOCUMENTED}
    if kind == "pomdp":
        out["d3"] = not r["pp"]
        out["gate"] = out["d3"] and "CubeAtSide" in r["pick_pre_failing"]
        out["dry"] = out["d3"] and not out["gate"]
        out["sole"] = r["pick_pre_failing"] == ["PickPlannable"]
        out["d3_known"] = True
        out["inferred"] = False
    else:
        # EES logs no atoms. The across-barrier gate is a pure function of the pose
        # (PickPlannableGate.cube_across_barrier) and is computed exactly. A same-side
        # reset with the bin upright and the cube on a face leaves PickPlannable as the
        # only PickCube precondition that can be false, so EES (which never resets when
        # a pick applies) is inferred to have seen it false. Anything else: unknown.
        if g is None:
            out.update(d3=False, gate=False, dry=False, sole=False, d3_known=False, inferred=False)
        elif g["across_barrier"]:
            out.update(d3=True, gate=True, dry=False, sole=False, d3_known=True, inferred=False)
        elif g["bin_up"] >= 0.9 and g["cube_face_down"] > 0.95:
            out.update(d3=True, gate=False, dry=True, sole=True, d3_known=True, inferred=True)
        else:
            out.update(d3=False, gate=False, dry=False, sole=False, d3_known=False, inferred=False)
    out["masked"] = out["d3"] and not out["d1"]
    return out


def main(attr_path, table_path, fig_path):
    res = json.load(open(attr_path))
    rows = []
    for label, r in res.items():
        arm, seed = label.rsplit("/", 1)
        cl = [classify(x, r["kind"]) for x in r["resets"]]
        n = r["recorded_interventions"]
        row = {"arm": arm, "seed": int(seed), "kind": r["kind"], "recorded": n,
               "analysed": len(cl)}
        for k in ("d1", "d2", "d3", "gate", "dry", "sole", "d4", "masked", "inferred"):
            row[k] = sum(c[k] for c in cl)
        row["d3_unknown"] = sum(not c["d3_known"] for c in cl)
        row["d4_classes"] = dict(collections.Counter(x["d4"] for x in r["resets"]))
        row["dry_by_geometry"] = dict(collections.Counter(
            x["d4"] for x, c in zip(r["resets"], cl) if c["dry"]))
        rows.append(row)
    json.dump(rows, open(table_path, "w"), indent=1)

    # print table
    agg = collections.OrderedDict()
    for arm in ARMS:
        rs = sorted((r for r in rows if r["arm"] == arm), key=lambda r: r["seed"])
        if rs:
            agg[arm] = rs
    hdr = ("arm", "seed", "resets", "analysed", "D1 failed pick", "D2 right after", "D3 PP false",
           " gate", " dry-run", "D3 sole", "D4 geom", "D3 unknown")
    print(" | ".join(hdr))
    for arm, rs in agg.items():
        tot = {k: sum(r[k] for r in rs) for k in rs[0] if isinstance(rs[0][k], int)}
        for r in rs + [dict(tot, seed="all")]:
            a = r["analysed"]
            print(" | ".join([ARMS[arm][0], str(r["seed"]), str(r["recorded"]), f"{a}/{r['recorded']}",
                              f"{r['d1']}/{a}", f"{r['d2']}/{a}", f"{r['d3']}/{a}", f"{r['gate']}/{a}",
                              f"{r['dry']}/{a}", f"{r['sole']}/{a}", f"{r['d4']}/{a}", f"{r['d3_unknown']}/{a}"]))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(13, 9.5), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.3]})
    names = list(agg)
    for i, arm in enumerate(names):
        rs = agg[arm]
        disp, col, era = ARMS[arm]
        n = sum(r["recorded"] for r in rs)
        dry = sum(r["dry"] - r["inferred"] for r in rs)
        inf = sum(r["inferred"] for r in rs)
        gate = sum(r["gate"] for r in rs)
        unk = sum(r["d3_unknown"] for r in rs)
        undet = n - sum(r["analysed"] for r in rs)
        other = n - dry - inf - gate - unk - undet
        bottom = 0
        for val, kw in [
            (dry, dict(color=col)),
            (inf, dict(color=col, alpha=0.55, hatch="..", edgecolor="white")),
            (gate, dict(color=col, alpha=0.35, hatch="//", edgecolor=col)),
            (other, dict(color="#dddddd", edgecolor="#999999")),
            (unk, dict(color="white", hatch="xx", edgecolor="#bbbbbb")),
            (undet, dict(color="white", hatch="--", edgecolor="#bbbbbb")),
        ]:
            if val:
                ax.bar(i, val, bottom=bottom, width=0.7, linewidth=0.6, **kw)
            bottom += val
        att = dry + inf + gate
        ax.text(i, n + 12, f"PP false\n{att}/{n}\ndry-run\n{dry + inf}/{n}", ha="center",
                va="bottom", fontsize=8)
        for j, r in enumerate(rs):
            x = i - 0.15 + 0.15 * j
            ax2.plot(x, r["d3"] / r["recorded"], "o", color=col, ms=6)
            ax2.plot(x, (r["dry"]) / r["recorded"], "o", mfc="white", mec=col, ms=6)
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_ylabel("fraction of the run's\nhuman resets")
    ax2.axvline(4.5, color="#999999", lw=0.8, ls=":")
    ax2.plot([], [], "o", color="#555555", label="PP false (any reason), one dot per seed")
    ax2.plot([], [], "o", mfc="white", mec="#555555", label="PP false by dry run (same side), one dot per seed")
    ax2.legend(fontsize=7.5, loc="center right")
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels([f"{ARMS[a][0]}\n[{ARMS[a][2]}]" for a in names], rotation=30, ha="right",
                       fontsize=8)
    ax.set_ylabel("human resets, summed over 3 seeds")
    ax.set_ylim(0, max(sum(r["recorded"] for r in agg[a]) for a in names) * 1.75)
    ax.axvline(4.5, color="#999999", lw=0.8, ls=":")
    ax.text(2.0, ax.get_ylim()[1] * 0.97, "EXP-22c (767323315, PickPlannable era, kg f0d554b)",
            ha="center", va="top", fontsize=9)
    ax.text(6.5, ax.get_ylim()[1] * 0.97, "current code (f6eb0e3d4, coded sampler, kg 64ce45c)",
            ha="center", va="top", fontsize=9)
    ax.set_title("Tossing3D (barrier layout): human resets by whether PickPlannable was false "
                 "for the cube at the reset", fontsize=11)
    legend = [
        Patch(color="#555555", label="PP false, same side: controller dry run found no plan (logged atom)"),
        Patch(facecolor="#555555", alpha=0.55, hatch="..", edgecolor="white",
              label="PP false, same side: inferred for EES (no atoms logged)"),
        Patch(facecolor="#555555", alpha=0.35, hatch="//", edgecolor="#555555",
              label="PP false: cube across the barrier (gate; no dry run made)"),
        Patch(facecolor="#dddddd", edgecolor="#999999", label="PP true: reset for another reason"),
        Patch(facecolor="white", hatch="xx", edgecolor="#bbbbbb", label="EES: PP not determinable"),
        Patch(facecolor="white", hatch="--", edgecolor="#bbbbbb",
              label="EES EXP-22c: reset not recovered from the state log"),
    ]
    ax.legend(handles=legend, fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 0.92))
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    print("wrote", fig_path)


if __name__ == "__main__":
    main(*sys.argv[1:4])
