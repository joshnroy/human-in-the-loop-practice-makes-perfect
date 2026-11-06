"""Per-variant plan/refuse table, exact McNemar vs baseline, and the refusal-rate figure."""

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).parent))
from tally import categories  # noqa: E402

plans, out = Path(sys.argv[1]), Path(sys.argv[2])
VARIANTS = ["baseline", "w0.5", "w0.5_shallow"]
LABEL = {
    "baseline": "baseline\n1.0 wide, x 0.98-1.70",
    "w0.5": "narrow\n0.5 wide",
    "w0.5_shallow": "narrow + shallow\n0.5 wide, x 1.08-1.65",
}
rows: dict = {}
for f in plans.glob("ees*_*.json"):
    r = json.loads(f.read_text())
    key = (r["run"], r["seq"])
    rows.setdefault(key, {})[r["variant"]] = r
complete = {k: v for k, v in rows.items() if all(x in v for x in VARIANTS)}


def group(v: dict) -> str:
    err = v["baseline"]["original_error"] or ""
    return "refused" if "No collision-free" in err else "control"


lines = [f"complete states: {len(complete)} (partial: {len(rows) - len(complete)})"]
summary = {}
for g in ("refused", "control"):
    keys = [k for k, v in complete.items() if group(v) == g]
    n = len(keys)
    for var in VARIANTS:
        planned = sum(complete[k][var]["planned"] for k in keys)
        off = sum(bool(complete[k][var]["off_footprint"]) for k in keys)
        food_off = sum(
            any(o != "wiper_0" for o in complete[k][var]["off_footprint"]) for k in keys
        )
        b = sum(complete[k]["baseline"]["planned"] and not complete[k][var]["planned"] for k in keys)
        c = sum(not complete[k]["baseline"]["planned"] and complete[k][var]["planned"] for k in keys)
        p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
        summary[(g, var)] = (planned, n)
        lines.append(
            f"{g:8s} {var:13s} plans {planned}/{n}  food off footprint {food_off}/{n}  "
            f"scraper/food off {off}/{n}  discordant base-only {b} variant-only {c}  "
            f"exact McNemar p={p:.3g}"
        )
    # Replay fidelity: does the baseline replan reproduce the run's own outcome?
    agree = sum(
        complete[k]["baseline"]["planned"] == (g == "control") for k in keys
    )
    lines.append(f"{g:8s} baseline replan agrees with the run's outcome: {agree}/{n}")
for var in VARIANTS:
    total: Counter = Counter()
    for v in complete.values():
        if group(v) == "refused" and not v[var]["planned"] and v[var]["error"]:
            err = v[var]["error"]
            if "No collision-free" in err:
                total += categories(err[err.index("No collision-free") :])
    lines.append(f"tally {var}: {sum(total.values())} {dict(total.most_common())}")
for k, v in sorted(complete.items()):
    lines.append(
        f"{k[0]} seq {k[1]:4d} {group(v):8s} "
        + " ".join(f"{var}={'P' if v[var]['planned'] else 'R'}" for var in VARIANTS)
        + f"  off={v['w0.5']['off_footprint']}  seconds="
        + ",".join(f"{v[var]['seconds']:.0f}" for var in VARIANTS)
    )
text = "\n".join(lines)
(out / "summary.txt").write_text(text)
print(text)

fig, ax = plt.subplots(figsize=(7.5, 4.2))
x = range(len(VARIANTS))
for g, colour, marker, dx in (("refused", "#555555", "o", -0.12), ("control", "#AAAAAA", "s", 0.12)):
    rates, labels = [], []
    for var in VARIANTS:
        planned, n = summary[(g, var)]
        refused = n - planned
        rates.append(refused / n if n else 0)
        labels.append(f"{refused}/{n}")
    xs = [i + dx for i in x]
    ax.plot(xs, rates, marker=marker, color=colour, linestyle="none", markersize=9,
            label=f"{g} set (refused in the run)" if g == "refused" else "control set (planned in the run)")
    for xi, r, lab in zip(xs, rates, labels, strict=True):
        ax.annotate(lab, (xi, r), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
ax.set_xticks(list(x), [LABEL[v] for v in VARIANTS], fontsize=9)
ax.set_ylim(-0.05, 1.15)
ax.set_ylabel("PickFood plans refused")
ax.set_title("RackToServing3D: PickFood replan per counter footprint (EES s0-s2 states)")
ax.legend(loc="center right", fontsize=8)
fig.tight_layout()
fig.savefig(out / "refusal_by_variant.png", dpi=130)
