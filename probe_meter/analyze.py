"""Tables + figures for the metering probe. usage: analyze.py <figdir>"""

import glob
import json
import os
import sys
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
FIG = sys.argv[1] if len(sys.argv) > 1 else OUT
os.makedirs(FIG, exist_ok=True)
VARIANTS = {
    "A": ("A  tilt-and-tap", ["tilt", "amp", "taps"]),
    "As": ("A+spout  tilt-and-tap, slot lid", ["tilt", "amp", "taps"]),
    "B": ("B  tip-and-return", ["peak", "hold", "speed"]),
    "Bs": ("B+spout  tip-and-return, slot lid", ["peak", "hold", "speed"]),
    "E": ("E  current skill, per-dumpling mu 0.08-0.14 + arrangement", ["tilt", "amp", "dur"]),
}
UNITS = {"tilt": "commanded tilt (deg)", "amp": "amplitude (m)", "taps": "tap count", "peak": "peak tilt (deg)",
         "hold": "hold at peak (s)", "speed": "return speed (deg/s)", "dur": "wiggle duration (s)"}

rows = {}
for v in VARIANTS:
    rs = []
    for f in sorted(glob.glob(f"{OUT}/{v}_[0-9][0-9].json")):
        d = json.load(open(f))
        p = d["pour"]
        rs.append(dict(spec=d["spec"], delivered=p.get("delivered"), retained=p.get("retained"), error=p.get("error"), settled=p.get("settled"),
                       speed_settled=p.get("kinder_speed_settled"), held=p.get("held_after"),
                       rot=d["max_jug_rotation_in_hand_deg"], realised=d["realised"], wall=d["wall"],
                       start=d.get("start_locations"), hash=d["final_qpos_hash"]))
    rows[v] = rs

print("| variant | runs | delivered 0/1/2/3 (error) | count 1 | count 2 | count 3 | not settled | spilled outside pan/jug | grasp lost | max jug rot in hand |")
print("|---|---|---|---|---|---|---|---|---|---|")
summary = {}
for v, rs in rows.items():
    if not rs:
        continue
    n = len(rs)
    ok = [r for r in rs if r["error"] is None]
    h = Counter(r["delivered"] for r in ok)
    succ = {k: sum(1 for r in ok if r["delivered"] == k and r["retained"] == 3 - k and r["settled"]) for k in (1, 2, 3)}
    uns = sum(1 for r in ok if not r["settled"])
    spill = sum(1 for r in ok if r["delivered"] + r["retained"] < 3)
    lost = sum(1 for r in rs if r["held"] != "pitcher")
    summary[v] = (n, h, succ, len(rs) - len(ok))
    print(f"| {VARIANTS[v][0]} | {n} | {h[0]}/{h[1]}/{h[2]}/{h[3]} ({n - len(ok)}) | {succ[1]}/{n} | {succ[2]}/{n} | {succ[3]}/{n} | "
          f"{uns}/{len(ok)} | {spill}/{len(ok)} | {lost}/{n} | {max(r['rot'] for r in rs):.1f} deg |")
    for r in rs:
        s = r["spec"]
        if r["error"]:
            print(f"    ERROR {s['label']}: {r['error']}")

print()
for v, rs in rows.items():
    print(f"## {v}")
    for r in rs:
        s = r["spec"]
        ps = ", ".join(f"{k}={s[k]}" for k in VARIANTS[v][1])
        extra = s.get("direction", "") or ""
        if v == "E":
            extra = "mu=" + ",".join(f"{m:.3f}" for m in s.get("mus", []))
        if v.startswith("A"):
            disp = r["realised"].get("tap_hand_displacement_m") or [0]
            extra += f" tap_hand={1000 * np.mean(disp):.1f}mm"
        print(f"  {s['label']}: {ps} {extra} -> delivered {r['delivered']} settled={r['settled']} "
              f"speed_settled={r['speed_settled']} err={r['error']} rot={r['rot']:.1f} wall={int(r['wall'])}")

req3 = glob.glob(f"{OUT}/E_00_req3.json")
if req3 and rows["E"]:
    a = json.load(open(req3[0]))
    b = [r for r in rows["E"] if r["spec"]["label"] == "E_00"][0]
    print(f"\ncount-independence check E_00 Pour1 vs Pour3: delivered {b['delivered']} vs {a['pour'].get('delivered')}, "
          f"final qpos hash {b['hash']} vs {a['final_qpos_hash']} -> {'identical' if b['hash'] == a['final_qpos_hash'] else 'DIFFERENT'}")

# -------- per-variant figure: delivered vs each parameter
COL = {0: "#999999", 1: "#0072B2", 2: "#009E73", 3: "#D55E00", None: "#000000"}
for v, rs in rows.items():
    if not rs:
        continue
    keys = VARIANTS[v][1]
    fig, axs = plt.subplots(1, len(keys) + 1, figsize=(4.2 * (len(keys) + 1), 3.6))
    rng = np.random.default_rng(0)
    for ax, k in zip(axs, keys):
        for r in rs:
            dlv = r["delivered"] if r["error"] is None else None
            y = (dlv if dlv is not None else -0.6) + rng.uniform(-0.12, 0.12)
            mk = "o" if r["settled"] else "s"
            if r["error"] is not None:
                mk = "x"
            face = COL[dlv] if (r["settled"] or mk == "x") else "none"
            ax.scatter(r["spec"][k], y, marker=mk, s=46, c=face, edgecolors=COL[dlv], linewidths=1.3)
        ax.set_xlabel(UNITS[k])
        ax.set_yticks([-0.6, 0, 1, 2, 3], ["error", "0", "1", "2", "3"])
        ax.set_ylim(-1, 3.5)
        ax.grid(alpha=0.25)
    axs[0].set_ylabel("dumplings delivered to skillet (of 3)")
    n, h, succ, err = summary[v]
    ax = axs[-1]
    ax.bar(range(4), [h[i] for i in range(4)], color=[COL[i] for i in range(4)])
    for i in range(4):
        ax.text(i, h[i] + 0.2, f"{h[i]}/{n}", ha="center")
    ax.set_xticks(range(4), ["0", "1", "2", "3"])
    ax.set_xlabel("dumplings delivered")
    ax.set_ylabel("settings")
    ax.set_title(f"success: 1 -> {succ[1]}/{n}, 2 -> {succ[2]}/{n}, 3 -> {succ[3]}/{n}", fontsize=10)
    fig.suptitle(f"Kitchen Pouring3D metering probe - {VARIANTS[v][0]}  (n={n} LHS settings, 1 run each; "
                 "hollow = not settled by position, x = error)", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{FIG}/variant_{v}.png", dpi=110)
    plt.close(fig)

# -------- comparison figure
vs = [v for v in rows if rows[v]]
fig, ax = plt.subplots(figsize=(10, 3.8))
seen_err = False
for j, v in enumerate(vs):
    n, h, succ, err = summary[v]
    left = 0
    for i in (0, 1, 2, 3):
        ax.barh(j, h[i], left=left, color=COL[i], label=f"{i} delivered" if j == 0 else None)
        if h[i]:
            ax.text(left + h[i] / 2, j, f"{h[i]}", ha="center", va="center", color="white", fontsize=9)
        left += h[i]
    if err:
        ax.barh(j, err, left=left, color="#000000", label="error (arm tracking)" if not seen_err else None)
        seen_err = True
    ax.text(n + 0.3, j, f"n={n}", va="center", fontsize=9)
ax.set_yticks(range(len(vs)), [VARIANTS[v][0] for v in vs], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("settings (pieces-delivered histogram)")
ax.set_title("Kitchen Pouring3D: dumplings delivered per pour, by pour variant", fontsize=10)
ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.07, 0.5))
fig.tight_layout()
fig.savefig(f"{FIG}/comparison.png", dpi=110)

# -------- one fixed setting (E_12) across fresh friction/arrangement worlds
er = sorted(glob.glob(f"{OUT}/ER_1[0-9][0-9].json"))
if er:
    ds = [json.load(open(f)) for f in er]
    base = [r for r in rows["E"] if r["spec"]["label"] == "E_12"]
    vals = [d["pour"]["delivered"] for d in ds] + [b["delivered"] for b in base]
    h = Counter(vals)
    n = len(vals)
    print(f"\nE_12 setting over {n} worlds (seed 12 + {len(ds)} fresh): delivered histogram "
          + ", ".join(f"{k}: {h[k]}/{n}" for k in range(4)))
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.bar(range(4), [h[i] for i in range(4)], color=[COL[i] for i in range(4)])
    for i in range(4):
        ax.text(i, h[i] + 0.1, f"{h[i]}/{n}", ha="center")
    ax.set_xticks(range(4), ["0", "1", "2", "3"])
    ax.set_xlabel("dumplings delivered")
    ax.set_ylabel("worlds")
    s = base[0]["spec"]
    ax.set_title(f"Kitchen Pouring3D, variant E: one fixed command\n(tilt {s['tilt']}, amp {s['amp']}, dur {s['dur']}) "
                 f"over {n} friction/arrangement draws", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{FIG}/variant_E_fixed_setting_worlds.png", dpi=110)
