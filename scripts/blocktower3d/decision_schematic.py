"""Schematic of the reset decision: robot rebuild vs human_build_height_n.

Illustrative numbers only -- no quantity here was measured. Robot stacking competence
p_h falls with height; a robot rebuild to n costs sum_{h<n} (t_pick + t_stack) / p_h.
A human request costs c_n / kappa_n in expectation (retry until it succeeds).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(sys.argv[1])
H = np.arange(1, 8)
T_SKILL = 2 * 8.0  # pick + stack, seconds
p = 0.97 - 0.09 * (H - 1)  # p_h for the stack that makes a tower of height h
robot = np.array([sum(T_SKILL / p[: n - 1]) if n > 1 else T_SKILL / 2 for n in H])
profiles = {
    "child (c = 15 s)": (15.0, np.where(H <= 3, 0.95, np.clip(0.95 - 0.28 * (H - 3), 0.05, 1))),
    "engineer (c = 90 s)": (90.0, np.full(H.shape, 0.98)),
}
colors = {"child (c = 15 s)": "#CC79A7", "engineer (c = 90 s)": "#E69F00"}

fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.2, 1]})
a.plot(H, robot, color="#333333", lw=2.4, marker="o", label="robot rebuilds itself")
for name, (c, kappa) in profiles.items():
    a.plot(H, c / kappa, color=colors[name], lw=2.4, marker="s", label=f"human_build_height_n, {name}")
a.set_yscale("log")
a.set_xlabel("tower height n to restore")
a.set_ylabel("expected reset cost (s, log)")
a.set_title("Expected cost of restoring a tower of height n")
a.legend(frameon=False, fontsize=9, loc="upper left")
a.grid(alpha=0.25)

# Decision grid: for each human, which reset is cheaper at each height.
names = list(profiles)
b.set_xlim(0.5, 7.5); b.set_ylim(-0.5, len(names) - 0.5)
for row, name in enumerate(names):
    c, kappa = profiles[name]
    for i, n in enumerate(H):
        ask = c / kappa[i] < robot[i]
        b.add_patch(plt.Rectangle((n - 0.46, row - 0.4), 0.92, 0.8,
                                  color=colors[name] if ask else "#DDDDDD"))
        b.text(n, row, "ask" if ask else "robot", ha="center", va="center", fontsize=10,
               color="white" if ask else "#333333", weight="bold" if ask else "normal")
b.set_yticks(range(len(names)), [n.split(" (")[0] for n in names])
b.set_xticks(H)
b.set_xlabel("tower height n to restore")
b.set_title("Cheaper reset, per human")
for side in ("top", "right", "left"):
    b.spines[side].set_visible(False)
fig.suptitle("BlockTower3D: robot reset vs ask human (schematic; illustrative numbers, nothing measured)", fontsize=11)
fig.text(0.01, 0.01, "Ignores the practice value of a robot rebuild (it runs StackAt_1…StackAt_{n−1}); "
         "the planner trades that against the cost difference, which moves the boundary right.",
         fontsize=8.5, color="#555555")
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
fig.savefig(OUT / "blocktower3d_decision_schematic.png", dpi=150)
