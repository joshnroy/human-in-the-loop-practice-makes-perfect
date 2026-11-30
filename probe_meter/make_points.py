"""Fixed-seed Latin hypercubes, 20 settings per variant; one JSON spec per line."""

import json

from scipy.stats import qmc

OUT = "/home/josh/Documents/repos/research/human-in-the-loop-practice-makes-perfect/.claude/worktrees/agent-a99de361fe90a540d/probe_meter/out"
N = 20
lines = []
a = qmc.scale(qmc.LatinHypercube(d=4, seed=20261103).random(N), [82, 0.005, 0.5, 0], [88, 0.05, 8.5, 2])
b = qmc.scale(qmc.LatinHypercube(d=3, seed=20261104).random(N), [86, 0, 5], [98, 3, 60])
e = qmc.scale(qmc.LatinHypercube(d=3, seed=20261105).random(N), [83, 0, 0], [92, 0.1, 60])
for spout in (False, True):
    tag = "s" if spout else ""
    for i, (t, amp, taps, dr) in enumerate(a):
        lines.append(dict(variant="A", spout=spout, tilt=round(t, 2), amp=round(amp, 4), taps=int(taps),
                          direction="axial" if dr >= 1 else "side", label=f"A{tag}_{i:02d}", out=f"{OUT}/A{tag}_{i:02d}.json"))
    for i, (pk, h, sp) in enumerate(b):
        lines.append(dict(variant="B", spout=spout, peak=round(pk, 2), hold=round(h, 2), speed=round(sp, 1),
                          label=f"B{tag}_{i:02d}", out=f"{OUT}/B{tag}_{i:02d}.json"))
for i, (t, amp, dur) in enumerate(e):
    lines.append(dict(variant="E", spout=False, tilt=round(t, 2), amp=round(amp, 4), dur=round(dur, 1), seed=i,
                      arrange=True, mu_lo=0.08, mu_hi=0.14, label=f"E_{i:02d}", out=f"{OUT}/E_{i:02d}.json"))
# Interleave so every variant makes progress together.
order = sorted(range(len(lines)), key=lambda k: (int(lines[k]["label"][-2:]), lines[k]["label"]))
for k in order:
    print(json.dumps(lines[k]))
