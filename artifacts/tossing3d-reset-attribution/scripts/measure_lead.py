"""How far before its first trace step is an evaluation sweep's first skill logged?

Labels state-log skill events as practice when a practice `dispatch` of the same skill
lies within 2 s (belief-space runs only), and reports, per sweep, the earliest eval
skill relative to the first trace, plus the latest practice skill before the sweep.
"""

import bisect
import json
import sys

from eval_windows import windows
from geometry import ts

run = sys.argv[1]
disp = []
for line in open(f"{run}/pomdp_decisions.jsonl"):
    if line.startswith('{"event": "dispatch"'):
        d = json.loads(line)
        if not d["skill"].startswith("ask_for_reset"):
            disp.append(ts(d["timestamp"]))
disp.sort()
skills = []
for line in open(f"{run}/tossing3d_state_log.jsonl"):
    if line.startswith('{"kind": "skill"'):
        d = json.loads(line)
        t = ts(d["timestamp"])
        i = bisect.bisect_left(disp, t - 2)
        practice = i < len(disp) and abs(disp[i] - t) < 2
        skills.append((t, practice, d["name"]))
w = windows(run, margin=0.0)
print("practice skill events:", sum(p for _, p, _ in skills), "dispatches:", len(disp))
leads, gaps = [], []
for lo, hi in w[1:]:
    ev = [lo - t for t, p, _ in skills if not p and lo - 60 < t <= hi]
    pr = [lo - t for t, p, _ in skills if p and t < lo]
    leads.append(max(ev))
    gaps.append(min(pr))
print("eval first skill precedes first trace by max", round(max(leads), 2), "s")
print("last practice skill precedes first trace by min", round(min(gaps), 2), "s")
