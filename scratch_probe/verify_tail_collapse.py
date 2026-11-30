"""Verify the predecessor's measured crash-cause claims from its own logs."""

import json
from collections import defaultdict

V = (
    "/home/josh/Documents/repos/research/human-in-the-loop-practice-makes-perfect"
    "/.claude/worktrees/agent-a07835c4bdb697ad1/results/robot-side-feasible-verification-20260922"
)

traces = [json.loads(line) for line in open(V + "/episode_traces.jsonl")]
cps = sorted({t["checkpoint"] for t in traces})
print("checkpoints:", cps)
solved: dict = defaultdict(dict)
for t in traces:
    prev = solved[t["checkpoint"]].get(t["task_index"], False)
    solved[t["checkpoint"]][t["task_index"]] = prev or t["solved"]
for c in cps:
    print(c, f"{sum(solved[c].values())}/{len(solved[c])}")
for c in cps[-2:]:
    print("== checkpoint", c)
    for t in traces:
        if t["checkpoint"] != c:
            continue
        if "MoveToToss" in str(t.get("action_label", "")):
            p = t["action"][1:]
            ok = solved[c][t["task_index"]]
            print(
                f"  task {t['task_index']} solved={ok} standoff={p[0]:.2f} "
                f"rot={p[1]:.2f} speed={p[2]:.1f} rel={p[3]:.1f}"
            )
