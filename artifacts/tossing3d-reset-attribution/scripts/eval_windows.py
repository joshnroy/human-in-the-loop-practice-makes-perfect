"""Evaluation-sweep time windows from episode_traces.jsonl, and a check of them.

`windows(run_dir, margin)` returns [(start, end)] per checkpoint: from `margin` seconds
before its first trace step to 1 s after its last. Run as a script on a belief-space run
to measure how close the nearest practice dispatch comes to any window, and how close the
first eval skill event comes to its window's first trace.
"""

import json
import sys

from geometry import ts


def windows(run_dir, margin=15.0):
    span = {}
    for line in open(f"{run_dir}/episode_traces.jsonl"):
        d = json.loads(line)
        t = ts(d["timestamp"])
        lo, hi = span.get(d["checkpoint"], (t, t))
        span[d["checkpoint"]] = (min(lo, t), max(hi, t))
    return sorted((lo - margin, hi) for lo, hi in span.values())


def main(run_dir):
    w = windows(run_dir, margin=0.0)
    disp = []
    for line in open(f"{run_dir}/pomdp_decisions.jsonl"):
        if line.startswith('{"event": "dispatch"'):
            disp.append(ts(json.loads(line)["timestamp"]))
    gaps_before = []
    gaps_after = []
    for lo, hi in w:
        before = [lo - t for t in disp if t < lo]
        after = [t - hi for t in disp if t > hi]
        inside = [t for t in disp if lo <= t <= hi]
        assert not inside, (lo, hi, inside[:3])
        if before:
            gaps_before.append(min(before))
        if after:
            gaps_after.append(min(after))
    print("practice dispatch -> next eval first trace, min gap s:", round(min(gaps_before), 1))
    print("eval last trace -> next practice dispatch, min gap s:", round(min(gaps_after), 1))
    # first skill event of each window vs window's first trace
    skills = []
    for line in open(f"{run_dir}/tossing3d_state_log.jsonl"):
        if line.startswith('{"kind": "skill"'):
            skills.append(ts(json.loads(line)["timestamp"]))
    lead = []
    for lo, hi in w:
        prior = [lo - t for t in skills if lo - 60 < t <= lo]
        if prior:
            lead.append(max(prior))
    print("eval first skill event precedes first trace by up to s:", round(max(lead), 1))


if __name__ == "__main__":
    main(sys.argv[1])
