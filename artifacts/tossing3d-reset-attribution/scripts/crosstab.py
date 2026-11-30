"""Cross-tabulate POMDP resets: PickPlannable atom x failing pick preconditions x D4."""

import collections
import json
import sys

res = json.load(open(sys.argv[1]))
groups = collections.defaultdict(list)
for label, r in res.items():
    if r["kind"] != "pomdp":
        continue
    groups[label.rsplit("/", 1)[0]].extend(r["resets"])
for g, rs in groups.items():
    print(f"\n=== {g}: {len(rs)} resets")
    c = collections.Counter(
        ("PP" if r["pp"] else "noPP", "+".join(f for f in r["pick_pre_failing"] if f != "PickPlannable") or "-",
         r["d4"], "start" if r["cycle_start"] else "mid")
        for r in rs)
    for k, v in sorted(c.items(), key=lambda kv: -kv[1]):
        print(f"  {v:4d}  {k}")
    agree = collections.Counter(
        (r["cube_side_atom"], r["geom"]["across_barrier"]) for r in rs)
    print("  CubeAtSide atom vs geometric across-barrier:", dict(agree))
    print("  failed picks since move > 0:", sum(1 for r in rs if r["failed_picks_since_move"]),
          " prev robot outcome:", collections.Counter(tuple(r["prev_robot"]) if r["prev_robot"] else None for r in rs).most_common(4))
    print("  bin destination:", collections.Counter(r["bin_dest"] for r in rs))
