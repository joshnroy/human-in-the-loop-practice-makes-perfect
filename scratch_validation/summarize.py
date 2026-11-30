import collections
import json
import sys
from pathlib import Path

rows = []
for p in sorted((Path(__file__).parent / "results").glob("*.jsonl")):
    rows += [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
verbose = "-v" in sys.argv
g = collections.defaultdict(list)
for r in rows:
    g[(r["skill"], r["cond"], r["arm"])].append(r)
for (skill, cond, arm), rs in sorted(g.items()):
    ran = [r for r in rs if "prefix_failed" not in r]
    ok = sum(r["success"] for r in ran)
    errs = collections.Counter((r.get("error") or "")[:110] for r in ran if not r["success"])
    err_ok = sum(1 for r in ran if r["success"] and r.get("error"))
    steps = sorted(r["steps"] for r in ran)
    med = steps[len(steps) // 2] if steps else None
    side = sum(1 for r in ran if r.get("side") and skill not in ("SweepShelf", "PickWiper"))
    print(f"{skill:18} {cond:36} {arm:9} {ok}/{len(ran)}  prefix_fail={len(rs) - len(ran)}  "
          f"steps med={med} [{steps[0] if steps else '-'}..{steps[-1] if steps else '-'}]"
          f"  ok_but_err={err_ok} side={side}")
    if verbose:
        for e, n in errs.items():
            print(f"      {n}x {e}")
        for r in rs:
            if "prefix_failed" in r:
                print(f"      prefix(s{r['seed']}): {r['prefix_failed'][:110]}")
