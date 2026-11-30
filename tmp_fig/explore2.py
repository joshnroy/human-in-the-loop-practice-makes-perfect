import collections
import json
import statistics
import sys

D = sys.argv[1]
S = [json.loads(l) for l in open(D + "/sampler_draws.jsonl")]
print("n", len(S), "skills", collections.Counter(r["skill"] for r in S))
print("success", sum(r["success"] for r in S))
print("consult", collections.Counter(r["consultation"] for r in S))
print("per cycle consult", sorted(collections.Counter((r["cycle"], r["consultation"]) for r in S).items()))
print("per cycle succ", sorted(collections.Counter((r["cycle"], r["success"]) for r in S).items()))
st = [r["params"][0] for r in S]
print("standoff min/max", min(st), max(st), "median", statistics.median(st))
pos = [r["params"][0] for r in S if r["success"]]
print("scored standoffs", sorted(round(x, 3) for x in pos), statistics.median(pos))
print("positive standoffs count", sum(x > 0 for x in st))
R = [json.loads(l) for l in open(D + "/pomdp_decisions.jsonl")]
out = [r for r in R if r["event"] == "outcome" and r["skill"] == "MoveToTossLocationAndToss"]
print("outcome toss", len(out), sum(bool(r["success"]) for r in out), collections.Counter(r["random_exploration"] for r in out))
print("keys", S[0].keys())
