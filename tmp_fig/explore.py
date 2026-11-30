import collections
import json
import sys

D = sys.argv[1]
R = [json.loads(l) for l in open(D + "/pomdp_decisions.jsonl")]
print(collections.Counter((r["cycle"], r["skill"]) for r in R if r["event"] == "dispatch"))
acts = collections.Counter()
for r in R:
    if r["event"] == "decision":
        a = r["action"]
        name = a["skill"]["name"] if isinstance(a, dict) and "skill" in a else str(a)[:80]
        acts[(r["cycle"], name)] += 1
for k in sorted(acts):
    print(k, acts[k])
d = [r for r in R if r["event"] == "decision"][0]
print(d["action"].keys() if isinstance(d["action"], dict) else d["action"])
for r in R:
    if r["event"] == "refit":
        print(r["cycle"], {k: str(v)[:200] for k, v in r.items() if k not in ("belief", "beliefs", "timestamp")})
print(json.loads(open(D + "/sampler_proposals.jsonl").readline()).keys())
print({k: str(v)[:200] for k, v in json.loads(open(D + "/sampler_proposals.jsonl").readline()).items()})
