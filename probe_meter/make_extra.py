"""Video reruns of E_12 (2 delivered) and E_09 (1 delivered), plus E_12's setting over 8
fresh friction/arrangement seeds: what one fixed setting gives across worlds."""

import json
import os

H = os.path.dirname(os.path.abspath(__file__))
O = f"{H}/out"
by = {d["label"]: d for d in map(json.loads, open(f"{H}/points.txt"))}
out = []
for lab, tag in (("E_12", "clip2"), ("E_09", "clip1")):
    d = dict(by[lab], label=f"{lab} rerun with video", out=f"{O}/{lab}_{tag}.json", video=f"{O}/{lab}_{tag}.mp4")
    out.append(d)
for s in range(100, 108):
    out.append(dict(by["E_12"], seed=s, label=f"ER_{s}", out=f"{O}/ER_{s}.json"))
for d in out:
    print(json.dumps(d))
