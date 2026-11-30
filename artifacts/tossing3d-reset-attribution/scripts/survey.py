"""Print per-run human-reset counts, sizes and log files, for picking runs."""

import glob
import json
import os
import sys

for root in sys.argv[1:]:
    for st in sorted(glob.glob(os.path.join(root, "**", "stats.json"), recursive=True)):
        d = os.path.dirname(st)
        s = json.load(open(st))
        files = {
            f: os.path.getsize(os.path.join(d, f)) // 2**20
            for f in os.listdir(d)
            if f.endswith(".jsonl")
        }
        cfg = {}
        try:
            c = json.load(open(os.path.join(d, "config_snapshot.json")))
            cfg = {"git": c.get("git_commit", "")[:9], "kg": c.get("kindergarden_commit", "")[:8]}
        except Exception:
            pass
        ev = s.get("evaluations", [[None]])[-1]
        print(d.replace(root, ""), s.get("num_human_interventions_recorded"), ev, cfg, files)
