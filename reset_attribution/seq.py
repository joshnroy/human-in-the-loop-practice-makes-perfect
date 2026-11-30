"""Print a compact event sequence of one step_events.jsonl."""

import json
import re
import sys

for line in open(sys.argv[1]):
    e = json.loads(line)
    ev = e["event"]
    if ev == "robot":
        lab = re.sub(r", params=.*", "", e["label"]).replace("(robot, ", "(")
        lab = re.sub(r"wiper_0, box_0, cube_0.*\)", "...)", lab)
        err = e.get("skill_error") or ""
        n = e["end_step"] - e["start_step"]
        print(f"  R {lab:45s} steps={n:5d} {'ERR ' + err[:90] if err else 'ok'}")
    elif ev == "human":
        print(f"  H {e['skill']} success={e['success']} cyc={e['cycle']}")
    elif ev in ("session_start", "stop", "practice_end"):
        print(f"{ev} cyc={e.get('cycle')} {e.get('reason', '')}")
