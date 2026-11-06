"""Start state (last recorded tick before the call's own ticks) of every practice PickFood."""

import json
import sys
from pathlib import Path

R = Path("/home/josh/Documents/repos/research/hitl-pmp-results/rack-80k-practice-videos-20261106")
run, out_path = sys.argv[1], Path(sys.argv[2])
events = [json.loads(line) for line in (R / run / "step_events.jsonl").open()]
robot_events = [e for e in events if e["event"] == "robot"]
last_tick = None
starts: dict = {}
out = []
robot_i = 0
for line in (R / run / "recording.jsonl").open():
    head = line[:30]
    if '"tick"' in head:
        d = json.loads(line)
        s = d.get("seq")
        if s is not None and s not in starts and last_tick is not None:
            starts[s] = last_tick
        last_tick = d["state"]
    elif '"action"' in head:
        a = json.loads(line)
        e = {}
        if a["actor"] == "robot" and a["skill"] != "STOP":
            e = robot_events[robot_i]
            robot_i += 1
            assert e["label"] == a["label"] and e["start_step"] == a["start_step"]
        if a["skill"] == "PickFood" and a["phase"] == "practice":
            out.append({
                "run": run,
                "seq": a["seq"],
                "cycle": a["cycle"],
                "start_step": a["start_step"],
                "target": a["objects"][-1],
                "label": a["label"],
                "num_ticks": a["num_ticks"],
                "success": a["success"],
                "error": e.get("skill_error") or a.get("outcome"),
                "state": starts.get(a["seq"], last_tick),
            })
        starts.pop(a["seq"], None)
out_path.write_text(json.dumps(out))
bad = sum(1 for o in out if o["error"] and "No collision-free" in o["error"])
print(run, len(out), bad)
