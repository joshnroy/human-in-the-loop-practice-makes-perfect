"""Stream a belief-space run's pomdp_decisions.jsonl into a compact event list.

Usage: python extract_pomdp.py <run_dir> <out.json>

Only `decision`, `dispatch`, `outcome` and `session_start` lines are kept; every other
line is skipped on its prefix. Outcome lines (~230 KB of belief each) are not parsed as
JSON at all: the handful of top-level fields come off by regex. A multi-GB log is read
once, line by line, and never held in memory.
"""

import json
import re
import sys

PRED_RE = re.compile(r"Predicate\(name='([^']+)'")
OBJ_RE = re.compile(r"Object\(name='([^']+)'")


def parse_atoms(atoms):
    out = []
    for atom in atoms:
        pred = PRED_RE.search(atom).group(1)
        objs = OBJ_RE.findall(atom.split(" objects=", 1)[1])
        out.append([pred, objs])
    return out


def main(run_dir, out_path):
    events = []
    with open(f"{run_dir}/pomdp_decisions.jsonl") as f:
        for line in f:
            head = line[:40]
            if '"event": "decision"' in head:
                d = json.loads(line)
                act = d.get("action")
                if isinstance(act, dict):
                    skill = act["skill"]["name"]
                    objs = re.findall(r"'name': '([^']+)', 'type'", str(act.get("objects")))
                else:
                    skill, objs = "STOP", None
                events.append({
                    "e": "decision", "cycle": d["cycle"], "decision": d["decision"],
                    "skill": skill, "objects": objs,
                    "atoms": parse_atoms(d["atoms"]) if d.get("atoms") else None,
                    "t": d["timestamp"],
                })
            elif '"event": "dispatch"' in head:
                d = json.loads(line)
                events.append({
                    "e": "dispatch", "cycle": d["cycle"], "decision": d["decision"],
                    "skill": d["skill"], "t": d["timestamp"],
                })
            elif '"event": "outcome"' in head:
                cyc = int(re.search(r'"cycle": (\d+)', line).group(1))
                dec = int(re.search(r'"decision": (\d+)', line).group(1))
                skill = re.search(r'"skill": "([^"]+)"', line).group(1)
                succ = re.search(r'"success": (true|false)', line).group(1) == "true"
                ts = re.findall(r'"timestamp": "([^"]+)"', line)[-1]
                events.append({
                    "e": "outcome", "cycle": cyc, "decision": dec, "skill": skill,
                    "success": succ, "t": ts,
                })
            elif '"event": "session_start"' in head:
                d = json.loads(line)
                events.append({"e": "session_start", "cycle": d["cycle"], "t": d["timestamp"]})
    json.dump(events, open(out_path, "w"))
    print(out_path, len(events))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
