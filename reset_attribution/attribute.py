"""Attribute SweepOffShelf3D human resets to unreachable box picks, from step_events.

Usage: python attribute.py <out.json> <label>=<root> [<label>=<root> ...]
where each root holds <arm>/<method>/0/step_events.jsonl.
"""

import collections
import glob
import json
import os
import re
import sys

PLAN_FAIL = "return_pick: no candidate planned"
LABEL_RE = re.compile(r"(?:random: )?(\w+)\(robot(?:, ([^)]*))?\)")
BOOKKEEPING = {"measurement", "learning_update", "stop", "session_start", "practice_end"}


def parse(label):
    m = LABEL_RE.match(label)
    skill = m.group(1)
    args = [a.strip() for a in (m.group(2) or "").split(",") if a.strip()]
    return skill, args


def arm_meta(arm):
    if arm.startswith("ees"):
        name = "EES"
    elif "determinized" in arm:
        name = "determinized"
    elif "d6" in arm:
        name = "expectimax d6"
    elif "d7" in arm:
        name = "expectimax d7"
    p = 1 if arm.endswith("p1") else 0
    return name, p


def analyse(path, p):
    events = [json.loads(line) for line in open(path) if line.strip()]
    failed = {}  # cube -> session of its last plan-time failed return (still unmoved)
    failed_session = {}  # same, but cleared at session_start
    last_action = None  # ("robot", skill, args, err, plan_fail) or ("human", dest)
    last_robot = None
    window_attempts = 0  # return attempts since the last cube-state change
    window_robot_fail = None  # last robot failure since the last reset/cube change
    wiper_last = None  # last wiper-skill robot event: (skill, err)
    resets = []
    wipers = []
    returns = collections.Counter()
    session = -1
    prev_was_reset = False
    cubes = [f"cube_{i}" for i in range(5)]
    loc = {c: "shelf" for c in cubes}
    for e in events:
        ev = e["event"]
        if ev == "session_start":
            session = e.get("cycle", session + 1)
            failed_session.clear()
            continue
        if ev in BOOKKEEPING:
            continue
        if ev == "robot":
            skill, args = parse(e["label"])
            err = e.get("skill_error")
            pf = bool(err and PLAN_FAIL in err)
            if skill == "ReturnCubeToShelfFromBox":
                cube = args[0]
                window_attempts += 1
                returns["attempt"] += 1
                if pf:
                    returns["plan_fail"] += 1
                    failed[cube] = session
                    failed_session[cube] = session
                else:
                    failed.pop(cube, None)
                    failed_session.pop(cube, None)
                    returns["ok" if not err else "other_fail"] += 1
            elif skill in ("PickCubeFromShelf", "PlaceCubeInBox", "ReturnCubeToShelfFromFloor",
                           "PickCubeFromFloor") and not err:
                for c in args:
                    failed.pop(c, None)
                    failed_session.pop(c, None)
            if skill == "ReturnCubeToShelfFromBox" and not err:
                loc[args[0]] = "shelf"
            elif skill == "PickCubeFromShelf" and not err:
                loc[args[0]] = "held"
            elif skill == "PlaceCubeInBox" and not err:
                loc[args[0]] = "box"
            elif skill == "SweepShelf":
                still = re.findall(r"cube_\d", err.split("still on the shelf")[1]) if err and "still on the shelf" in err else None
                if not err or still is not None:
                    for c in cubes:
                        if loc[c] == "shelf" and (still is None or c not in still):
                            loc[c] = "box"
            if err:
                window_robot_fail = (skill, re.sub(r"cube_\d", "cube_N", err)[:80])
            if "Wiper" in skill or skill == "SweepShelf":
                wiper_last = (skill, err)
            last_action = ("robot", skill, args, err, pf)
            last_robot = last_action
            prev_was_reset = False
            continue
        if ev == "human":
            dest = e["destination"]
            if dest == "reset_cubes":
                strict = bool(last_action and last_action[0] == "robot"
                              and last_action[1] == "ReturnCubeToShelfFromBox" and last_action[4])
                last_robot_pf = bool(last_robot and last_robot[1] == "ReturnCubeToShelfFromBox"
                                     and last_robot[4] and last_robot[2][0] in failed)
                resets.append({
                    "session": session,
                    "d1": bool(failed),
                    "d1_cubes": sorted(failed),
                    "in_box": sorted(c for c in cubes if loc[c] == "box"),
                    "d1_all": bool(failed) and all(c in failed for c in cubes if loc[c] == "box"),
                    "d1_same_session": bool(failed_session),
                    "d2_strict": strict,
                    "d2_last_robot": last_robot_pf,
                    "first_in_streak": not prev_was_reset,
                    "returns_tried_in_window": window_attempts,
                    "last_robot_fail": window_robot_fail,
                })
                if p == 1:
                    for c in cubes:
                        loc[c] = "shelf"
                    failed.clear()
                    failed_session.clear()
                    window_attempts = 0
                    window_robot_fail = None
                prev_was_reset = True
            else:
                wipers.append({
                    "session": session,
                    "prev_wiper": wiper_last,
                    "direct": bool(last_action and last_action[0] == "robot"
                                   and ("Wiper" in last_action[1] or last_action[1] == "SweepShelf")
                                   and last_action[3]),
                })
                wiper_last = None
                prev_was_reset = False
            last_action = ("human", dest)
    return {"resets": resets, "wipers": wipers, "returns": dict(returns), "n_events": len(events)}


def main():
    out = {}
    for spec in sys.argv[2:]:
        label, root = spec.split("=", 1)
        for path in sorted(glob.glob(os.path.join(root, "*", "*", "0", "step_events.jsonl"))):
            arm = path.split(os.sep)[-4]
            name, p = arm_meta(arm)
            r = analyse(path, p)
            r.update(arm=name, p=p, run=label, path=path)
            out[f"{label}|{arm}"] = r
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    for k, r in out.items():
        rs = r["resets"]
        n = len(rs)
        cnt = lambda key: sum(x[key] for x in rs)
        first = [x for x in rs if x["first_in_streak"]]
        print(f"{k:55s} resets={n:4d} D1={cnt('d1')}/{n} D1sess={cnt('d1_same_session')}/{n} "
              f"D1all={cnt('d1_all')}/{n} D2strict={cnt('d2_strict')}/{n} D2lastrobot={cnt('d2_last_robot')}/{n} "
              f"episodes D1={sum(x['d1'] for x in first)}/{len(first)} "
              f"returns={r['returns']} wiper={len(r['wipers'])}")


if __name__ == "__main__":
    main()
