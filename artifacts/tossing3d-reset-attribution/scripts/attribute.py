"""Attribute Tossing3D human resets to unpickable cubes.

Usage: python attribute.py <out.json> <kind>:<label>=<run_dir> [...]
kind: pomdp   -- belief-space run; resets and atoms from pomdp_decisions.jsonl
      eesev   -- EES run with practice_events.jsonl ("HUMAN RESET" entries)
      eesinf  -- EES run with neither; resets inferred from state-log teleports

Per reset it records the pre-reset geometry (last state-log tick before the reset),
the logged atoms when there are any, and the robot's preceding pick attempts.
"""

import collections
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
from extract_pomdp import main as extract  # noqa: E402
from geometry import describe, geometry_class, last_ticks_before, ts  # noqa: E402

PP = ("PickPlannable", ("robot", "cube_0"))
PICK_PRE = {
    "HandEmpty": ("HandEmpty", ("robot",)),
    "OnGround": ("OnGround", ("cube_0",)),
    "RobotAtSide": ("RobotAtSide", ("robot", "cuboid_barrier", "robot_side")),
    "CubeAtSide": ("CubeAtSide", ("cube_0", "cuboid_barrier", "robot_side")),
    "PickPlannable": PP,
    "BinOnGround": ("BinOnGround", ("bin_0",)),
}
MOVES_CUBE = {"MoveToTossLocationAndToss", "RESET"}


def pomdp_resets(run_dir, cache):
    if not os.path.exists(cache):
        extract(run_dir, cache)
    events = json.load(open(cache))
    resets = []
    since_move_failed = 0  # failed PickCube attempts since the cube last moved
    last_robot = None  # (skill, success) of the last robot outcome
    pending = {}
    first_of_cycle = False
    anchor = None  # timestamp of the last robot outcome since the last reset
    for e in events:
        if e["e"] == "session_start":
            first_of_cycle = True
        if e["e"] == "decision":
            pending[(e["cycle"], e["decision"])] = e
            if e["skill"].startswith("ask_for_reset"):
                atoms = {(p, tuple(o)) for p, o in e["atoms"]}
                resets.append({
                    "cycle": e["cycle"], "t": e["t"], "atoms": sorted(f"{p}({','.join(o)})" for p, o in atoms),
                    "pp": PP in atoms,
                    "pick_pre_failing": [k for k, a in PICK_PRE.items() if a not in atoms],
                    "in_bin_atom": ("InBin", ("cube_0", "bin_0")) in atoms,
                    "cube_side_atom": next((o[2] for p, o in atoms if p == "CubeAtSide"), None),
                    "bin_dest": e["objects"][-1] if e["objects"] else None,
                    "failed_picks_since_move": since_move_failed,
                    "prev_robot": last_robot,
                    "cycle_start": first_of_cycle,
                    "anchor_t": anchor,
                })
                since_move_failed = 0
                last_robot = None
                anchor = None
            first_of_cycle = False
        elif e["e"] == "outcome":
            if e["skill"] == "PickCube":
                if e["success"]:
                    since_move_failed = 0
                else:
                    since_move_failed += 1
            elif e["skill"] in MOVES_CUBE:
                since_move_failed = 0
            if not e["skill"].startswith("ask_for_reset"):
                last_robot = [e["skill"], e["success"]]
                anchor = e["t"]
    return resets


ENTRY_RE = re.compile(r"^\d+\s+(random: )?(\w+)")


def ees_event_resets(run_dir):
    resets = []
    prev = None
    anchor = None
    for line in open(f"{run_dir}/practice_events.jsonl"):
        d = json.loads(line)
        entry = d.get("entry")
        if not entry:
            continue
        if "HUMAN RESET" in entry:
            resets.append({"cycle": d["cycle"], "t": d["timestamp"], "prev_robot": prev,
                           "failed_picks_since_move": None, "anchor_t": anchor,
                           "cycle_start": entry.startswith("01 ")})
            prev = None
            anchor = None
            continue
        m = ENTRY_RE.match(entry)
        if m:
            prev = [m.group(2), None]
            anchor = d["timestamp"]
    return resets


def ees_inferred_resets(run_dir):
    """A human reset moves cube and bin with no physics tick and leaves the robot alone.

    So it is a pair of consecutive skill events whose boundary ticks show the robot's
    base unmoved and the cube or bin displaced. A scene rebuild (evaluation, start of
    run) moves the robot back to its start pose, which separates the two."""
    # Evaluation runs in its own scene, interleaved in the same log. Follow the practice
    # scene as a track: a skill continues it iff its first tick finds the robot's base
    # where the track left it. The track is seeded by the first skill after evaluation
    # sweep 0 ends (practice starts < 1 s after the last trace step; measured).
    from eval_windows import windows

    sweep0_end = windows(run_dir, margin=0.0)[0][1]
    resets = []
    track = None  # last tick of the last practice skill
    track_skill = None
    cur = None  # (is_practice, skill name, skill timestamp)
    first_tick = False
    with open(f"{run_dir}/tossing3d_state_log.jsonl") as f:
        for line in f:
            if line.startswith('{"kind": "skill"'):
                d = json.loads(line)
                cur = [None, d["name"], ts(d["timestamp"])]
                first_tick = True
                continue
            if not line.startswith('{"kind": "tick"') or cur is None:
                continue
            d = json.loads(line)
            if first_tick:
                first_tick = False
                b = d["state"]
                if track is None:
                    cur[0] = cur[2] > sweep0_end
                else:
                    a = track["state"]
                    cur[0] = math.hypot(a["robot"][0] - b["robot"][0], a["robot"][1] - b["robot"][1]) < 0.1
                    if cur[0]:
                        cube_jump = max(abs(a["cube_0"][i] - b["cube_0"][i]) for i in range(3))
                        bin_jump = max(abs(a["bin_0"][i] - b["bin_0"][i]) for i in range(2))
                        if cube_jump > 0.05 or bin_jump > 0.05:
                            resets.append({"cycle": None, "t": track["timestamp"], "state": a,
                                           "prev_robot": [track_skill, None], "next_skill": cur[1],
                                           "failed_picks_since_move": None})
            if cur[0]:
                track = {"state": d["state"], "timestamp": d["timestamp"]}
                track_skill = cur[1]
    return resets


def ees_simple_resets(run_dir):
    """Consecutive skill events whose boundary ticks show the robot's base (nearly)
    unmoved and the cube or bin displaced by > 5 cm. Misses resets whose previous skill
    was an evaluation skill (cycle starts)."""
    resets = []
    last_tick = None
    boundary = None
    first_after = False
    prev_skill = cur_skill = None
    with open(f"{run_dir}/tossing3d_state_log.jsonl") as f:
        for line in f:
            if line.startswith('{"kind": "skill"'):
                boundary = last_tick
                first_after = True
                prev_skill, cur_skill = cur_skill, json.loads(line)["name"]
                continue
            if not line.startswith('{"kind": "tick"'):
                continue
            d = json.loads(line)
            if first_after and boundary is not None:
                a, b = boundary["state"], d["state"]
                still = math.hypot(a["robot"][0] - b["robot"][0], a["robot"][1] - b["robot"][1]) < 0.1
                cube_jump = max(abs(a["cube_0"][i] - b["cube_0"][i]) for i in range(3))
                bin_jump = max(abs(a["bin_0"][i] - b["bin_0"][i]) for i in range(2))
                if still and (cube_jump > 0.05 or bin_jump > 0.05):
                    resets.append({"cycle": None, "t": boundary["timestamp"], "state": a,
                                   "prev_robot": [prev_skill, None], "next_skill": cur_skill,
                                   "failed_picks_since_move": None})
            first_after = False
            last_tick = {"state": d["state"], "timestamp": d["timestamp"]}
    return resets


def main(out_path, specs):
    os.makedirs("extract", exist_ok=True)
    results = {}
    for spec in specs:
        kind, rest = spec.split(":", 1)
        label, run_dir = rest.split("=", 1)
        if kind == "pomdp":
            resets = pomdp_resets(run_dir, f"extract/{label.replace('/', '_')}.json")
        elif kind == "eesev":
            resets = ees_event_resets(run_dir)
        elif kind == "eessimple":
            resets = ees_simple_resets(run_dir)
        else:
            resets = ees_inferred_resets(run_dir)
        if kind not in ("eesinf", "eessimple"):
            # +1 microsecond tolerance is unnecessary: ticks precede the decision.
            # Anchor on the last robot skill's own completion, not the reset's time: a
            # cycle-start reset follows an evaluation sweep, whose ticks (another scene)
            # sit between. Verified identical to the reset-time anchor on every
            # mid-cycle reset. A reset with no robot skill since the previous reset has
            # no tick of its own and gets no geometry.
            have = [r for r in resets if r["anchor_t"]]
            states = last_ticks_before(f"{run_dir}/tossing3d_state_log.jsonl", [ts(r["anchor_t"]) + 1e-3 for r in have])
            for r in resets:
                r["state"] = None
            for r, s in zip(have, states):
                r["state"] = s
        for r in resets:
            s = r.pop("state")
            r["geom"] = describe(s) if s else None
            r["d4"] = geometry_class(r["geom"]) if s else "consecutive reset (no geometry)"
        stats = json.load(open(f"{run_dir}/stats.json"))
        results[label] = {"kind": kind, "run_dir": run_dir, "resets": resets,
                          "recorded_interventions": stats.get("num_human_interventions_recorded")}
        print(label, kind, len(resets), "recorded", stats.get("num_human_interventions_recorded"),
              collections.Counter(r["d4"] for r in resets).most_common())
    json.dump(results, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
