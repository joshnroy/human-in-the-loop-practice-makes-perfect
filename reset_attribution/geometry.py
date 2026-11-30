"""Cube-to-box-wall distances from recording.jsonl full-state ticks.

Usage: python geometry.py <out.json> <recording.jsonl> [...]
For every ReturnCubeToShelfFromBox and reset_cubes action, takes the most recent tick
*before* the action (the state the robot or human acted on) and reports, per cube that
lies inside the box's footprint, its distance to the nearest outer box edge.
"""

import json
import re
import sys

CUBE_RE = re.compile(r"cube_\d")


def in_box(pos, box):
    xmin, ymin, xmax, ymax, ztop = box
    x, y, z = pos
    return xmin <= x <= xmax and ymin <= y <= ymax and z < ztop + 0.03


def wall_dist(pos, box):
    xmin, ymin, xmax, ymax, _ = box
    x, y, _ = pos
    return min(x - xmin, xmax - x, y - ymin, ymax - y)


def main():
    out = {}
    for path in sys.argv[2:]:
        state = None
        state_fresh = False
        rows = []
        n_actions = 0
        for line in open(path):
            e = json.loads(line)
            if e["kind"] == "tick":
                state = e["state"]
                state_fresh = True
                continue
            if e["kind"] != "action":
                continue
            n_actions += 1
            label = e.get("label") or e.get("skill")
            if state is not None:
                box = state["box_0"]
                cubes = {c: v for c, v in state.items() if c.startswith("cube_")}
                inbox = {c: round(wall_dist(v, box), 4) for c, v in cubes.items() if in_box(v, box)}
            else:
                inbox = None
            if label.startswith("ReturnCubeToShelfFromBox"):
                cube = CUBE_RE.findall(label)[0]
                rows.append({
                    "kind": "return", "cube": cube, "success": e["success"],
                    "plan_fail": bool(e.get("outcome") and "no candidate planned" in e["outcome"]),
                    "dist": inbox.get(cube) if inbox is not None else None,
                    "in_box_geom": (cube in inbox) if inbox is not None else None,
                    "fresh_tick": state_fresh, "cycle": e.get("cycle"),
                })
            elif label == "reset_cubes":
                rows.append({"kind": "reset_cubes", "in_box": inbox, "fresh_tick": state_fresh,
                             "cycle": e.get("cycle")})
            elif label == "reset_wiper":
                rows.append({"kind": "reset_wiper", "cycle": e.get("cycle")})
            state_fresh = False
        out[path] = {"rows": rows, "n_actions": n_actions}
        n_ret = [r for r in rows if r["kind"] == "return"]
        n_res = [r for r in rows if r["kind"] == "reset_cubes"]
        print(path, "actions", n_actions, "returns", len(n_ret), "resets", len(n_res),
              "resets_with_fresh_tick", sum(r["fresh_tick"] for r in n_res))
    json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
