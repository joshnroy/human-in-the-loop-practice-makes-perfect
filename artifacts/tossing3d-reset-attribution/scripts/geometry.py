"""Pre-reset geometry from tossing3d_state_log.jsonl ticks.

A tick's `state` is `{object: [features...]}` in KINDER's live order:
cube_0 / bin_0 = [x, y, z, qw, qx, qy, qz, vel x6, bb_x, bb_y, bb_z];
robot = [base_x, base_y, base_rot, ...]; cuboid_barrier = [x, y, z, qw, qx, qy, qz].
Room walls (axis-aligned colliders): x = -2.0, x = 4.2, y = +3.0, y = -3.0 (south).
"""

import bisect
import json
import math
from datetime import datetime

BIN_HALF = 0.15  # 0.30 m footprint
BIN_WALL = 0.02  # wall thickness (Tossing3D bin, 20 mm)
CUBE_HALF = 0.025
BARRIER_HALF = 0.03
WALLS = {"west x=-2.0": ("x", -2.0), "east x=4.2": ("x", 4.2),
         "north y=3.0": ("y", 3.0), "south y=-3.0": ("y", -3.0)}


def ts(s):
    return datetime.fromisoformat(s).timestamp()


def yaw(q):
    qw, qx, qy, qz = q
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def up_z(q):
    """z-component of the body's up axis: 1 upright, 0 on its side."""
    qw, qx, qy, qz = q
    return 1 - 2 * (qx * qx + qy * qy)


def face_down(q):
    """Largest |world-z component| over the cube's three body axes: 1 = resting on a face."""
    qw, qx, qy, qz = q
    return max(abs(2 * (qx * qz - qw * qy)), abs(2 * (qy * qz + qw * qx)), abs(1 - 2 * (qx * qx + qy * qy)))


def describe(state):
    cube, bin_, robot = state["cube_0"], state["bin_0"], state["robot"]
    barrier_x = state["cuboid_barrier"][0]
    cx, cy, cz = cube[:3]
    bx, by, bz = bin_[:3]
    rx = robot[0]
    byaw = yaw(bin_[3:7])
    dx, dy = cx - bx, cy - by
    lx = math.cos(-byaw) * dx - math.sin(-byaw) * dy
    ly = math.sin(-byaw) * dx + math.cos(-byaw) * dy
    in_footprint = abs(lx) < BIN_HALF and abs(ly) < BIN_HALF
    # gap between the cube's face and the nearest inner wall face (ignores cube yaw)
    inner = BIN_HALF - BIN_WALL
    wall_gap = min(inner - abs(lx), inner - abs(ly)) - CUBE_HALF
    across = (cx - barrier_x) * (rx - barrier_x) <= 0.0
    wall_d = {k: abs((cx if ax == "x" else cy) - v) - CUBE_HALF for k, (ax, v) in WALLS.items()}
    nearest_wall = min(wall_d, key=wall_d.get)
    bin_wall_d = {k: abs((bx if ax == "x" else by) - v) - BIN_HALF for k, (ax, v) in WALLS.items()}
    return {
        "cube": [round(cx, 3), round(cy, 3), round(cz, 3)],
        "cube_up": round(up_z(cube[3:7]), 3),
        "cube_face_down": round(face_down(cube[3:7]), 3),
        "bin": [round(bx, 3), round(by, 3), round(bz, 3)],
        "bin_up": round(up_z(bin_[3:7]), 3),
        "robot_x": round(rx, 3),
        "barrier_x": barrier_x,
        "across_barrier": across,
        "cube_bin_side": "robot" if (bx - barrier_x) * (rx - barrier_x) > 0 else "opposite",
        "in_bin_footprint": in_footprint,
        "bin_wall_gap": round(wall_gap, 3) if in_footprint else None,
        "barrier_gap": round(abs(cx - barrier_x) - BARRIER_HALF - CUBE_HALF, 3),
        "nearest_room_wall": nearest_wall,
        "room_wall_gap": round(wall_d[nearest_wall], 3),
        "bin_room_wall_gap": round(bin_wall_d[nearest_wall], 3),
        "cube_bin_dist": round(math.hypot(dx, dy), 3),
        "bin_outer_gap": round(max(abs(lx), abs(ly)) - BIN_HALF - CUBE_HALF, 3),
    }


def geometry_class(g):
    """D4: which of the four documented refusal geometries, if any (heuristic)."""
    if g["bin_up"] < 0.9:
        return "tipped bin"
    if g["across_barrier"]:
        return "across barrier (gate)"
    if g["in_bin_footprint"]:
        return "in bin near wall" if g["bin_wall_gap"] < 0.03 else "in bin, clear of walls"
    if g["barrier_gap"] < 0.15:
        return "beside barrier"
    if g["bin_outer_gap"] < 0.10:
        return "beside bin (outside)"
    if g["room_wall_gap"] < 0.15 and g["bin_room_wall_gap"] < 0.35 and g["cube_bin_dist"] < 0.5:
        return "between bin and room wall"
    if g["room_wall_gap"] < 0.15:
        return "near room wall"
    return "open floor"


def last_ticks_before(state_log, times):
    """For each timestamp in `times`, the last tick state strictly before it.

    Streams the log once; holds only one tick plus the answers."""
    order = sorted(range(len(times)), key=lambda i: times[i])
    sorted_t = [times[i] for i in order]
    out = [None] * len(times)
    j = 0
    last = None
    with open(state_log) as f:
        for line in f:
            if not line.startswith('{"kind": "tick"'):
                continue
            d = json.loads(line)
            t = ts(d["timestamp"])
            while j < len(sorted_t) and sorted_t[j] <= t:
                out[order[j]] = last
                j += 1
            last = d["state"]
            if j >= len(sorted_t):
                break
    while j < len(sorted_t):
        out[order[j]] = last
        j += 1
    return out


__all__ = ["describe", "geometry_class", "last_ticks_before", "ts", "bisect"]
