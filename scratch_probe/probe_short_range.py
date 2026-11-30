"""Short-range coverage probe: does any in-controller (speed, release) score at short standoffs?

One process probes one (bin position, standoff) cell: for each (speed, release) on a
grid, reset cube+bin (bin pinned to an exact robot-side point, yaw 180), pick the cube,
pick the first geometry-gate-passing toss rotation, execute the toss, and record whether
the cube scored (goal check) / landed in-bin, plus the landing position.

Scratch tooling for the 2026-09-23 probe; not part of the library, deliberately not a
sweep (no Method runs — raw controller execution only).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from hitl_pmp.environments.tossing3d import sides
from hitl_pmp.environments.tossing3d.environment import Tossing3DEnvironment
from hitl_pmp.environments.tossing3d.kinder_backend import KinderBackend
from hitl_pmp.environments.tossing3d.parameter_feasibility import TossParameterFeasibility
from hitl_pmp.environments.tossing3d.predicates import HOLDING, IN_BIN

ROT_CANDIDATES = (0.0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9, 1.2, -1.2, 1.5707, -1.5707)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin-x", type=float, required=True)
    parser.add_argument("--bin-y", type=float, required=True)
    parser.add_argument("--standoff", type=float, required=True)
    parser.add_argument("--speeds", type=str, required=True)
    parser.add_argument("--releases", type=str, required=True)
    parser.add_argument("--seed", type=int, default=125)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    speeds = [float(s) for s in args.speeds.split(",")]
    releases = [float(s) for s in args.releases.split(",")]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    sides.BIN_RESET_REGION_BY_SIDE[sides.Tossing3DSide.ROBOT] = sides.Tossing3DResetRegion(
        # A degenerate point range has zero area and upstream rejects it
        # (`x1 <= x0` in `sample_feasible_ground_positions`); a small box keeps
        # the bin within +-2 cm of the target.
        ranges=((args.bin_x - 0.02, args.bin_y - 0.02, args.bin_x + 0.02, args.bin_y + 0.02),),
        yaw_ranges=((180.0, 180.0),),
    )

    env = Tossing3DEnvironment()
    env.reset_to_seed(seed=args.seed)
    rows = []
    chosen_rot: float | None = None
    try:
        for speed in speeds:
            for release in releases:
                row: dict[str, object] = {
                    "bin_x": args.bin_x,
                    "bin_y": args.bin_y,
                    "standoff": args.standoff,
                    "speed": speed,
                    "release": release,
                }
                start = time.monotonic()
                state = None
                for _attempt in range(3):
                    try:
                        env.reset_movables(destination="robot_side")
                    except RuntimeError as error:
                        row["outcome"] = "placement_failed"
                        row["placement_error"] = str(error)
                        break
                    state = env.take_action(action=np.array([0, 0, 0, 0, 0], dtype=float))
                    if HOLDING.holds(state, (env.robot, env.cube)):
                        break
                    row.setdefault("pick_errors", []).append(env.last_skill_error())  # type: ignore[union-attr]
                if row.get("outcome") == "placement_failed":
                    row["elapsed_s"] = round(time.monotonic() - start, 2)
                    rows.append(row)
                    continue
                if state is None or not HOLDING.holds(state, (env.robot, env.cube)):
                    row["outcome"] = "pick_refused"
                    row["elapsed_s"] = round(time.monotonic() - start, 2)
                    rows.append(row)
                    continue
                geometry = KinderBackend.toss_feasibility_geometry(
                    snapshot=state.object_centric
                )
                if chosen_rot is None:
                    rejections = {}
                    for rot in ROT_CANDIDATES:
                        params = np.array([args.standoff, rot, speed, release])
                        reason = (
                            None
                            if geometry is None
                            else TossParameterFeasibility.rejection_reason_from_geometry(
                                geometry=geometry, params=params
                            )
                        )
                        if reason is None:
                            chosen_rot = rot
                            break
                        rejections[str(rot)] = reason
                    if chosen_rot is None:
                        row["outcome"] = "all_rotations_gate_rejected"
                        row["rejections"] = rejections
                        row["elapsed_s"] = round(time.monotonic() - start, 2)
                        rows.append(row)
                        # Gate depends only on bin pose, fixed for the cell: stop early.
                        break
                row["rot"] = chosen_rot
                params = np.array([args.standoff, chosen_rot, speed, release])
                gate = (
                    None
                    if geometry is None
                    else TossParameterFeasibility.rejection_reason_from_geometry(
                        geometry=geometry, params=params
                    )
                )
                row["gate"] = gate
                landed = env.take_action(
                    action=np.array([1, args.standoff, chosen_rot, speed, release])
                )
                row["skill_error"] = env.last_skill_error()
                row["in_bin"] = bool(IN_BIN.holds(landed, (env.cube, env.bin)))
                row["scored"] = bool(env.is_solved())
                row["cube_xyz"] = [
                    round(float(landed.get(obj=env.cube, feature_name=f)), 4)
                    for f in ("x", "y", "z")
                ]
                row["outcome"] = "scored" if row["scored"] else (
                    "in_bin_not_scored" if row["in_bin"] else "miss"
                )
                row["elapsed_s"] = round(time.monotonic() - start, 2)
                rows.append(row)
            else:
                continue
            break
    finally:
        env.close()
        with out.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
