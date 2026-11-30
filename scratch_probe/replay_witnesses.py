"""Deterministically replay candidate witness tosses exactly the way a test would.

Fresh environment per trial, fixed scene seed, one robot-side reset (bin pinned to a
small box), physical pickup, one toss. Prints outcome per (witness, trial) so a
candidate can be promoted to a committed test witness only if it is reproducible.
"""

import argparse
import json

import numpy as np

from hitl_pmp.environments.tossing3d import sides
from hitl_pmp.environments.tossing3d.environment import Tossing3DEnvironment
from hitl_pmp.environments.tossing3d.predicates import HOLDING, IN_BIN


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin-x", type=float, required=True)
    parser.add_argument("--bin-y", type=float, required=True)
    parser.add_argument("--seed", type=int, default=125)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--witness",
        action="append",
        required=True,
        help="standoff,rot,speed,release (repeatable)",
    )
    args = parser.parse_args()

    sides.BIN_RESET_REGION_BY_SIDE[sides.Tossing3DSide.ROBOT] = sides.Tossing3DResetRegion(
        ranges=((args.bin_x - 0.02, args.bin_y - 0.02, args.bin_x + 0.02, args.bin_y + 0.02),),
        yaw_ranges=((180.0, 180.0),),
    )
    for witness in args.witness:
        params = [float(v) for v in witness.split(",")]
        for trial in range(args.repeats):
            env = Tossing3DEnvironment()
            try:
                env.reset_to_seed(seed=args.seed + trial)
                env.reset_movables(destination="robot_side")
                state = env.take_action(action=np.array([0, 0, 0, 0, 0], dtype=float))
                held = HOLDING.holds(state, (env.robot, env.cube))
                if not held:
                    print(json.dumps({"witness": params, "trial": trial, "outcome": "pick_refused"}))
                    continue
                landed = env.take_action(action=np.array([1, *params]))
                print(
                    json.dumps(
                        {
                            "witness": params,
                            "trial": trial,
                            "seed": args.seed + trial,
                            "skill_error": env.last_skill_error(),
                            "in_bin": bool(IN_BIN.holds(landed, (env.cube, env.bin))),
                            "scored": bool(env.is_solved()),
                            "bin_xy": [
                                round(float(landed.get(obj=env.bin, feature_name=f)), 3)
                                for f in ("x", "y")
                            ],
                            "cube_xyz": [
                                round(float(landed.get(obj=env.cube, feature_name=f)), 4)
                                for f in ("x", "y", "z")
                            ],
                        }
                    )
                )
            finally:
                env.close()


if __name__ == "__main__":
    main()
