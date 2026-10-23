"""Scan what the live Tossing3D pick holds next to the barrier: gap x yaw x position.

Each cell restores the seed-125 scene with the cube moved to the robot's side of the
barrier, its face `gap` from the barrier's face (measured from the axis-aligned
half-width, as `predicates.BARRIER_GRASP_CLEARANCE_M` is) and yawed about z, then reads
the dry-run verdict (`PickPlannable`) and dispatches a real pick in MuJoCo. One JSON line
per cell. Shard with `--shard i --num-shards n` so each process stays small.

    scripts/with_env.sh python -m scripts.tossing3d_barrier_band_scan \
        --output out.jsonl --shard 0 --num-shards 4
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from hitl_pmp.environments.tossing3d.environment import Tossing3DEnvironment
from hitl_pmp.environments.tossing3d.predicates import (
    CUBE_AT_SIDE,
    HOLDING,
    PICK_PLANNABLE,
)
from hitl_pmp.environments.tossing3d.sides import Tossing3DSides

BARRIER_X = 1.3
BARRIER_HALF = 0.03
CUBE_HALF = 0.025
GAPS_M = [round(0.005 * step, 4) for step in range(17)]
YAWS_DEG = [0, 15, 30, 45, 60, 75, 90]
YS_M = [-1.5, -0.615, 0.0, 0.6, 1.5]


class BarrierBandScan:
    """A static-method container, never instantiated."""

    @staticmethod
    def cells(
        *, ys: list[float], gaps: list[float], yaws: list[int]
    ) -> list[tuple[float, float, int]]:
        return [(y, gap, yaw) for y in ys for gap in gaps for yaw in yaws]

    @staticmethod
    def run_cell(
        *,
        env: Tossing3DEnvironment,
        base: dict,
        features: list[str],
        y: float,
        gap: float,
        yaw: int,
    ) -> dict:
        plain = {name: list(values) for name, values in base.items()}
        cube = plain["cube_0"]
        cube[features.index("x")] = BARRIER_X - BARRIER_HALF - CUBE_HALF - gap
        cube[features.index("y")] = y
        cube[features.index("z")] = CUBE_HALF
        half = math.radians(yaw) / 2.0
        quat = [math.cos(half), 0.0, 0.0, math.sin(half)]
        start = features.index("qw")
        cube[start : start + 4] = quat
        for name in ("vx", "vy", "vz", "wx", "wy", "wz"):
            if name in features:
                cube[features.index(name)] = 0.0
        began = time.monotonic()
        restored = env.restore_plain_snapshot(plain=plain)
        plannable = PICK_PLANNABLE.holds(restored, (env.robot, env.cube))
        old_band_robot_side = CUBE_AT_SIDE.holds(
            restored, (env.cube, env.barrier, Tossing3DSides.robot)
        )
        after = env.take_action(action=np.array([float(env.pick_cube_id), 0.0, 0.0, 0.0, 0.0]))
        snap = env.backend().snapshot_to_plain(snapshot=env.backend().snapshot())
        rad = math.radians(yaw)
        true_gap = gap + CUBE_HALF - CUBE_HALF * (abs(math.cos(rad)) + abs(math.sin(rad)))
        return {
            "y": y,
            "gap": gap,
            "yaw_deg": yaw,
            "true_gap": round(true_gap, 5),
            "plannable": bool(plannable),
            "old_band_robot_side": bool(old_band_robot_side),
            "error": env.last_skill_error(),
            "steps": int(sum(env.last_controller_steps())),
            "held": bool(HOLDING.holds(after, (env.robot, env.cube))),
            "cube_after": [float(v) for v in snap["cube_0"][:3]],
            "seconds": round(time.monotonic() - began, 2),
        }

    @staticmethod
    def main() -> None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--shard", type=int, default=0)
        parser.add_argument("--num-shards", type=int, default=1)
        parser.add_argument("--limit", type=int, default=None)
        parser.add_argument("--ys", type=float, nargs="+", default=YS_M)
        parser.add_argument("--gaps", type=float, nargs="+", default=GAPS_M)
        parser.add_argument("--yaws", type=int, nargs="+", default=YAWS_DEG)
        args = parser.parse_args()
        cells = BarrierBandScan.cells(ys=args.ys, gaps=args.gaps, yaws=args.yaws)
        cells = cells[args.shard :: args.num_shards]
        if args.limit is not None:
            cells = cells[: args.limit]
        done = set()
        if args.output.exists():
            for line in args.output.read_text().splitlines():
                row = json.loads(line)
                done.add((row["y"], row["gap"], row["yaw_deg"]))
        env = Tossing3DEnvironment()
        try:
            env.reset_to_seed(seed=125)
            backend = env.backend()
            base = backend.snapshot_to_plain(snapshot=backend.snapshot())
            snapshot = backend.snapshot()
            features = list(snapshot.type_features[snapshot.get_object_from_name("cube_0").type])
            with args.output.open("a") as out:
                for y, gap, yaw in cells:
                    if (y, gap, yaw) in done:
                        continue
                    row = BarrierBandScan.run_cell(
                        env=env, base=base, features=features, y=y, gap=gap, yaw=yaw
                    )
                    out.write(json.dumps(row) + "\n")
                    out.flush()
        finally:
            env.close()


if __name__ == "__main__":
    BarrierBandScan.main()
