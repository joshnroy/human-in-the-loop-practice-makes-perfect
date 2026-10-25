"""GatherSweep proof of concept (Josh, 2026-10-24): layouts, one worker shard, results.

    python -m scripts.gathersweep_poc layouts <config> <out>
    python -m scripts.gathersweep_poc run <layouts.json> <settings.json> <out> <shard> <shards>

Configurations: `a` today's cube region; `b` the region narrowed to +-B_HALF_Y in y
(depth unchanged); `c` today's region (same layouts as `a`), two gathers per call.
Layouts are the benchmark's `wiper_in_hand` family: seeds 0, 1 x layouts 0..3,
`reset_to_seed(seed); PickWiper; reset_cubes(rng 20000 + 10 seed + layout)` (layout 0
keeps the seed's start cubes, except under `b`, where every layout is a narrowed
`reset_cubes`). Each run appends one JSON line; a re-run skips finished keys.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from hitl_pmp.environments.sweepoffshelf3d.backend import CUBE_REGION, CUPBOARD
from hitl_pmp.environments.sweepoffshelf3d.controllers import ControllerFailure
from hitl_pmp.environments.sweepoffshelf3d.environment import SKILL_IDS, SweepOffShelf3DEnvironment
from hitl_pmp.environments.sweepoffshelf3d.skill_benchmark.runner import StepLog
from hitl_pmp.environments.sweepoffshelf3d.skill_benchmark.states import Setups, StateCapture
from hitl_pmp.environments.sweepoffshelf3d.skill_benchmark.types import BenchmarkState

B_HALF_Y = 0.15
SEEDS = (0, 1)
LAYOUTS = 4


class Layouts:
    @staticmethod
    def narrow(*, env: SweepOffShelf3DEnvironment, half_y: float) -> None:
        cupboard = env.backend().core()._fixtures_dict[CUPBOARD]  # noqa: SLF001
        ranges = cupboard.regions[CUBE_REGION]["ranges"]
        # The ranges are in the cupboard's frame; narrow whichever local axis the
        # cupboard's yaw turns onto world y.
        low, high = list(ranges[0][:3]), list(ranges[0][3:])
        yaw = float(cupboard.yaw)
        axis = 0 if abs(np.sin(yaw)) > abs(np.cos(yaw)) else 1
        centre = 0.5 * (low[axis] + high[axis])
        low[axis], high[axis] = centre - half_y, centre + half_y
        ranges[0] = [*low, *high]

    @staticmethod
    def build(*, config: str, out: Path) -> None:
        env = SweepOffShelf3DEnvironment(scene_bg=True)
        pick = np.array([float(SKILL_IDS["PickWiper"]), 0.0, 0.0, 0.0])
        states = []
        # The first `reset_cubes` in a process ignores a narrowed region (measured: rng
        # 20000 poured to |y| 0.229 first, 0.143 the second time), so pour once, unused.
        env.reset_to_seed(seed=SEEDS[0])
        if config == "b":
            Layouts.narrow(env=env, half_y=B_HALF_Y)
            env.backend().reset_cubes()
        for seed in SEEDS:
            for layout in range(LAYOUTS):
                env.reset_to_seed(seed=seed)
                if config == "b":
                    Layouts.narrow(env=env, half_y=B_HALF_Y)
                steps = [Setups.skill(action=pick)]
                if layout or config == "b":
                    steps.append(Setups.reset_cubes(rng_seed=20_000 + 10 * seed + layout))
                reason = Setups.chain(*steps)(env=env)
                if reason is not None:
                    print(f"s{seed}-l{layout}: {reason}", flush=True)
                    continue
                state = StateCapture.capture(
                    env=env,
                    state_id=f"{config}-s{seed}-l{layout}",
                    family="gathersweep_poc",
                    seed=seed,
                    cases=[],
                    provenance=f"config {config}; seed {seed}; layout {layout}",
                )
                cubes = {
                    c: [float(v) for v in env.backend().core().get_object(c).get_pose()[0]]
                    for c in (f"cube_{i}" for i in range(5))
                }
                states.append({"state": state.model_dump(mode="json"), "cubes": cubes})
                print(state.state_id, {k: np.round(v[:2], 3).tolist() for k, v in cubes.items()})
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(states))
        env.close()


class Worker:
    @staticmethod
    def run_one(
        *,
        env: SweepOffShelf3DEnvironment,
        state: BenchmarkState,
        setting: dict[str, Any],
        steps_path: Path | None,
    ) -> dict[str, Any]:
        StateCapture.restore(env=env, state=state)
        controllers = env.controllers()
        shelf = controllers._skills  # noqa: SLF001
        assert shelf is not None
        targets = shelf.shelf_cubes()
        log = StepLog(env=env, frames=False)
        shelf.recorder = log
        controllers.clear_notes()
        started = time.monotonic()
        error = None
        try:
            controllers.gather_sweep(
                gathers=[tuple(g) for g in setting["gathers"]],
                sweep_lane=setting["sweep_lane"],
                sweep_angle=setting["sweep_angle"],
                stop=setting.get("stop", "front"),
                reach=setting.get("reach", "turn"),
                defer_reseat=setting.get("defer_reseat", False),
            )
        except ControllerFailure as exc:
            error = str(exc)[:400]
        except Exception as exc:  # noqa: BLE001
            error = f"harness {type(exc).__name__}: {exc}"[:400]
        finally:
            shelf.recorder = None
        core = env.backend().core()
        in_box = [c for c in targets if core.cube_in_box(c)]
        final = {
            c: [round(float(v), 4) for v in core.get_object(c).get_pose()[0]]
            for c in (f"cube_{i}" for i in range(5))
        }
        if steps_path is not None:
            steps_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                steps_path, qpos=np.asarray(log.qpos[::2], dtype=np.float32), every=2
            )
        return {
            "targets": len(targets),
            "in_box": len(in_box),
            "all_in": bool(targets) and len(in_box) == len(targets),
            "error": error,
            "phase": shelf.phase,
            "notes": [n.reason for n in controllers.notes()][-12:],
            "ticks": shelf.ticks,
            "wall": round(time.monotonic() - started, 1),
            "final": final,
        }

    @staticmethod
    def main(*, argv: list[str]) -> int:
        layouts_path, settings_path, out = Path(argv[0]), Path(argv[1]), Path(argv[2])
        shard, shards = int(argv[3]), int(argv[4])
        states = {
            s["state"]["state_id"]: BenchmarkState.model_validate(s["state"])
            for s in json.loads(layouts_path.read_text())
        }
        settings = json.loads(settings_path.read_text())
        results = out / f"results-{shard}.jsonl"
        out.mkdir(parents=True, exist_ok=True)
        done = set()
        if results.exists():
            done = {json.loads(line)["key"] for line in results.read_text().splitlines() if line}
        env = SweepOffShelf3DEnvironment(scene_bg=True)
        try:
            for index, setting in enumerate(settings):
                key = setting["key"]
                if index % shards != shard or key in done or setting["state_id"] not in states:
                    continue
                record = Worker.run_one(
                    env=env,
                    state=states[setting["state_id"]],
                    setting=setting,
                    steps_path=out / "steps" / f"{key}.npz",
                )
                with results.open("a") as stream:
                    stream.write(json.dumps({"key": key, **setting, **record}) + "\n")
                print(
                    f"[{shard}] {key}: {record['in_box']}/{record['targets']} "
                    f"{record['error']} ({record['wall']}s)",
                    flush=True,
                )
        finally:
            env.close()
        return 0


class Geometry:
    """Rigid-cube, no-physics, no-arm pre-filter (after the coordinator's
    workable-area model), on the exact lines `AngledLane.gather`/`plan` produce. Each
    cube is pushed independently (no cube-on-cube pushes); deliberately permissive: a
    cube anywhere along the head counts as pushed, and the box is widened by
    BOX_SLACK. A setting it rejects is counted as a failure without simulating."""

    FRONT_X = 1.373
    HEAD_HALF = 0.10
    DROP = 0.05
    BOX = (1.12, -0.14, 1.35, 0.14)
    BOX_SLACK = 0.01

    @staticmethod
    def push(
        *, c: np.ndarray, start: np.ndarray, end: np.ndarray, d: np.ndarray, n: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        r = c - start
        s, u = float(r @ d), float(r @ n)
        if abs(u) > Geometry.HEAD_HALF or s < 0.01:
            return c, False
        travel = float((end - start) @ d) - (s - 0.01)
        if travel <= 0:
            return c, False
        if d[0] < 0:
            to_edge = (c[0] - Geometry.FRONT_X) / (-d[0])
            if travel >= to_edge:
                return c + to_edge * d + Geometry.DROP * d, True
        return c + travel * d, False

    @staticmethod
    def in_box(*, p: np.ndarray) -> bool:
        x0, y0, x1, y1 = Geometry.BOX
        e = Geometry.BOX_SLACK
        return bool(x0 - e <= p[0] <= x1 + e and y0 - e <= p[1] <= y1 + e)

    @staticmethod
    def ok(*, cubes: list[np.ndarray], setting: dict[str, Any]) -> tuple[bool, str]:
        from hitl_pmp.environments.sweepoffshelf3d.scripted_skills import (
            GATHER_BAND_X,
            AngledLane,
            SkillFailed,
        )

        pos = [np.asarray(c[:2], dtype=float) for c in cubes]
        fallen = [False] * len(pos)
        try:
            for lane, angle in setting["gathers"]:
                g = AngledLane.gather(
                    lane=lane,
                    angle=angle,
                    front_x=Geometry.FRONT_X,
                    stop=setting.get("stop", "front"),
                    reach=setting.get("reach", "turn"),
                )
                if g is None:
                    continue
                for i, c in enumerate(pos):
                    if not fallen[i]:
                        pos[i], fallen[i] = Geometry.push(
                            c=c, start=g.start, end=g.end, d=g.direction, n=g.normal
                        )
            if any(f and not Geometry.in_box(p=p) for f, p in zip(fallen, pos, strict=True)):
                return False, "gather pushed a cube off, not into the box"
            sw = AngledLane.plan(
                cube_xy=[GATHER_BAND_X, setting["sweep_lane"]],
                offset=0.0,
                angle=setting["sweep_angle"],
                front_x=Geometry.FRONT_X,
            )
        except SkillFailed as exc:
            return False, f"plan: {exc}"
        for i, c in enumerate(pos):
            if fallen[i]:
                continue
            p, f = Geometry.push(c=c, start=sw.start, end=sw.end, d=sw.direction, n=sw.normal)
            if not f:
                return False, "a cube stays on the shelf"
            if not Geometry.in_box(p=p):
                return False, "a cube misses the box"
        return True, ""


class Render:
    """Replay a run's recorded qpos (every 2nd control step) in the lab2 scene from a
    camera above and behind the robot, looking down into the box and onto the shelf."""

    @staticmethod
    def main(*, layouts: Path, state_id: str, steps: Path, out: Path, title: str) -> None:
        import imageio
        import mujoco
        from PIL import Image, ImageDraw

        states = {s["state"]["state_id"]: s["state"] for s in json.loads(layouts.read_text())}
        env = SweepOffShelf3DEnvironment(scene_bg=True)
        StateCapture.restore(env=env, state=BenchmarkState.model_validate(states[state_id]))
        model, data = env.backend().model(), env.backend().data()
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), 720)
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), 540)
        renderer = mujoco.Renderer(model, height=540, width=720)
        # Left: from the robot's side into the cupboard (shelf and box). Right: straight
        # down over the box, so a cube landing inside it is visible.
        views = []
        for lookat, azimuth, elevation, distance in (
            ([1.40, 0.0, 0.22], 0.0, -40.0, 1.35),
            ([1.25, 0.0, 0.05], 0.0, -88.0, 0.95),
        ):
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = lookat
            cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
            views.append(cam)
        qpos = np.load(steps)["qpos"]
        frames = []
        for k, q in enumerate(qpos):
            data.qpos[:] = q
            mujoco.mj_forward(model, data)
            panels = []
            for cam in views:
                renderer.update_scene(data, camera=cam)
                panels.append(renderer.render())
            img = Image.fromarray(np.concatenate(panels, axis=1))
            draw = ImageDraw.Draw(img)
            draw.rectangle((0, 0, 1440, 26), fill=(0, 0, 0))
            draw.text((10, 7), f"{title}   t = {0.2 * k:5.1f} s", fill=(255, 255, 255))
            frames.append(np.asarray(img))
        out.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(
            out, frames + [frames[-1]] * 15, fps=15, codec="libx264", macro_block_size=8
        )
        renderer.close()
        env.close()


if __name__ == "__main__":
    if sys.argv[1] == "layouts":
        Layouts.build(config=sys.argv[2], out=Path(sys.argv[3]))
    elif sys.argv[1] == "run":
        sys.exit(Worker.main(argv=sys.argv[2:]))
    elif sys.argv[1] == "render":
        a = sys.argv[2:]
        Render.main(layouts=Path(a[0]), state_id=a[1], steps=Path(a[2]), out=Path(a[3]), title=a[4])
