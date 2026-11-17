"""Run each `--two-routes` route once per scene seed, count what it serves, and film one.

A route is PickScraper, then Sweep3; or PickScraper, Gather, then Sweep5, at the
nominal (s, delta, d) the rack oracle uses. Each episode reports every skill's error
(if any), the dumplings on the plate after the sweep, and whether the sweep served
(`RackRoutes.served`). `--render-seeds` films those seeds' episodes in full motion, in the
lab2 room, one frame per `motion_stride()` control steps at `MOTION_FPS`::

    scripts/with_env.sh python scripts/measure_serving_routes.py \\
        --route chain --seeds 0 1 2 --render-seeds 0 --output-dir <dir>
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from hitl_pmp.core.renderer.renderer import VideoStream
from hitl_pmp.environments.racktoserving3d.config import RackServingConfig
from hitl_pmp.environments.racktoserving3d.environment import RackServingEnvironment
from hitl_pmp.environments.racktoserving3d.recording import RackServingReplayRenderer
from hitl_pmp.environments.racktoserving3d.routes import RackRoutes
from hitl_pmp.environments.racktoserving3d.skill_provider import RackServingOracle
from hitl_pmp.environments.racktoserving3d.skills import SKILL_IDS

ROUTES = {"sweep3": ("PickScraper", "Sweep3"), "chain": ("PickScraper", "Gather", "Sweep5")}


class ServingRouteEpisode:
    @staticmethod
    def action(*, skill: str) -> np.ndarray:
        s, delta, d = RackServingOracle.NOMINAL_GATHER_AND_SWEEP
        params = {"Gather": (s, delta, 0.0), "Sweep3": (0.0, 0.0, d), "Sweep5": (0.0, 0.0, d)}
        return np.array([SKILL_IDS[skill], 0.0, *params.get(skill, (0.0, 0.0, 0.0))])

    @staticmethod
    def run(*, route: str, seed: int, video: Path | None) -> dict[str, object]:
        env = RackServingEnvironment(config=RackServingConfig(), two_routes=True)
        env.reset_to_seed(seed=seed)
        backend = env.backend()
        stream: VideoStream | None = None
        if video is not None:
            renderer = RackServingReplayRenderer(
                scene={**env.config.model_dump(mode="json"), "canonical_seed": seed},
                scene_bg=True,
            )
            stream = VideoStream(output_path=video, fps=RackServingReplayRenderer.MOTION_FPS)
            stride, ticks = RackServingReplayRenderer.motion_stride(), [0]

            def capture() -> None:
                if ticks[0] % stride == 0:
                    stream.append(frame=renderer.show(state=backend.motion_state()))
                ticks[0] += 1

            stream.append(frame=renderer.show(state=backend.motion_state()))
            backend.set_tick_observer(observer=capture)
        start = time.monotonic()
        steps = []
        try:
            for skill in ROUTES[route]:
                env.take_action(action=ServingRouteEpisode.action(skill=skill))
                atoms = env.get_current_state().abstract_atoms
                steps.append({
                    "skill": skill,
                    "error": env.last_skill_error(),
                    "gathered": ("Gathered", ()) in atoms,
                })
                if env.last_skill_error() is not None:
                    break
        finally:
            backend.set_tick_observer(observer=None)
            if stream is not None:
                stream.close()
        locations = [backend.location(name=name) for name in backend.cube_names]
        result = {
            "route": route,
            "seed": seed,
            "steps": steps,
            "locations": locations,
            "on_plate": sum(location == "OnTray" for location in locations),
            "served": RackRoutes.served(locations=locations),
            "task_succeeded": env.task_succeeded(),
            "seconds": time.monotonic() - start,
            "frames": None if stream is None else stream.frames_written,
        }
        env.close()
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", choices=sorted(ROUTES), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--render-seeds", type=int, nargs="*", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        video = (
            args.output_dir / f"serving-route-{args.route}-seed{seed}.mp4"
            if seed in args.render_seeds
            else None
        )
        result = ServingRouteEpisode.run(route=args.route, seed=seed, video=video)
        print(json.dumps(result), flush=True)
        with (args.output_dir / f"{args.route}.jsonl").open("a") as handle:
            handle.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
