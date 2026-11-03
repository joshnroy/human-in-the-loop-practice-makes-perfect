"""Execute the planned GatherAndSweep gather strokes with the real controller loop.

Seed 0, food present. PickScraper is the shipped skill; each gather stroke is a
probe-local controller built only from RackControllers/RackScraper primitives
(approach_surface, move_tool, tool.ik + tool.step at SWEEP_SPEED_M_S), so the arm,
not a pose write, moves the scraper. Optionally runs the shipped SweepRack(0, 0)
afterwards to exercise the transition. Probe only: nothing here is a skill.
"""

import argparse
import json
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hitl_pmp.environments.racktoserving3d.config import RackServingConfig
from hitl_pmp.environments.racktoserving3d.environment import RackServingEnvironment
from hitl_pmp.environments.racktoserving3d.skills import SKILL_IDS, SWEEP_SPEED_M_S
from hitl_pmp.environments.sweepoffshelf3d.scripted_skills import SkillFailed
from scripts.probe_gather_reach import GatherGeometry

VIEW = 432


def main():
    import mujoco

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--g1-base", nargs=3, type=float, required=True)
    parser.add_argument("--g2-base", nargs=3, type=float, required=True)
    parser.add_argument("--via", nargs="*", type=float, default=[], help="base waypoints g1->g2")
    parser.add_argument("--g1-via", nargs="*", type=float, default=[], help="waypoints pick->g1")
    parser.add_argument("--variant", choices=("base", "flip"), default="base")
    parser.add_argument("--sweep", action="store_true", help="then run shipped SweepRack(0, 0)")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--plain-scene", action="store_true")
    parser.add_argument("--caption", default="")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output directory")
    args.output.mkdir(parents=True)
    config = RackServingConfig(cooling_seconds=0)
    env = RackServingEnvironment(
        config=config, scene_bg=not args.plain_scene, skill_step_limit=6000
    )
    report = {"args": {k: str(v) for k, v in vars(args).items()}, "phases": []}
    renderer = writer = phase_writer = None
    label = "initial"
    ticks = 0
    trace = []
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)

    def save():
        (args.output / "report.json").write_text(json.dumps(report, indent=1) + "\n")

    try:
        env.reset_to_seed(seed=0)
        backend = env.backend()
        model, data = backend.model(), backend.data()
        controllers = env.rack_controllers()
        shelf, tool = controllers.shelf, controllers.tool
        cameras = []
        for lookat, distance, azimuth, elevation in (
            ([1.45, 0.0, 0.95], 2.1, 35, -38),
            ([1.55, 0.0, 0.9], 2.6, 180, -89.5),
            ([1.45, 0.0, 0.92], 0.75, 180, -89.5),
        ):
            camera = mujoco.MjvCamera()
            camera.lookat[:] = lookat
            camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
            cameras.append(camera)
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, VIEW)
        model.vis.global_.offheight = max(model.vis.global_.offheight, VIEW)
        if not args.no_video:
            renderer = mujoco.Renderer(model, height=VIEW, width=VIEW)
            writer = imageio.get_writer(
                str(args.output / "gather.mp4"),
                fps=10,
                codec="libx264",
                quality=7,
                ffmpeg_params=["-threads", "1"],
            )

        def frame(repeat=1):
            if writer is None:
                return None
            views = []
            for camera in cameras:
                renderer.update_scene(data, camera=camera)
                views.append(renderer.render().copy())
            canvas = Image.new("RGB", (3 * VIEW, VIEW + 48), "#111827")
            canvas.paste(Image.fromarray(np.concatenate(views, axis=1)), (0, 48))
            draw = ImageDraw.Draw(canvas)
            draw.text((8, 4), f"GATHER REACH PROBE | {args.caption}"[:150], font=font, fill="white")
            locations = [backend.location(name=name) for name in backend.cube_names]
            draw.text(
                (8, 26),
                f"{label[:60]} | tick {ticks} | t={data.time:.1f}s | rack "
                f"{locations.count('OnRack')}/5 plate {locations.count('OnTray')}/5 | "
                "oblique | top | top close-up (arm-driven, no pose writes)",
                font=font,
                fill="#fbbf24",
            )
            pixels = np.asarray(canvas)
            for _ in range(repeat):
                writer.append_data(pixels)
                if phase_writer is not None:
                    phase_writer.append_data(pixels)
            return pixels

        def on_tick():
            nonlocal ticks
            ticks += 1
            trace.append({
                "tick": ticks,
                "label": label,
                "arm": data.qpos[shelf.qa].round(5).tolist(),
                "base": data.qpos[shelf.ba].round(5).tolist(),
                "site": shelf.site_pose()[:3, 3].round(5).tolist(),
                "wiper": shelf.wiper_pose()[:3, 3].round(5).tolist(),
                "held": bool(shelf.pads_hold_wiper()),
            })
            frame()

        frame(repeat=10)
        backend.set_tick_observer(observer=on_tick)

        def foods():
            return {
                name: {
                    "position": np.asarray(backend.core().get_object(name).get_pose()[0])
                    .round(4)
                    .tolist(),
                    "location": backend.location(name=name),
                }
                for name in backend.cube_names
            }

        def phase(name, function):
            nonlocal label, phase_writer
            label = name
            if writer is not None:
                phase_writer = imageio.get_writer(
                    str(args.output / f"phase-{name.replace('(', '-').replace(')', '').replace(',', '-')}.mp4"),
                    fps=10,
                    codec="libx264",
                    quality=7,
                    ffmpeg_params=["-threads", "1"],
                )
            began, tick0, sim0 = time.monotonic(), ticks, float(data.time)
            error = None
            try:
                function()
            except SkillFailed as failure:
                error = str(failure)
            row = {
                "phase": name,
                "error": error,
                "wall_seconds": round(time.monotonic() - began, 1),
                "sim_seconds": round(float(data.time) - sim0, 2),
                "ticks": ticks - tick0,
                "foods": foods(),
                "base": data.qpos[shelf.ba].round(4).tolist(),
                "arm": data.qpos[shelf.qa].round(4).tolist(),
                "held": backend.held(name="wiper_0"),
            }
            row.update(extra.pop(name, {}))
            report["phases"].append(row)
            save()
            print(json.dumps({k: row[k] for k in row if k != "foods"}), flush=True)
            if error:
                label = f"{name} FAILED: {error}"
            frame(repeat=10)
            if phase_writer is not None:
                phase_writer.close()
                phase_writer = None
            return error is None

        extra = {}
        report["initial_foods"] = foods()

        def pick():
            env.take_action(action=np.array([SKILL_IDS["PickScraper"], 0, 0.0, 0.0]))
            if env.last_skill_error():
                raise SkillFailed(env.last_skill_error())

        if not phase("PickScraper", pick):
            return
        rack = backend.support(name="rack_0")
        geometry = GatherGeometry(backend=backend, tool=tool, tilt=config.scraper_tilt_degrees)
        geometry.find_flip()
        rack_pose = np.asarray(backend.core().get_object("rack_0").get_pose()[0]).copy()

        def gather(stroke, base, via):
            start, end = geometry.strokes[stroke]
            direction = (end - start) / np.linalg.norm(end - start)
            length = float(np.linalg.norm(end - start))
            rotation = geometry.rotation(stroke=stroke, variant=args.variant)
            metrics = {"max_rack_displacement_m": 0.0, "robot_food_contact_ticks": 0}
            extra[stroke] = metrics
            with controllers.feedback():
                tool.require_held(label=f"{stroke}_start")
                shelf.in_hand = np.linalg.inv(shelf.site_pose()) @ tool.wiper_pose()
                tool.top, tool.front = rack.top_z, rack.x_min
                body = geometry.body(rotation=rotation, point=start)
                target = body @ np.linalg.inv(shelf.in_hand)
                here = shelf.site_pose()
                carry_z = max(here[2, 3], target[2, 3] + 0.06)
                tool.line(
                    position=np.r_[here[:2, 3], carry_z],
                    rotation=here[:3, :3],
                    label=f"{stroke}_raise",
                    holding=True,
                )
                for index in range(0, len(via), 3):
                    tool.move_base(target=np.asarray(via[index : index + 3]), label=f"{stroke}_via")
                base = np.asarray(base, dtype=float)
                if np.max(np.abs(base - data.qpos[shelf.ba])) > 0.003:
                    controllers.approach_surface(
                        position=np.r_[target[:2, 3], carry_z],
                        rotation=target[:3, :3],
                        base=base,
                        label=stroke,
                        holding=True,
                    )
                else:
                    tool.line(
                        position=np.r_[target[:2, 3], carry_z],
                        rotation=target[:3, :3],
                        label=f"{stroke}_hover",
                        holding=True,
                    )
                hover = body.copy()
                hover[2, 3] += carry_z - target[2, 3]
                controllers.move_tool(body=hover, label=f"{stroke}_level")
                for height in np.linspace(carry_z - target[2, 3], 0, 7)[1:]:
                    lower = body.copy()
                    lower[2, 3] += height
                    controllers.move_tool(body=lower, label=f"{stroke}_lower")
                food_geoms = set().union(
                    *(backend.body_geoms(name=name) for name in backend.cube_names)
                )
                arm = shelf.data.qpos[shelf.qa].copy()
                distance = 0.0
                push_began = time.monotonic()
                push_sim = float(data.time)
                for _ in range(int(length / (SWEEP_SPEED_M_S * 0.1)) * 4 + 100):
                    live = np.asarray(backend.core().get_object("rack_0").get_pose()[0])
                    displacement = float(np.linalg.norm(live - rack_pose))
                    metrics["max_rack_displacement_m"] = max(
                        metrics["max_rack_displacement_m"], displacement
                    )
                    if displacement > 0.015:
                        raise SkillFailed("rack moved more than 15 mm")
                    if not backend.held(name="wiper_0"):
                        raise SkillFailed("scraper lost during gather")
                    actual = float((tool.blade_edge().mean(axis=0) - start) @ direction)
                    if distance - actual < 0.015:
                        distance = min(length, distance + SWEEP_SPEED_M_S * 0.1)
                    desired = body.copy()
                    desired[:3, 3] += distance * direction
                    waypoint = controllers.hand_for_tool(body=desired)
                    shelf.base_target = base.copy()
                    arm = tool.ik(
                        position=waypoint[:3, 3], rotation=waypoint[:3, :3], holding=True, seed=arm
                    )
                    tool.step(arm=arm, label=f"{stroke}_push")
                    for contact in data.contact[: data.ncon]:
                        pair = {int(contact.geom1), int(contact.geom2)}
                        if pair & shelf.robot_geoms and pair & food_geoms:
                            metrics["robot_food_contact_ticks"] += 1
                            break
                    if distance >= length and distance - actual < 0.01:
                        break
                else:
                    raise SkillFailed("gather stalled")
                metrics["push_wall_seconds"] = round(time.monotonic() - push_began, 1)
                metrics["push_sim_seconds"] = round(float(data.time) - push_sim, 2)
                metrics["blade_end"] = tool.blade_edge().mean(axis=0).round(4).tolist()
                metrics["blade_end_error_m"] = float(
                    np.linalg.norm(tool.blade_edge().mean(axis=0) - end)
                )
                lifted = tool.wiper_pose().copy()
                lifted[2, 3] += 0.06
                controllers.move_tool(body=lifted, label=f"{stroke}_lift")

        ok = phase("g1_push_-y", lambda: gather("g1_push_-y", args.g1_base, args.g1_via))
        if ok:
            ok = phase("g2_push_+y", lambda: gather("g2_push_+y", args.g2_base, args.via))
        if ok and args.sweep:

            def sweep():
                env.take_action(action=np.array([SKILL_IDS["SweepRack"], 0, 0.0, 0.0]))
                if env.last_skill_error():
                    raise SkillFailed(env.last_skill_error())

            phase("SweepRack(0,0)", sweep)
        report["served"] = f"{sum(backend.settled_on_tray(name=n) for n in backend.cube_names)}/5"
    finally:
        save()
        (args.output / "trace.json").write_text(json.dumps(trace) + "\n")
        env.backend().set_tick_observer(observer=None)
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()
        env.close()


if __name__ == "__main__":
    main()
