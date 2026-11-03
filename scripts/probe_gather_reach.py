"""Scratch-kinematic reach probe for the planned GatherAndSweep gather strokes.

After a real PickScraper (seed 0), poses the measured held scraper along each
gather stroke (blade spanning world x, pushed along -y from beyond the rack's +y
edge, then along +y from beyond its -y edge) and asks, per candidate base pose,
whether the arm reaches every sampled stroke point with the existing IK, joint
segment and full-scraper collision checks. No learning run; nothing is executed.
"""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from hitl_pmp.environments.racktoserving3d.config import RackServingConfig
from hitl_pmp.environments.racktoserving3d.controllers import RackControllers
from hitl_pmp.environments.racktoserving3d.environment import RackServingEnvironment
from hitl_pmp.environments.racktoserving3d.skills import SKILL_IDS
from hitl_pmp.environments.sweepoffshelf3d.scripted_skills import SkillFailed

HOVER = 0.06
GATHER_OVERSHOOT = 0.03


class GatherGeometry:
    """Stroke endpoints and blade bodies, matching poc_gather_sweep.py's gather."""

    def __init__(self, *, backend, tool, tilt):
        rack, plate = backend.support(name="rack_0"), backend.plate_support()
        self.rack, self.plate = rack, plate
        self.xc = (rack.x_min + rack.x_max) / 2
        self.z = rack.top_z + 0.001
        stop = backend.config.dumpling_width + 0.0025
        self.strokes = {
            "g1_push_-y": (
                np.array([self.xc, rack.y_max + GATHER_OVERSHOOT, self.z]),
                np.array([self.xc, plate.center_y + stop, self.z]),
            ),
            "g2_push_+y": (
                np.array([self.xc, rack.y_min - GATHER_OVERSHOOT, self.z]),
                np.array([self.xc, plate.center_y - stop, self.z]),
            ),
        }
        self.tool, self.tilt = tool, tilt
        self.sweep_rotation = RackControllers.push_rotation(phi=0, tilt=tilt)

    def rotation(self, *, stroke, variant):
        """Rotate SweepRack's own -x body about z so it pushes along the stroke.

        Rz(+90) maps travel -x to -y; Rz(-90) maps it to +y. The lean relative to the
        travel direction is therefore exactly SweepRack's. ``flip`` additionally
        turns the scraper 180 deg about the axis that maps its occupied volume onto
        itself (swapping which handle end the hand holds); see ``flip_axis``.
        """
        yaw = 90 if stroke.startswith("g1") else -90
        body = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ self.sweep_rotation
        if variant == "flip":
            body = body @ self.flip
        return body

    def body(self, *, rotation, point):
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = point - self.tool.blade_edge(pose=pose).mean(axis=0)
        return pose

    def lean(self, *, rotation, travel):
        """Handle centre minus blade-edge centre, along the travel direction (m)."""
        pose = self.body(rotation=rotation, point=np.zeros(3))
        handle = pose[:3, :3] @ self.tool.model.geom_pos[self.tool.handle_geom] + pose[:3, 3]
        return float((handle - self.tool.blade_edge(pose=pose).mean(axis=0)) @ travel)

    def find_flip(self):
        """The body-axis half turn that keeps both boxes' world volume, if any."""
        tool, base = self.tool, self.sweep_rotation
        reference = self.volume(rotation=base)
        for axis in np.eye(3):
            turn = Rotation.from_rotvec(np.pi * axis).as_matrix()
            if np.allclose(self.volume(rotation=base @ turn), reference, atol=1e-6):
                self.flip = turn
                return axis
        del tool
        raise RuntimeError("no volume-preserving half turn found")

    def volume(self, *, rotation):
        tool, out = self.tool, []
        pose = self.body(rotation=rotation, point=np.zeros(3))
        for geom in (tool.head_geom, tool.handle_geom):
            center = pose[:3, :3] @ tool.model.geom_pos[geom] + pose[:3, 3]
            frame = pose[:3, :3] @ tool.geom_rotation(geom=geom)
            size = tool.model.geom_size[geom]
            corners = [center + frame @ (np.array(s) * size) for s in itertools.product((-1, 1), repeat=3)]
            out.append(np.array(sorted(map(tuple, np.round(corners, 6)))))
        return np.concatenate(out)


class Reach:
    def __init__(self, *, controllers):
        self.c = controllers
        self.shelf, self.tool = controllers.shelf, controllers.tool

    def solve(self, *, base, hand, seed, attempts=12):
        """One IK + full check; returns (arm, info) or (None, reason)."""
        shelf, tool = self.shelf, self.tool
        try:
            arm, _ = shelf.ik(
                position=hand[:3, 3],
                rotation=hand[:3, :3],
                base=base,
                holding=True,
                attempts=attempts,
                seed=seed,
            )
        except SkillFailed as error:
            return None, f"ik: {error}"
        achieved = shelf.site_at(base=base, arm=arm)
        residual = float(np.linalg.norm(achieved[:3, 3] - hand[:3, 3]))
        angle = tool.rotation_error(actual=achieved[:3, :3], target=hand[:3, :3])
        if residual > 0.008 or angle > 2.0:
            return None, f"ik residual {residual * 1000:.1f} mm / {angle:.1f} deg"
        try:
            tool.check_configuration(base=base, arm=arm, holding=True)
        except SkillFailed as error:
            return None, f"collision: {error}"
        food = self.robot_food_contacts()
        if food:
            return None, f"robot-food contact: {food[:3]}"
        return arm, {"residual_mm": residual * 1000, "angle_deg": angle}

    def robot_food_contacts(self):
        """Non-scraper robot geoms touching food in the scratch kinematics just checked."""
        shelf, backend = self.shelf, self.c.backend
        food = set().union(*(backend.body_geoms(name=name) for name in backend.cube_names))
        d, names = shelf.ik_data, []
        for contact in d.contact[: d.ncon]:
            pair = {int(contact.geom1), int(contact.geom2)}
            if contact.dist <= 0 and pair & shelf.robot_geoms and pair & food:
                names.append(sorted(shelf.model.geom(g).name for g in pair))
        return names

    def vertical(self, *, base, hand, arm, rise, descend):
        """1 cm Cartesian steps between the stroke pose and ``rise`` above it, as tool.line."""
        arms = [arm]
        for height in np.arange(0.01, rise + 1e-9, 0.01):
            target = hand.copy()
            target[2, 3] += height
            nxt, why = self.solve(base=base, hand=target, seed=arms[-1])
            if nxt is None:
                return f"+{height:.2f} m: {why}"
            arms.append(nxt)
        if descend:
            arms = arms[::-1]
        for first, second in zip(arms, arms[1:], strict=False):
            why = self.segment(base=base, start=first, target=second)
            if why is not None:
                return f"segment: {why}"
        return None

    def segment(self, *, base, start, target):
        try:
            self.tool.check_arm_segment(start=start, target=target, base=base, holding=True)
        except SkillFailed as error:
            return str(error)
        jump = float(np.max(np.abs((target - start + np.pi) % (2 * np.pi) - np.pi)))
        if jump > 0.6:
            return f"IK branch jump {jump:.2f} rad"
        return None


def stroke_points(*, start, end, spacing):
    count = max(2, int(np.ceil(np.linalg.norm(end - start) / spacing)) + 1)
    hover = start + [0, 0, HOVER]
    lift = end + [0, 0, HOVER]
    labels = ["hover_start", *[f"stroke_{i}" for i in range(count)], "lift_end"]
    points = [hover, *np.linspace(start, end, count), lift]
    return labels, points


def candidate_bases(*, config):
    rear = config.counter_x_max + 0.35
    side = config.counter_y_max + 0.35
    bases = []
    for x, y, dyaw in itertools.product(
        (rear - 0.10, rear, rear + 0.10), (-0.30, -0.15, 0, 0.15, 0.30), (-0.6, -0.3, 0, 0.3, 0.6)
    ):
        bases.append(("rear", [x, y, np.pi + dyaw]))
    for sign in (1, -1):
        name = "side_+y" if sign > 0 else "side_-y"
        for x, d, dyaw in itertools.product(
            (1.20, 1.35, 1.50, 1.65, 1.80), (side - 0.05, side, side + 0.10), (-0.6, -0.3, 0, 0.3, 0.6)
        ):
            bases.append((name, [x, sign * d, -sign * np.pi / 2 + dyaw]))
    for sx, sy in itertools.product((1,), (1, -1)):
        for offset, dyaw in itertools.product((0.0, 0.10), (-0.3, 0, 0.3)):
            x, y = rear + offset, sy * (side + offset)
            heading = np.arctan2(config.rack_center_y - y, config.rack_center_x - x)
            bases.append((f"corner_rear_{'+' if sy > 0 else '-'}y", [x, y, heading + dyaw]))
            x = config.counter_x_min - 0.35 - offset
            heading = np.arctan2(config.rack_center_y - y, config.rack_center_x - x)
            bases.append((f"corner_front_{'+' if sy > 0 else '-'}y", [x, y, heading + dyaw]))
    front = config.counter_x_min - 0.35
    for x, y, dyaw in itertools.product((front - 0.05, front), (-0.15, 0, 0.15), (-0.3, 0, 0.3)):
        bases.append(("front", [x, y, dyaw]))
    return bases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spacing", type=float, default=0.01)
    parser.add_argument("--restarts", type=int, default=6, help="random first-point seeds")
    parser.add_argument("--deep-coarse", type=int, default=0, help="extra random seeds per screen")
    parser.add_argument("--limit", type=int, default=None, help="first N candidate bases only")
    parser.add_argument("--families", nargs="*", default=None)
    parser.add_argument("--bases", nargs="*", type=float, default=None, help="explicit x y th ...")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a fresh evidence file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    config = RackServingConfig(cooling_seconds=0)
    env = RackServingEnvironment(config=config, skill_step_limit=3500)
    rows = []

    def record(row):
        rows.append(row)
        print(json.dumps(row), flush=True)
        args.output.write_text(json.dumps(rows, indent=1) + "\n")

    try:
        env.reset_to_seed(seed=0)
        env.take_action(action=np.array([SKILL_IDS["PickScraper"], 0, 0.0, 0.0]))
        backend, controllers = env.backend(), env.rack_controllers()
        shelf, tool = controllers.shelf, controllers.tool
        record({"pickup_error": env.last_skill_error(), "held": backend.held(name="wiper_0")})
        if not backend.held(name="wiper_0"):
            return
        shelf.in_hand = np.linalg.inv(shelf.site_pose()) @ tool.wiper_pose()
        rack = backend.support(name="rack_0")
        tool.top, tool.front = rack.top_z, rack.x_min
        geometry = GatherGeometry(backend=backend, tool=tool, tilt=config.scraper_tilt_degrees)
        flip_axis = geometry.find_flip()
        sweep_lean = geometry.lean(rotation=geometry.sweep_rotation, travel=np.array([-1.0, 0, 0]))
        info = {
            "in_hand": shelf.in_hand.tolist(),
            "flip_body_axis": flip_axis.tolist(),
            "sweep_lean_along_travel_m": sweep_lean,
            "strokes": {k: [v[0].tolist(), v[1].tolist()] for k, v in geometry.strokes.items()},
            "rack": rack.model_dump(),
            "plate_center_y": geometry.plate.center_y,
        }
        for stroke in geometry.strokes:
            travel = np.array([0, -1.0 if stroke.startswith("g1") else 1.0, 0])
            for variant in ("base", "flip"):
                rotation = geometry.rotation(stroke=stroke, variant=variant)
                edge = tool.blade_edge(pose=geometry.body(rotation=rotation, point=np.zeros(3)))
                info[f"{stroke}/{variant}"] = {
                    "lean_along_travel_m": geometry.lean(rotation=rotation, travel=travel),
                    "blade_axis_world": (edge[1] - edge[0]).round(4).tolist(),
                }
        record({"info": info})
        reach = Reach(controllers=controllers)
        rng = np.random.default_rng(0)
        bases = candidate_bases(config=config)
        if args.families:
            bases = [b for b in bases if b[0] in args.families]
        if args.bases:
            bases = [("explicit", args.bases[i : i + 3]) for i in range(0, len(args.bases), 3)]
        if args.limit:
            bases = bases[: args.limit]
        home = shelf.home_arm.copy()
        for family, base in bases:
            base = np.asarray(base, dtype=float)
            began = time.monotonic()
            try:
                tool.check_configuration(base=base, arm=home, holding=True)
                base_ok = None
            except SkillFailed as error:
                base_ok = str(error)
            for stroke, (start, end) in geometry.strokes.items():
                for variant in ("base", "flip"):
                    rotation = geometry.rotation(stroke=stroke, variant=variant)
                    labels, points = stroke_points(start=start, end=end, spacing=args.spacing)
                    hands = [
                        geometry.body(rotation=rotation, point=p) @ np.linalg.inv(shelf.in_hand)
                        for p in points
                    ]
                    row = {
                        "family": family,
                        "base": base.round(4).tolist(),
                        "stroke": stroke,
                        "variant": variant,
                        "points": len(points),
                        "base_at_home_arm": base_ok,
                    }
                    # Coarse screen: start, middle and end independently.
                    coarse = []
                    for index in (1, len(points) // 2, len(points) - 2):
                        arm, why = reach.solve(base=base, hand=hands[index], seed=home)
                        for _ in range(args.deep_coarse if arm is None else 0):
                            arm, _ = reach.solve(
                                base=base, hand=hands[index], seed=rng.uniform(-np.pi, np.pi, 7)
                            )
                            if arm is not None:
                                break
                        coarse.append(None if arm is not None else why)
                    row["coarse_failures"] = coarse
                    best = None
                    if all(f is None for f in coarse):
                        seeds = [home, *[rng.uniform(-np.pi, np.pi, 7) for _ in range(args.restarts)]]
                        first_failures = []
                        stroke_count = len(points) - 2
                        for seed in seeds:
                            arm, why = reach.solve(base=base, hand=hands[1], seed=seed)
                            if arm is None:
                                first_failures.append(why)
                                continue
                            chain, ok, failure = [arm], 1, None
                            for index in range(2, len(points) - 1):
                                nxt, why = reach.solve(base=base, hand=hands[index], seed=chain[-1])
                                if nxt is None:
                                    failure = f"{labels[index]}: {why}"
                                    break
                                seg = reach.segment(base=base, start=chain[-1], target=nxt)
                                if seg is not None:
                                    failure = f"{labels[index]} segment: {seg}"
                                    break
                                chain.append(nxt)
                                ok += 1
                            if best is None or ok > best["reached"]:
                                best = {"reached": ok, "failure": failure, "chain": chain}
                            if ok == stroke_count:
                                break
                        if best is None:
                            row["chain_failure"] = f"{labels[1]}: {first_failures[:2]}"
                    stroke_count = len(points) - 2
                    row["reached"] = 0 if best is None else best["reached"]
                    row["reached_of"] = f"{row['reached']}/{stroke_count}"
                    if best is not None:
                        chain = best["chain"]
                        row["chain_failure"] = best["failure"]
                        row["arm_start"] = chain[0].round(4).tolist()
                        row["arm_end"] = chain[-1].round(4).tolist()
                        if best["reached"] == stroke_count:
                            row["hover_failure"] = reach.vertical(
                                base=base, hand=hands[1], arm=chain[0], rise=HOVER, descend=True
                            )
                            row["lift_failure"] = reach.vertical(
                                base=base, hand=hands[-2], arm=chain[-1], rise=HOVER, descend=False
                            )
                            row["arms"] = [a.round(4).tolist() for a in chain]
                    row["seconds"] = round(time.monotonic() - began, 2)
                    record(row)
    finally:
        env.close()


if __name__ == "__main__":
    main()
