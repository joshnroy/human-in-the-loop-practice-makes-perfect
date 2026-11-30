"""PickWiper / PlaceWiper for the upright wiper on the table (table PoC). Local only.

    python scripts/gathersweep_pickwiper_poc.py reach  <out_dir> <handle_cm>
    python scripts/gathersweep_pickwiper_poc.py trials <out_dir> <handle_cm> <seeds> [render]

Run it with `agent-a5a1b704599fae7bb/scripts/with_env.sh`, so the library and the local
`SweepOffShelf3D-o5-table_upright_h{8,11}` task JSONs come from that worktree.

Rest pose (Josh, 2026-10-25): the wiper lies on its back on the table, blade flat, the
handle level and pointing out over the robot-side table edge (-x), overhanging it, away
from the box and the cube lanes. The overhang lets the lower pad go below the handle.

The grasp is the `coax:<cm>` grip of `gathersweep_upright45_poc` -- the same hand pose
in the wiper's frame: approach along the handle axis from beyond its free end, pads
closing across the handle in the plane of the tilt, the grasp point 1 cm below the free
end. At rest that approach is level (+x) with the pads above and below the handle.

PickWiper: approach end-on, check the hand pose (orientation < 5 deg off, grasp point
within 5 mm of the pinch site) before closing, close, lift, then turn the hand 45 deg
about the pinch site into the coax sweep orientation. PlaceWiper is the reverse.

From another script (the scene already reset, e.g. by `Upright45`):

    pw = PickPlaceWiper(env=env, handle_cm=8)       # env: SweepOffShelf3DEnvironment
    pw.put_wiper_at_rest()                          # optional: spawn it at the rest pose
    res = pw.pick_wiper()                           # res["success"]; hand now pw.R_sweep
    ...                                             # sweep with hand rotation pw.R_sweep
    res = pw.place_wiper()                          # back to the rest pose, pads open
"""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from hitl_pmp.environments.sweepoffshelf3d.environment import SweepOffShelf3DEnvironment
from hitl_pmp.environments.sweepoffshelf3d.skill_benchmark.runner import StepLog

CUBES = tuple(f"cube_{i}" for i in range(5))
TILT = 45.0
# Free end of the handle past the table's front edge (m). Measured: the closing gripper
# touches the board below ~5.3 cm of overhang (the pads advance as they close, so the
# 3.95 cm static estimate -- 2.95 cm pad reach + 1 cm grasp inset -- was wrong), and the
# h8 wiper's centre of mass is 6.75 cm from the free end, so it tips off beyond that.
# Contact was seen at 5.31 cm (yaw -3.6 deg) and below, none at 5.29 cm with ~0 yaw
# nor at >= 5.37 cm. 5.9 cm keeps the +-1 cm perturbations mostly clear of it.
OVERHANG = 0.059
REST_Y = -0.38
PICK_BASE = np.array([0.60, -0.38, 0.0])
PRE = 0.10  # pre-grasp stand-off along the approach (m)
LIFT = 0.12  # lift after closing, before the tilt (m)
PLACE_CLEAR = 0.002  # handle bottom over the board when the pads open (m)
# Sweep orientation of the wiper body (as `gathersweep_upright45_poc.BODY_R`): blade
# along y, handle leaning 45 deg toward the robot.
BODY_SWEEP = (
    Rotation.from_euler("y", -TILT, degrees=True).as_matrix()
    @ Rotation.from_euler("z", 90, degrees=True).as_matrix()
)
# ... and lying on its back: the same, turned a further 45 deg about world y.
BODY_REST = Rotation.from_euler("y", -TILT, degrees=True).as_matrix() @ BODY_SWEEP


def coax_hand(*, body: np.ndarray, cm: float) -> tuple[np.ndarray, np.ndarray]:
    """`gathersweep_upright45_poc.hand_frame("coax:<cm>")` for a wiper body rotation:
    (hand rotation in world, grasp point in the wiper body frame)."""
    u = body[:, 2]
    approach = -u
    closing = np.cross(u, body[:, 0])
    closing /= np.linalg.norm(closing)
    return (
        np.column_stack([closing, np.cross(approach, closing), approach]),
        np.array([0.0, 0.0, 0.03 + cm / 100.0]),
    )


class Unreachable(RuntimeError):
    """The hand is not where the grasp needs it (orientation or grasp point)."""


class IKJump(RuntimeError):
    """A Cartesian waypoint has no IK solution on the current branch."""


class Trace(StepLog):
    def __init__(self, *, env: SweepOffShelf3DEnvironment, owner: "PickPlaceWiper") -> None:
        super().__init__(env=env, frames=False)
        self.owner = owner

    def on_step(self, *, skills: object, label: str) -> None:
        super().on_step(skills=skills, label=label)
        self.owner.trace_step()


class PickPlaceWiper:
    def __init__(
        self, *, env: SweepOffShelf3DEnvironment, handle_cm: int, rest_y: float = REST_Y,
        base: np.ndarray = PICK_BASE, overhang: float = OVERHANG,
    ) -> None:
        self.overhang = overhang
        self.env = env
        self.h = handle_cm / 100.0
        self.cm = handle_cm - 1  # grasp 1 cm below the free end, as coax:7 / coax:10
        self.rest_y = rest_y
        self.base = np.asarray(base, dtype=float)
        self.backend = env.backend()
        self.core = self.backend.core()
        self.m, self.d = self.backend.model(), self.backend.data()
        self.sh = env.controllers()._skills  # noqa: SLF001
        self.top = float(self.sh.board[1])
        self.front = float(self.sh.front_x)
        # The grasp, fixed in the wiper's frame: exactly the coax sweep grasp.
        self.R_sweep, self.point = coax_hand(body=BODY_SWEEP, cm=self.cm)
        self.hand_in_body = BODY_SWEEP.T @ self.R_sweep
        self.pad_bodies = [self.m.body(f"robot_{s}_pad").id for s in ("left", "right")]
        self.wiper_geoms = set(self.sh.wiper_geoms)
        self.cube_geoms = {
            g
            for g in range(self.m.ngeom)
            if self.m.body(int(self.m.geom_bodyid[g])).name.startswith("cube_")
        }
        self.wiper_dof = int(self.m.jnt_dofadr[self.m.body_jntadr[self.sh.wiper_body]])
        self.phase = "start"
        self.skill = ""
        self.cmd: tuple[np.ndarray, np.ndarray] | None = None
        self.trace: list[dict] = []
        self.log = Trace(env=env, owner=self)
        self.sh.recorder = self.log
        self.marks: list[tuple[int, str]] = []

    # --- geometry ----------------------------------------------------------

    def rest_pose(self, *, dx: float = 0.0, dy: float = 0.0, dyaw: float = 0.0) -> np.ndarray:
        """World pose of the wiper body at rest, perturbed by (dx, dy m, yaw deg about
        the body origin, the blade's bottom centre)."""
        rot = Rotation.from_euler("z", dyaw, degrees=True).as_matrix() @ BODY_REST
        pose = np.eye(4)
        pose[:3, :3] = rot
        end_x = self.front - self.overhang
        pose[:3, 3] = [end_x + 0.03 + self.h + dx, self.rest_y + dy, self.top + 0.0075]
        return pose

    def wiper_pose(self) -> np.ndarray:
        return self.sh.wiper_pose()

    def grasp_world(self, *, pose: np.ndarray | None = None) -> np.ndarray:
        w = self.wiper_pose() if pose is None else pose
        return w[:3, :3] @ self.point + w[:3, 3]

    def handle_end(self) -> np.ndarray:
        w = self.wiper_pose()
        return w[:3, :3] @ np.array([0.0, 0.0, 0.03 + self.h]) + w[:3, 3]

    def grasp_in_site(self) -> np.ndarray:
        rot = self.d.site_xmat[self.sh.site].reshape(3, 3)
        return rot.T @ (self.grasp_world() - self.d.site_xpos[self.sh.site])

    def site_errors(self) -> tuple[float, float]:
        if self.cmd is None:
            return float("nan"), float("nan")
        pos, rot = self.cmd
        here = self.d.site_xmat[self.sh.site].reshape(3, 3)
        deg = float(np.rad2deg(Rotation.from_matrix(here.T @ rot).magnitude()))
        return float(np.linalg.norm(self.d.site_xpos[self.sh.site] - pos) * 1000), deg

    def tilt_deg(self) -> float:
        """Handle angle from vertical."""
        u = self.wiper_pose()[:3, 2]
        return float(np.rad2deg(np.arccos(np.clip(u[2], -1, 1))))

    def contacts(self) -> dict[str, int]:
        out = {"wiper_table": 0, "wiper_cube": 0, "robot_table": 0, "robot_cube": 0,
               "wiper_box": 0, "pad_wiper": 0, "robot_nonpad_wiper": 0}
        sh = self.sh
        for con in self.d.contact[: self.d.ncon]:
            a, b = int(con.geom1), int(con.geom2)
            for x, y in ((a, b), (b, a)):
                if x in self.wiper_geoms:
                    if y in sh.cupboard_geoms:
                        out["wiper_table"] += 1
                    elif y in self.cube_geoms:
                        out["wiper_cube"] += 1
                    elif y in sh.box_geoms:
                        out["wiper_box"] += 1
                    elif y in sh.pad_geoms:
                        out["pad_wiper"] += 1
                    elif y in sh.robot_geoms:
                        out["robot_nonpad_wiper"] += 1
                if x in sh.robot_geoms:
                    if y in sh.cupboard_geoms:
                        out["robot_table"] += 1
                    elif y in self.cube_geoms:
                        out["robot_cube"] += 1
        return out

    def trace_step(self) -> None:
        mm, deg = self.site_errors()
        rot = self.d.site_xmat[self.sh.site].reshape(3, 3)

        def r4(v: Any) -> list[float]:
            return [round(float(x), 4) for x in v]

        self.trace.append({
            "step": len(self.trace),
            "skill": self.skill,
            "phase": self.phase,
            "cmd_pos": None if self.cmd is None else r4(self.cmd[0]),
            "cmd_quat": None
            if self.cmd is None
            else r4(Rotation.from_matrix(self.cmd[1]).as_quat()[[3, 0, 1, 2]]),
            "site_pos": r4(self.d.site_xpos[self.sh.site]),
            "site_quat": r4(Rotation.from_matrix(rot).as_quat()[[3, 0, 1, 2]]),
            "pos_err_mm": round(mm, 2),
            "rot_err_deg": round(deg, 3),
            "grip": self.sh.grip,
            "pads": [r4(self.d.xpos[b]) for b in self.pad_bodies],
            "wiper_pos": r4(self.d.xpos[self.sh.wiper_body]),
            "wiper_quat": r4(self.d.xquat[self.sh.wiper_body]),
            "tilt_deg": round(self.tilt_deg(), 2),
            "grasp_in_site_mm": [round(float(v) * 1000, 1) for v in self.grasp_in_site()],
            "held": bool(self.sh.pads_hold_wiper()),
            "cubes": {n: r4(self.core.get_object(n).get_pose()[0]) for n in CUBES},
            "contacts": self.contacts(),
        })

    # --- motion ------------------------------------------------------------

    def ik(self, *, pos: np.ndarray, rot: np.ndarray, base: np.ndarray, holding: bool,
           seed: np.ndarray | None = None) -> tuple[np.ndarray, float, float, float]:
        """`ShelfSkills.ik`, returning its answer with (mm, deg, penetration) and the
        current arm (penetration nan) when it finds none, so an unreachable pose is
        measured rather than just refused."""
        sh = self.sh
        try:
            q, pen = sh.ik(position=pos, rotation=rot, base=base, holding=holding,
                           attempts=12, seed=seed)
        except Exception:  # noqa: BLE001
            q = sh.data.qpos[sh.qa].copy() if seed is None else np.asarray(seed).copy()
            pen = float("nan")
        site = sh.site_at(base=base, arm=q)
        mm = float(np.linalg.norm(site[:3, 3] - pos) * 1000)
        deg = float(np.rad2deg(Rotation.from_matrix(site[:3, :3].T @ rot).magnitude()))
        return q, mm, deg, float(pen)

    def line(self, *, pos: np.ndarray, rot: np.ndarray, phase: str, holding: bool,
             step: float = 0.01, steps_per: int = 3, settle: int = 40) -> None:
        """Cartesian line (slerped orientation) from the current pinch-site pose,
        IK at every waypoint seeded from the last, then settle on the target."""
        sh = self.sh
        b = sh.base_target
        self.phase = phase
        start = sh.site_pose()
        dist = float(np.linalg.norm(pos - start[:3, 3]))
        ang = float(np.rad2deg(Rotation.from_matrix(start[:3, :3].T @ rot).magnitude()))
        n = max(1, int(np.ceil(max(dist / step, ang / 3.0))))
        slerp = Slerp([0, 1], Rotation.from_matrix([start[:3, :3], rot]))
        q = sh.data.qpos[sh.qa].copy()
        for t in np.linspace(0, 1, n + 1)[1:]:
            p = (1 - t) * start[:3, 3] + t * pos
            r = slerp(t).as_matrix()
            prev = q
            q, mm, deg, pen = self.ik(pos=p, rot=r, base=b, holding=holding, seed=q)
            jump = float(np.max(np.abs((q - prev + np.pi) % (2 * np.pi) - np.pi)))
            # A waypoint IK that fails, or answers on another branch, would swing the
            # arm through the scene: stop instead (seen in v1, h8 seed 1).
            if np.isnan(pen) or mm > 8.0 or deg > 2.0 or jump > 0.6:
                raise IKJump(
                    f"{phase}: waypoint IK {mm:.1f} mm / {deg:.1f} deg, joint jump {jump:.2f} rad"
                )
            self.cmd = (p.copy(), r.copy())
            for _ in range(steps_per):
                sh.step(arm=q, base=b, label=phase)
        for _ in range(settle):
            sh.step(arm=q, base=b, label=phase)
            mm, deg = self.site_errors()
            if mm < 1.0 and deg < 0.5:
                break

    def transit(self, *, pos: np.ndarray, rot: np.ndarray, phase: str, holding: bool,
                limit: int = 300) -> None:
        """Joint-space move to one IK solution of the target (open space only): a
        Cartesian line through a large reorientation hops IK branches."""
        sh = self.sh
        self.phase = phase
        q, mm, deg, pen = self.ik(pos=pos, rot=rot, base=sh.base_target, holding=holding)
        if np.isnan(pen) or mm > 5.0 or deg > 2.0:
            raise IKJump(f"{phase}: no IK ({mm:.1f} mm / {deg:.1f} deg)")
        self.cmd = (pos.copy(), rot.copy())
        for _ in range(limit):
            sh.step(arm=q, label=phase)
            mm, deg = self.site_errors()
            if mm < 1.0 and deg < 0.5:
                break

    def mark(self, label: str) -> None:
        self.skill = label
        self.marks.append((len(self.log.qpos), label))

    # --- the scene ---------------------------------------------------------

    def put_wiper_at_rest(self, *, pose: np.ndarray | None = None, settle: int = 20) -> dict:
        """Teleport the wiper to the rest pose (scene setup, not a skill) and let it
        settle with the robot still."""
        w = self.rest_pose() if pose is None else pose
        obj = self.core._objects_dict["wiper_0"]  # noqa: SLF001
        obj.set_pose(w[:3, 3], Rotation.from_matrix(w[:3, :3]).as_quat()[[3, 0, 1, 2]])
        obj.set_velocity([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        self.backend.sim().forward()
        self.mark("setup")
        self.phase = "spawn_rest"
        self.sh.hold(count=settle, label="spawn_rest")
        return self.rest_metrics(target=w)

    def rest_metrics(self, *, target: np.ndarray | None = None) -> dict:
        w = self.wiper_pose()
        u = w[:3, 2]
        end = self.handle_end()
        out = {
            "overhang_cm": round((self.front - end[0]) * 100, 2),
            "handle_level_deg": round(float(np.rad2deg(np.arcsin(min(1.0, abs(u[2]))))), 2),
            "blade_flat_deg": round(float(np.rad2deg(np.arccos(min(1.0, abs(w[2, 1]))))), 2),
            "handle_bottom_mm": round((w[2, 3] - 0.0075 - self.top) * 1000, 1),
            "wiper_speed": round(float(np.linalg.norm(
                self.d.qvel[self.wiper_dof: self.wiper_dof + 3])), 4),
            "pads_on_wiper": self.contacts()["pad_wiper"],
            "wiper_pos": [round(float(v), 4) for v in w[:3, 3]],
            "handle_end": [round(float(v), 4) for v in end],
        }
        if target is not None:
            out["pos_err_mm"] = round(float(np.linalg.norm(w[:3, 3] - target[:3, 3]) * 1000), 1)
            out["rot_err_deg"] = round(float(np.rad2deg(
                Rotation.from_matrix(target[:3, :3].T @ w[:3, :3]).magnitude())), 2)
        return out

    @staticmethod
    def at_rest_ok(m: dict) -> list[str]:
        bad = []
        if m["overhang_cm"] < 3.95:
            bad.append(f"overhang {m['overhang_cm']} cm < 3.95 (fingertips would hit the board)")
        if m["handle_level_deg"] > 5:
            bad.append(f"handle {m['handle_level_deg']} deg off level")
        if m["blade_flat_deg"] > 5:
            bad.append(f"blade {m['blade_flat_deg']} deg off flat")
        if abs(m["handle_bottom_mm"]) > 3:
            bad.append(f"handle bottom {m['handle_bottom_mm']} mm off the board")
        return bad

    # --- reach -------------------------------------------------------------

    def reach_check(self, *, base: np.ndarray, pose: np.ndarray | None = None) -> dict:
        """Read-only: IK for the pick's poses with the wiper at `pose` (default: rest)."""
        w = self.rest_pose() if pose is None else pose
        R = w[:3, :3] @ self.hand_in_body
        g = self.grasp_world(pose=w)
        approach = R[:, 2]
        poses = {
            "pre_grasp": (g - PRE * approach, R, False),
            "grasp": (g, R, False),
            "lifted": (g + np.array([0, 0, LIFT]), R, True),
            "tilted": (g + np.array([0, 0, LIFT]), self.R_sweep, True),
        }
        out = {}
        q = None
        for name, (p, r, holding) in poses.items():
            q, mm, deg, pen = self.ik(pos=p, rot=r, base=base, holding=holding, seed=q)
            out[name] = {"pos": [round(float(v), 4) for v in p], "pos_err_mm": round(mm, 2),
                         "rot_err_deg": round(deg, 2), "penetration": round(pen, 4)}
        return out

    # --- the skills --------------------------------------------------------

    def pick_wiper(self) -> dict:
        """PickWiper from wherever the wiper lies (read from the sim), end-on.

        Success: both pads hold the wiper after the lift, and the turned wiper's handle
        is within 5 deg of 45 deg from vertical, leaning toward the robot."""
        sh = self.sh
        res: dict[str, Any] = {"skill": "PickWiper", "start_step": len(self.trace)}
        self.mark("PickWiper")
        try:
            sh.grip = 0.0
            self.phase = "base"
            sh.move_base(target=self.base, label="pick_base")
            w = self.wiper_pose()
            R = w[:3, :3] @ self.hand_in_body
            g = self.grasp_world(pose=w)
            approach = R[:, 2]
            pre = g - PRE * approach
            # Over the pre-grasp first, then down to it, then end-on along the handle.
            self.transit(pos=pre + np.array([0, 0, 0.15]), rot=R, phase="to_pre_high",
                         holding=False)
            self.line(pos=pre, rot=R, phase="to_pre", holding=False)
            self.line(pos=g, rot=R, phase="approach", holding=False, step=0.005,
                      steps_per=3, settle=60)
            mm, deg = self.site_errors()
            gis = self.grasp_in_site()
            res["pre_close"] = {"pos_err_mm": round(mm, 2), "rot_err_deg": round(deg, 2),
                                "grasp_in_site_mm": [round(float(v) * 1000, 1) for v in gis]}
            if deg >= 5.0:
                raise Unreachable(f"hand {deg:.1f} deg off the commanded grasp")
            if float(np.linalg.norm(gis)) >= 0.005:
                raise Unreachable(
                    f"grasp point {np.linalg.norm(gis) * 1000:.1f} mm from the pinch site"
                )
            self.phase = "close"
            sh.grip = 1.0
            sh.hold(count=40, label="close")
            res["held_after_close"] = bool(sh.pads_hold_wiper())
            res["close_robot_table_steps"] = (
                f"{sum(r['contacts']['robot_table'] > 0 for r in self.trace[-40:])}/40"
            )
            sh.in_hand = np.linalg.inv(sh.site_pose()) @ sh.wiper_pose()
            self.line(pos=g + np.array([0, 0, LIFT]), rot=R, phase="lift", holding=True)
            res["held_after_lift"] = bool(sh.pads_hold_wiper())
            self.line(pos=g + np.array([0, 0, LIFT]), rot=self.R_sweep, phase="tilt",
                      holding=True, steps_per=4)
            self.phase = "hold_tilted"
            sh.hold(count=10, label="hold_tilted")
            mm, deg = self.site_errors()
            tilt = self.tilt_deg()
            lean = float(self.wiper_pose()[0, 2])
            res.update({
                "held_end": bool(sh.pads_hold_wiper()),
                "tilt_deg": round(tilt, 2),
                "lean_x": round(lean, 3),
                "tilt_hand_pos_err_mm": round(mm, 2),
                "tilt_hand_rot_err_deg": round(deg, 2),
                "slip_mm": round(float(sh.slip or 0.0) * 1000, 2),
                "slip_deg": round(float(sh.slip_deg), 2),
            })
            # The wiper in the hand against the coax grasp `Upright45` spawns.
            rel = np.linalg.inv(sh.site_pose()) @ sh.wiper_pose()
            nominal = np.eye(4)
            nominal[:3, :3] = self.R_sweep.T @ BODY_SWEEP
            nominal[:3, 3] = -self.R_sweep.T @ BODY_SWEEP @ self.point
            res["in_hand_vs_coax_mm"] = round(
                float(np.linalg.norm(rel[:3, 3] - nominal[:3, 3]) * 1000), 2
            )
            res["in_hand_vs_coax_deg"] = round(float(np.rad2deg(
                Rotation.from_matrix(nominal[:3, :3].T @ rel[:3, :3]).magnitude())), 2)
            fails = []
            if not res["held_after_lift"]:
                fails.append("dropped by the lift")
            if not res["held_end"]:
                fails.append("not held after the tilt")
            if abs(tilt - TILT) > 5.0 or lean >= 0:
                fails.append(f"tilt {tilt:.1f} deg (lean x {lean:+.2f})")
            res["success"] = not fails
            res["failure"] = "; ".join(fails) or None
        except Unreachable as exc:
            res.update(success=False, failure=f"unreachable/misplaced: {exc}")
        except Exception as exc:  # noqa: BLE001
            res.update(success=False, failure=f"{type(exc).__name__}: {exc}"[:300])
        res["end_step"] = len(self.trace)
        return res

    def place_wiper(self, *, target: np.ndarray | None = None) -> dict:
        """PlaceWiper: carry the held wiper over the rest pose, turn it level, lower it
        to the board, open, back out end-on along the handle.

        Success: the wiper lies at rest (handle level and overhanging >= 3.95 cm, blade
        flat, on the board) and no pad touches it."""
        sh = self.sh
        res: dict[str, Any] = {"skill": "PlaceWiper", "start_step": len(self.trace)}
        self.mark("PlaceWiper")
        w_t = self.rest_pose() if target is None else target
        # The hand pose that puts the wiper on the target given the grasp as measured
        # (`in_hand`, set when the pads closed), not as nominal: the close drags the
        # handle ~3 mm along the approach.
        rel = sh.in_hand
        if rel is None:
            rel = np.eye(4)
            rel[:3, :3] = self.hand_in_body.T
            rel[:3, 3] = -self.hand_in_body.T @ self.point
        site_t = w_t @ np.linalg.inv(rel)
        R, g = site_t[:3, :3], site_t[:3, 3]
        approach = R[:, 2]
        try:
            here = sh.site_pose()
            carry_z = max(here[2, 3], g[2] + LIFT)
            self.line(pos=np.array([here[0, 3], here[1, 3], carry_z]), rot=here[:3, :3],
                      phase="raise", holding=True)
            self.phase = "base"
            sh.move_base(target=self.base, label="place_base")
            above = g + np.array([0, 0, carry_z - g[2]])
            self.transit(pos=above, rot=self.R_sweep, phase="carry", holding=True)
            self.line(pos=above, rot=R, phase="untilt", holding=True, steps_per=4)
            down = g + np.array([0, 0, PLACE_CLEAR])
            self.line(pos=down, rot=R, phase="lower", holding=True, step=0.005,
                      steps_per=3)
            mm, deg = self.site_errors()
            res["pre_release"] = {"pos_err_mm": round(mm, 2), "rot_err_deg": round(deg, 2),
                                  "held": bool(sh.pads_hold_wiper())}
            self.phase = "release"
            sh.grip = 0.0
            sh.hold(count=30, label="release")
            sh.in_hand = None
            self.line(pos=g - PRE * approach + np.array([0, 0, PLACE_CLEAR]), rot=R,
                      phase="retreat", holding=False, step=0.005, steps_per=3)
            self.line(pos=g - PRE * approach + np.array([0, 0, 0.15]), rot=R,
                      phase="clear", holding=False, step=0.02)
            self.phase = "settle"
            sh.hold(count=10, label="settle")
            m = self.rest_metrics(target=w_t)
            res["rest"] = m
            fails = self.at_rest_ok(m)
            if m["pads_on_wiper"]:
                fails.append("a pad still touches the wiper")
            res["success"] = not fails
            res["failure"] = "; ".join(fails) or None
        except Exception as exc:  # noqa: BLE001
            res.update(success=False, failure=f"{type(exc).__name__}: {exc}"[:300])
        res["end_step"] = len(self.trace)
        return res

    # --- video -------------------------------------------------------------

    def render(self, *, out: Path, title: str, rest: np.ndarray, stride: int = 2) -> None:
        import imageio
        import mujoco
        from PIL import Image, ImageDraw

        model, data = self.m, self.d
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), 720)
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), 544)
        renderer = mujoco.Renderer(model, height=544, width=720)
        e = rest[:3, 3]
        cams = []
        for lookat, az, el, dist in (
            ([e[0] - 0.25, e[1], 0.36], 135.0, -28.0, 1.3),  # oblique, from the robot side
            ([e[0] - 0.10, e[1], 0.30], 270.0, -4.0, 0.60),  # side-on: overhang and pads
            ([e[0] - 0.10, e[1], 0.30], 200.0, -50.0, 0.85),  # from over the table
        ):
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = lookat
            cam.azimuth, cam.elevation, cam.distance = az, el, dist
            cams.append(cam)
        frames = []
        for k in range(0, len(self.log.qpos), stride):
            data.qpos[:] = self.log.qpos[k]
            mujoco.mj_forward(model, data)
            panels = []
            for cam in cams:
                renderer.update_scene(data, camera=cam)
                panels.append(renderer.render())
            img = Image.fromarray(np.concatenate(panels, axis=1))
            draw = ImageDraw.Draw(img)
            draw.rectangle((0, 0, 2160, 26), fill=(0, 0, 0))
            row = self.trace[k] if k < len(self.trace) else {}
            draw.text(
                (10, 7),
                f"{title}   [{row.get('skill', '')}: {row.get('phase', '')}]"
                f"   t = {0.1 * k:5.1f} s",
                fill=(255, 255, 255),
            )
            frames.append(np.asarray(img))
        imageio.mimsave(out, frames + [frames[-1]] * 15, fps=15, codec="libx264",
                        macro_block_size=8)
        renderer.close()


def make_env(handle_cm: int) -> SweepOffShelf3DEnvironment:
    env = SweepOffShelf3DEnvironment(
        scene_bg=True, task_id=f"kinder/SweepOffShelf3D-o5-table_upright_h{handle_cm}-v0"
    )
    env.reset_to_seed(seed=1)
    return env


def main() -> None:
    mode, out, handle_cm = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    env = make_env(handle_cm)
    if mode == "reach":
        rows = {}
        for rest_y in (-0.38, 0.38):
            pw = PickPlaceWiper(env=env, handle_cm=handle_cm, rest_y=rest_y)
            for bx in (0.60, 0.70, 0.80, 0.90):
                for by in (rest_y, rest_y / 2, 0.0):
                    key = f"rest_y {rest_y:+.2f} base ({bx:.2f}, {by:+.2f})"
                    rows[key] = pw.reach_check(base=np.array([bx, by, 0.0]))
                    print(key, {n: (p["pos_err_mm"], p["rot_err_deg"], p["penetration"])
                                for n, p in rows[key].items()}, flush=True)
        (out / f"reach-h{handle_cm}.json").write_text(json.dumps(rows, indent=1))
        return
    seeds = [int(s) for s in sys.argv[4].split(",")]
    render = len(sys.argv) > 5 and sys.argv[5] == "render"
    overhang = float(sys.argv[6]) / 100 if len(sys.argv) > 6 else OVERHANG
    for i, seed in enumerate(seeds):
        if i:
            env.reset_to_seed(seed=1)
        pw = PickPlaceWiper(env=env, handle_cm=handle_cm, overhang=overhang)
        rng = np.random.default_rng(seed)
        dx, dy = (float(v) for v in rng.uniform(-0.01, 0.01, 2))
        dyaw = float(rng.uniform(-5.0, 5.0))
        rest = pw.rest_pose(dx=dx, dy=dy, dyaw=dyaw)
        row: dict[str, Any] = {
            "seed": seed, "handle_cm": handle_cm, "overhang_cm": round(overhang * 100, 2),
            "perturb": {"dx_cm": round(dx * 100, 2), "dy_cm": round(dy * 100, 2),
                        "dyaw_deg": round(dyaw, 2)},
        }
        row["spawn"] = pw.put_wiper_at_rest(pose=rest)
        row["pick"] = pw.pick_wiper()
        if row["pick"]["success"]:
            row["place"] = pw.place_wiper()
            if row["place"]["success"]:
                row["repick"] = pw.pick_wiper()
        tag = f"h{handle_cm}-s{seed}"
        with (out / f"trace-{tag}.jsonl").open("w") as stream:
            for t in pw.trace:
                stream.write(json.dumps(t) + "\n")
        (out / f"result-{tag}.json").write_text(json.dumps(row, indent=1, default=float))
        print(json.dumps(row, default=float), flush=True)
        if render:
            verdict = " / ".join(
                f"{k} {'ok' if row[k]['success'] else 'FAIL'}"
                for k in ("pick", "place", "repick")
                if k in row
            )
            pw.render(out=out / f"v2-pickwiper-{tag}-3view.mp4",
                      title=f"h{handle_cm} seed {seed}: {verdict}", rest=rest)


if __name__ == "__main__":
    main()
