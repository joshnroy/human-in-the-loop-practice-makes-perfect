"""Validation harness: upstream KINDER controllers vs the scripted controllers on
SweepOffShelf3D, from a spread of valid start states. Scratch; never committed.

Every skill under test runs through `SweepOffShelf3DEnvironment.take_action`: the
scripted arm is the env as shipped; the upstream arm is a subclass whose `_dispatch`
drives upstream controllers instead (same take_action, same atoms, same step counts).
"""

import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

W = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(W / "reference/kinder-baselines/kinder-models/src"))

import numpy as np  # noqa: E402
from pydantic import PrivateAttr  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from hitl_pmp.environments.sweepoffshelf3d.controllers import ControllerFailure  # noqa: E402
from hitl_pmp.environments.sweepoffshelf3d.environment import (  # noqa: E402
    SKILL_IDS,
    SweepOffShelf3DEnvironment,
)

UPSTREAM_HOME = np.deg2rad([0, -20, 180, -146, 0, -50, 90])
EXTRA_IDS = {"PickWiperFromFloor": 10, "ReturnCubeToShelf": 11}
ALL_IDS = {**SKILL_IDS, **EXTRA_IDS}
UPSTREAM_LIMIT = 4000


def check_paths() -> None:
    import hitl_pmp
    import kinder
    import kinder_models

    for mod in (hitl_pmp, kinder, kinder_models):
        assert str(W) in mod.__file__, (mod.__name__, mod.__file__)


class Frames:
    """Optional frame capture for clips."""

    enabled = False
    every = 2
    frames: list[np.ndarray] = []
    count = 0

    @classmethod
    def grab(cls, env: "AnyEnv") -> None:
        if not cls.enabled:
            return
        cls.count += 1
        if cls.count % cls.every:
            return
        cls.frames.append(env.backend().env().render())


class ScriptedRecorder:
    def __init__(self, env: Any) -> None:
        self.env = env

    def on_step(self, *, skills: Any, label: str) -> None:
        Frames.grab(self.env)

    def mark(self, *, skills: Any, label: str) -> None:
        pass


class ScriptedEnv(SweepOffShelf3DEnvironment):
    """The env as shipped, plus the two target skills it does not wire up, built from
    the scripted controllers' own methods."""

    def _dispatch(self, *, skill_id: int, values: np.ndarray) -> None:
        sk = self.controllers()._skills  # noqa: SLF001
        if sk is not None:
            sk.recorder = ScriptedRecorder(self) if Frames.enabled else None
        cube = f"cube_{int(round(values[1]))}"
        if skill_id == EXTRA_IDS["PickWiperFromFloor"]:
            # The nearest the scripted set has: the regrasp routine (shelf grasp).
            self.controllers()._run(skill="take_wiper_from_floor", kind="shelf", label="floor")  # noqa: SLF001
        elif skill_id == EXTRA_IDS["ReturnCubeToShelf"]:
            in_box = self.backend().core().cube_in_box(cube)
            pick = "pick_cube_from_box" if in_box else "pick_cube_from_floor"
            self.controllers()._run(skill=pick, cube=cube)  # noqa: SLF001
            steps = self.controllers().steps
            sk.held_cube = cube
            try:
                self.controllers()._run(skill="place_cube_on_shelf", cube=cube)  # noqa: SLF001
            finally:
                self.controllers().steps += steps
        else:
            super()._dispatch(skill_id=skill_id, values=values)


def gated(cls: Any) -> Any:
    """ADAPTATION, not as-is: hold the approach phase until the arm has actually
    reached the approach profile's final conf (upstream ends the phase when the time
    profile runs out, and under this env's +/-0.1 rad/step bound the arm lags)."""

    class Gated(cls):
        _gate_wait = 0

        def step(self):  # noqa: ANN202
            traj = getattr(self, "_approach_trajectory", None)
            done_flags = ("_pre_grasp", "_pre_place")
            past = any(getattr(self, f, False) for f in done_flags)
            if (
                getattr(self, "_navigated", False)
                and not past
                and traj is not None
                and len(traj)
                and self._approach_step_idx >= len(traj)
                and self._gate_wait < 300
            ):
                final = self._approach_start_joints + self._approach_traj_dir * float(traj[-1])
                curr = np.array(self._get_current_robot_arm_conf()[:7])
                err = ((final - curr) + np.pi) % (2 * np.pi) - np.pi
                if np.max(np.abs(err)) > 0.02:
                    self._gate_wait += 1
                    action = np.zeros(11, dtype=np.float32)
                    action[3:10] = 2.0 * err
                    action[-1] = self._get_current_robot_gripper_pose()
                    return action
            return super().step()

    Gated.__name__ = f"Gated{cls.__name__}"
    return Gated


class UpstreamEnv(SweepOffShelf3DEnvironment):
    """Same env; `_dispatch` drives upstream KINDER controllers."""

    gate: bool = False
    _notes: list[str] = PrivateAttr(default_factory=list)

    follow: bool = False
    leaned: bool = False

    def g(self, cls: Any) -> Any:
        if self.follow:
            return planned(cls)
        return gated(cls) if self.gate else cls

    def leaned_pose_in(self, *, obj_pose: np.ndarray, hand: np.ndarray) -> Any:
        """ADAPTATION (target only): the scripted controllers' leaned hand pose,
        expressed as an EE transform in the object's frame, for an upstream
        controller's `*_TRANSFORM_TO_OBJECT` constant."""
        from pybullet_helpers.geometry import Pose

        site_to_ee = np.eye(4)
        site_to_ee[:3, 3] = [0.0, 0.0005, -0.0052]
        m = np.linalg.inv(obj_pose) @ hand @ site_to_ee
        return Pose(tuple(m[:3, 3]), tuple(Rotation.from_matrix(m[:3, :3]).as_quat()))

    # --- plumbing -------------------------------------------------------------

    def oc(self) -> Any:
        return self.backend().core()._get_object_centric_state()  # noqa: SLF001

    def obj(self, name: str) -> Any:
        return self.oc().get_object_from_name(name)

    def drive(self, *, ctrl: Any, params: Any, limit: int = UPSTREAM_LIMIT) -> dict:
        be = self.backend()
        genv = be.env()
        x = self.oc()
        try:
            ctrl.reset(x, params)
        except BaseException as exc:  # noqa: BLE001
            if isinstance(exc, KeyboardInterrupt | SystemExit):
                raise
            return {"stage": "plan", "error": f"{type(exc).__name__}: {exc}"[:200], "steps": 0}
        for i in range(limit):
            try:
                action = np.asarray(ctrl.step(), dtype=np.float64)
                action = np.clip(action, genv.action_space.low, genv.action_space.high)
                genv.step(action)
            except BaseException as exc:  # noqa: BLE001
                if isinstance(exc, KeyboardInterrupt | SystemExit):
                    raise
                return {"stage": "exec", "error": f"{type(exc).__name__}: {exc}"[:200], "steps": i}
            Frames.grab(self)
            x = self.oc()
            ctrl.observe(x)
            if ctrl.terminated():
                return {"stage": "done", "steps": i + 1}
        return {"stage": "limit", "error": "step limit", "steps": limit}

    def attempt(self, *, make: Any, params_list: list[Any], label: str) -> None:
        """Bilevel-refiner style: the first parameter whose reset() plans is executed;
        planning failures fall through to the next candidate. One execution only."""
        plan_errors = []
        total = 0
        for params in params_list:
            ctrl = make()
            out = self.drive(ctrl=ctrl, params=params)
            total += out["steps"]
            if out["stage"] == "plan":
                plan_errors.append(out["error"])
                continue
            self.controllers().steps += total
            self._sync_after()
            if out["stage"] != "done":
                raise ControllerFailure(f"{label}: execution {out['stage']}: {out.get('error')}")
            return
        self.controllers().steps += total
        uniq = sorted(set(e.split(":")[0] + ":" + e.split(":", 1)[1][:90] for e in plan_errors))
        raise ControllerFailure(f"{label}: no candidate planned ({len(plan_errors)}): {uniq[:3]}")

    def _sync_after(self) -> None:
        x = self.oc()
        robot = x.get_object_from_name("robot")
        self.backend().grip = float(x.get(robot, "pos_gripper"))
        sk = self.controllers()._skills  # noqa: SLF001
        if sk is not None:
            sk.base_target = sk.data.qpos[sk.ba].copy()
            sk.arm_reference = sk.data.qpos[sk.qa].copy()
            sk.grip = self.backend().grip

    # --- geometry helpers ------------------------------------------------------

    def yaw(self, name: str) -> float:
        x = self.oc()
        o = x.get_object_from_name(name)
        q = [x.get(o, k) for k in ("qx", "qy", "qz", "qw")]
        return float(Rotation.from_quat(q).as_euler("xyz")[2])

    def sim_with_box(self) -> Any:
        from pybullet_helpers.geometry import Pose
        from kinder_models.dynamic3d.utils import PyBulletSim

        x = self.oc()
        sim = PyBulletSim(x)
        box = x.get_object_from_name("box_0")
        pose = Pose(
            tuple(x.get(box, k) for k in ("x", "y", "z")),
            tuple(x.get(box, k) for k in ("qx", "qy", "qz", "qw")),
        )
        sim.add_bin(name="box_0", pose=pose, length=0.25, width=0.5, height=0.2, wall_thickness=0.01)
        return sim

    def held_transform(self, sim: Any, cube: str) -> Any:
        from pybullet_helpers.geometry import Pose, multiply_poses

        x = self.oc()
        sim.set_state(x)
        ee = sim.get_ee_pose()
        c = x.get_object_from_name(cube)
        cube_pose = Pose(
            tuple(x.get(c, k) for k in ("x", "y", "z")),
            tuple(x.get(c, k) for k in ("qx", "qy", "qz", "qw")),
        )
        return multiply_poses(ee.invert(), cube_pose)

    # --- upstream skills ----------------------------------------------------------

    def _dispatch(self, *, skill_id: int, values: np.ndarray) -> None:
        cube = f"cube_{int(round(values[1]))}"
        name = {v: k for k, v in ALL_IDS.items()}.get(skill_id)
        if name in ("PickWiper", "PickWiperFromFloor"):
            self.u_pick_wiper()
        elif name == "SweepShelf":
            self.u_sweep()
        elif name == "ReturnWiper":
            raise ControllerFailure("ReturnWiper: no upstream controller (see report)")
        elif name in ("PickCubeFromShelf", "PickCubeFromFloor"):
            self.u_pick_cube(cube=cube, in_box=False)
        elif name == "PlaceCubeInBox":
            self.u_place(cube=cube, where="box")
        elif name == "ReturnCubeToShelf":
            self.u_pick_cube(cube=cube, in_box=self.backend().core().cube_in_box(cube))
            self.u_place(cube=cube, where="shelf")
        elif skill_id != -1:
            raise ControllerFailure(f"unknown skill {skill_id}")

    def u_pick_wiper(self) -> None:
        """sweep3D.PickWiperOriController, unchanged; only its (distance, rot) params are
        chosen for this scene (facing the wiper from several headings)."""
        from kinder_models.dynamic3d.sweep3D.parameterized_skills import PickWiperOriController

        x = self.oc()
        robot, wiper = x.get_object_from_name("robot"), x.get_object_from_name("wiper_0")
        yaw = self.yaw("wiper_0")
        params = [(0.7, -np.pi)]  # upstream's own fixed parameter first
        for heading in (0.0, np.pi / 2, -np.pi / 2, np.pi):
            for d in (0.7, 0.6, 0.8, 0.55):
                params.append((d, heading - yaw))
        import kinder_models.dynamic3d.sweep3D.parameterized_skills as SW

        orig = SW.WIPER_TRANSFORM_TO_OBJECT
        sk = self.controllers()._skills  # noqa: SLF001
        on_shelf = ("WiperHome", ("wiper_0",)) in self.current_state.abstract_atoms
        if self.leaned and on_shelf:
            SW.WIPER_TRANSFORM_TO_OBJECT = self.leaned_pose_in(
                obj_pose=sk.wiper_pose(), hand=sk.wiper_grasp(kind="shelf")
            )
        try:
            self.attempt(
                make=lambda: self.g(PickWiperOriController)(objects=[robot, wiper]),
                params_list=params,
                label="PickWiperOri",
            )
        finally:
            SW.WIPER_TRANSFORM_TO_OBJECT = orig

    def u_sweep(self) -> None:
        """sweep3D.SweepOriController, unchanged, aimed at the shelf cubes (objects[3]
        is the sweep target; here the first cube still on the shelf)."""
        from kinder_models.dynamic3d.sweep3D.parameterized_skills import SweepOriController

        x = self.oc()
        names = [n for n in ("cube_0", "cube_1", "cube_2", "cube_3", "cube_4")]
        objs = [x.get_object_from_name(n) for n in ("robot", "wiper_0", "cupboard_1", *names)]
        params = [(0.55, -np.pi)]
        for d in (0.55, 0.7, 0.85, 1.0):
            params.append((d, 0.0))
        self.attempt(
            make=lambda: self.g(SweepOriController)(objects=objs), params_list=params, label="SweepOri"
        )

    def u_pick_cube(self, *, cube: str, in_box: bool) -> None:
        """tossing.PickCubeController, unchanged (top-down grasp, plan from the current
        arm conf, waypoint following, lift to home), with this scene's box added to its
        PyBullet collision model; then, if that never plans, shelf.PickShelfController."""
        from kinder_models.dynamic3d.tossing.parameterized_skills import PickCubeController

        x = self.oc()
        robot, c = x.get_object_from_name("robot"), x.get_object_from_name(cube)
        if self.leaned and ("OnShelf", (cube,)) in self.current_state.abstract_atoms:
            self.u_pick_shelf_cube_leaned(cube=cube)
            return

        class BoxAwarePick(PickCubeController):
            BIN_HELD_OBJECT_COLLISION_THRESHOLD = -0.001

        def make() -> Any:
            ctrl = BoxAwarePick(objects=[robot, c], pybullet_sim=self.sim_with_box())
            if in_box:
                ctrl.HELD_OBJECT_COLLISION_THRESHOLD = -0.001
            return ctrl

        try:
            self.attempt(make=make, params_list=[np.zeros(0)], label="tossing.PickCube")
            return
        except ControllerFailure as exc:
            if "no candidate planned" not in str(exc):
                raise
            first = str(exc)
        from kinder_models.dynamic3d.shelf.parameterized_skills import PickShelfController

        params = [(d, r) for d in (0.5, 0.55, 0.6) for r in (0.0, -np.pi / 4, np.pi / 4)]
        try:
            self.attempt(
                make=lambda: self.g(PickShelfController)(objects=[robot, c]),
                params_list=params,
                label="shelf.PickShelf",
            )
        except ControllerFailure as exc:
            raise ControllerFailure(f"{first} || {exc}") from exc

    def u_pick_shelf_cube_leaned(self, *, cube: str) -> None:
        """shelf.PickShelfController with GRASP_TRANSFORM_TO_OBJECT set to one of the
        scripted leaned grasps (target-only adaptation), facing the cupboard."""
        import kinder_models.dynamic3d.shelf.parameterized_skills as SP

        x = self.oc()
        robot, c = x.get_object_from_name("robot"), x.get_object_from_name(cube)
        sk = self.controllers()._skills  # noqa: SLF001
        centre = sk.cube_position(cube=cube)
        q = self.backend().core().get_object(cube).get_pose()[1]
        cube_pose = np.eye(4)
        cube_pose[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        cube_pose[:3, 3] = centre
        yaw = self.yaw(cube)
        orig = SP.GRASP_TRANSFORM_TO_OBJECT
        errors = []
        try:
            for grasp, _ in sk.shelf_cube_pose(cube=cube, centre=centre)[:6]:
                SP.GRASP_TRANSFORM_TO_OBJECT = self.leaned_pose_in(obj_pose=cube_pose, hand=grasp)
                params = [(centre[0] - bx, -yaw) for bx in (0.8, 0.72, 0.64)]
                try:
                    self.attempt(
                        make=lambda: self.g(SP.PickShelfController)(objects=[robot, c]),
                        params_list=params,
                        label="shelf.PickShelf(leaned)",
                    )
                    return
                except ControllerFailure as exc:
                    if "no candidate planned" not in str(exc):
                        raise
                    errors.append(str(exc)[:100])
            raise ControllerFailure(f"no leaned grasp planned: {errors[:2]}")
        finally:
            SP.GRASP_TRANSFORM_TO_OBJECT = orig

    def u_place(self, *, cube: str, where: str) -> None:
        """shelf.PlaceShelfController, unchanged except its arm-relative target pose
        (module constant ARM_MOVEMENT_CUPBOARD) and base parameters, set for this
        scene's box or cube shelf. The held-object transform is measured from the
        current state (upstream gets it from the pick sharing its PyBulletSim)."""
        import kinder_models.dynamic3d.shelf.parameterized_skills as SP
        from pybullet_helpers.geometry import Pose

        x = self.oc()
        robot = x.get_object_from_name("robot")
        c = x.get_object_from_name(cube)
        cup = x.get_object_from_name("cupboard_1")
        core = self.backend().core()
        orig = SP.ARM_MOVEMENT_CUPBOARD
        if where == "box":
            # Hand over the box centre, 0.3 m up; base so that the arm reaches 0.8 m
            # forward as upstream's own placement does.
            hand = np.array([1.235, 0.0, 0.32])
        else:
            hand = np.array([1.45, 0.0, core.shelf_top_z(shelf=1)])
        candidates = []
        rises = (0.0,) if where == "box" else (0.06, 0.09, 0.12, 0.03)
        for rise in rises:
            for reach in (0.8, 0.7, 0.6):
                bx = hand[0] - 0.12 - reach
                for yoff in (0.0, 0.1, -0.1):
                    candidates.append(((1.5 - bx, yoff, -np.pi / 2), Pose((reach, 0.0, hand[2] + rise - 0.4), orig.orientation)))
        try:
            errors = []
            for params, target in candidates:
                SP.ARM_MOVEMENT_CUPBOARD = target
                sim = self.sim_with_box()
                sim.base_link_to_held_obj = self.held_transform(sim, cube)
                ctrl = self.g(SP.PlaceShelfController)(objects=[robot, c, cup], pybullet_sim=sim)
                out = self.drive(ctrl=ctrl, params=params)
                self.controllers().steps += out["steps"]
                if out["stage"] == "plan":
                    errors.append(out["error"][:80])
                    continue
                self._sync_after()
                if out["stage"] != "done":
                    raise ControllerFailure(f"PlaceShelf({where}): execution {out['stage']}: {out.get('error')}")
                return
            raise ControllerFailure(f"PlaceShelf({where}): no candidate planned: {sorted(set(errors))[:3]}")
        finally:
            SP.ARM_MOVEMENT_CUPBOARD = orig


AnyEnv = SweepOffShelf3DEnvironment


# --- start-state construction (shared by both arms) ------------------------------


class Setup:
    @staticmethod
    def zero_step(env: AnyEnv, n: int = 10, grip: float | None = None) -> None:
        be = env.backend()
        genv = be.env()
        sk = env.controllers()._skills  # noqa: SLF001
        g = be.grip if grip is None else grip
        for _ in range(n):
            a = np.zeros(11)
            arm = sk.data.qpos[sk.qa]
            a[3:10] = np.clip(((sk.arm_reference - arm) + np.pi) % (2 * np.pi) - np.pi, -0.1, 0.1)
            a[:3] = np.clip(sk.base_target - sk.data.qpos[sk.ba], -0.015, 0.015)
            a[10] = g
            genv.step(a)
        be.grip = g
        sk.grip = g

    @staticmethod
    def sync(env: AnyEnv) -> None:
        sk = env.controllers()._skills  # noqa: SLF001
        sk.base_target = sk.data.qpos[sk.ba].copy()
        sk.arm_reference = sk.data.qpos[sk.qa].copy()

    @staticmethod
    def teleport_robot(env: AnyEnv, *, base: Any = None, arm: Any = None) -> None:
        core = env.backend().core()
        x = core._get_object_centric_state()  # noqa: SLF001
        r = x.get_object_from_name("robot")
        if base is not None:
            for k, v in zip(("pos_base_x", "pos_base_y", "pos_base_rot"), base, strict=True):
                x.set(r, k, float(v))
        if arm is not None:
            for i, v in enumerate(arm):
                x.set(r, f"pos_arm_joint{i + 1}", float(v))
        for k in ("vel_base_x", "vel_base_y", "vel_base_rot", *[f"vel_arm_joint{i}" for i in range(1, 8)]):
            x.set(r, k, 0.0)
        core._set_state(x)  # noqa: SLF001
        Setup.sync(env)
        Setup.zero_step(env, n=10)

    @staticmethod
    def teleport_object(env: AnyEnv, *, name: str, position: Any, yaw: float | None = None, quat: Any = None) -> None:
        core = env.backend().core()
        obj = core.get_object(name)
        if quat is None:
            quat = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        obj.set_pose(list(position), list(quat))
        obj.set_velocity([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        env.backend().sim().forward()
        Setup.zero_step(env, n=20)

    @staticmethod
    def wiper_flat_quat(env: AnyEnv, yaw: float) -> np.ndarray:
        """The wiper's start orientation (flat), turned to world yaw `yaw`."""
        sk = env.controllers()._skills  # noqa: SLF001
        start = Rotation.from_matrix(sk.wiper_start[:3, :3])
        cur_yaw = start.as_euler("xyz")[2]
        q = (Rotation.from_euler("z", yaw - cur_yaw) * start).as_quat()
        return np.array([q[3], q[0], q[1], q[2]])

    @staticmethod
    def observe(env: AnyEnv) -> None:
        seed, steps = env._bookkeeping()  # noqa: SLF001
        env.current_state = env._observed_state(seed=seed, steps_taken=steps)  # noqa: SLF001


def atoms(env: AnyEnv) -> set:
    return set(env.current_state.abstract_atoms)


def has(env: AnyEnv, name: str, *args: str) -> bool:
    return (name, tuple(args)) in atoms(env)


def run_skill(env: AnyEnv, skill: str, cube: int = 0, height: float = 0.005, speed: float = 0.05) -> dict:
    t = time.time()
    env.take_action(action=np.array([float(ALL_IDS[skill]), float(cube), height, speed]))
    return {
        "steps": env.last_controller_steps(),
        "error": env.last_skill_error(),
        "secs": round(time.time() - t, 1),
    }


def dump(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def safe(fn: Any, *a: Any, **k: Any) -> Any:
    try:
        return fn(*a, **k)
    except Exception:  # noqa: BLE001
        return traceback.format_exc()[-400:]


def planned(cls: Any) -> Any:
    """ADAPTATION (execution only; planning untouched): execute the BiRRT approach and
    retract/sweep plans the upstream controller already computes, waypoint by waypoint
    (tossing.PickCubeController's pattern), instead of a straight joint-space
    trapezoid from start to final conf; end each phase on arrival; give the gripper
    20 control steps to physically close/open before moving on."""

    class Planned(cls):
        _idx: dict | None = None
        _grip_wait = 0

        def _follow(self, key: str, plan: Any) -> Any:
            if self._idx is None:
                self._idx = {}
            i = self._idx.setdefault(key, 0)
            n = self._idx.setdefault(key + "_n", 0)
            curr = np.array(self._get_current_robot_arm_conf()[:7])

            def err(k: int) -> np.ndarray:
                return ((np.array(plan[k][:7]) - curr) + np.pi) % (2 * np.pi) - np.pi

            while i < len(plan) - 1 and np.max(np.abs(err(i))) < 0.04:
                i += 1
            self._idx[key] = i
            self._idx[key + "_n"] = n + 1
            e = err(i)
            if i == len(plan) - 1 and (np.max(np.abs(e)) < 0.02 or n > 600):
                return None
            action = np.zeros(11, dtype=np.float32)
            action[3:10] = 2.0 * e
            action[-1] = self._get_current_robot_gripper_pose()
            return action

        def _hold(self, grip: float) -> Any:
            action = np.zeros(11, dtype=np.float32)
            action[-1] = grip
            return action

        def step(self):  # noqa: ANN202
            if not self._navigated:
                return super().step()
            pick = hasattr(self, "_pre_grasp")
            pre = "_pre_grasp" if pick else "_pre_place"
            if not getattr(self, pre):
                a = self._follow("approach", self._current_arm_joint_plan)
                if a is not None:
                    return a
                setattr(self, pre, True)
            sweep = not pick and not hasattr(self, "_open_gripper")
            if not sweep:
                grip_flag = "_closed_gripper" if pick else "_open_gripper"
                if not getattr(self, grip_flag):
                    self._grip_wait += 1
                    if self._grip_wait >= 20:
                        setattr(self, grip_flag, True)
                    return self._hold(1.0 if pick else 0.0)
            a = self._follow("retract", self._current_retract_plan)
            if a is not None:
                return a
            setattr(self, "_lifted" if pick else "_returned", True)
            return self._hold(self._get_current_robot_gripper_pose())

    Planned.__name__ = f"Planned{cls.__name__}"
    return Planned
