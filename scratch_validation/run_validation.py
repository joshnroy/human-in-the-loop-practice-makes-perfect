"""python run_validation.py <skill> <arm: scripted|upstream|gated> [seeds]

Writes results/<skill>__<arm>.jsonl, one row per (condition, seed)."""

import os
import sys
import time
from pathlib import Path

import numpy as np
from harness import (
    UPSTREAM_HOME,
    Frames,
    ScriptedEnv,
    Setup,
    UpstreamEnv,
    atoms,
    check_paths,
    dump,
    has,
    run_skill,
)

check_paths()
SKILL, ARM = sys.argv[1], sys.argv[2]
SEEDS = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 1, 2, 3, 4]
ONLY = sys.argv[4] if len(sys.argv) > 4 else ""
TAG = sys.argv[5] if len(sys.argv) > 5 else ""
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

FLOOR = {"P1": (0.95, 0.45), "P2": (0.60, -0.55), "P3": (0.70, 0.05)}
BOX = {"B1": (1.235, 0.0), "B2": (1.21, 0.15), "B3": (1.26, -0.15)}


class ScriptedPlus(ScriptedEnv):
    """The scripted arm, able to run an upstream pick as a *prefix* only."""

    gate: bool = False


for _name in ("u_pick_cube", "attempt", "drive", "sim_with_box", "oc", "_sync_after", "g"):
    setattr(ScriptedPlus, _name, UpstreamEnv.__dict__[_name])


def make_env():
    if ARM == "scripted":
        return ScriptedPlus(scene_bg=True)
    adapted = ARM == "adapted"
    return UpstreamEnv(scene_bg=True, gate=(ARM == "gated"), follow=adapted, leaned=adapted)


# A separate scripted env builds the prefixes that need a held object, so both arms
# start from the same kind of state; prefixes run in the arm's own env.
def sk(env):
    return env.controllers()._skills


def scripted_call(env, name, **kw):
    """Run a scripted controller method as a prefix (not measured)."""
    s = sk(env)
    s.ticks = 0
    s.tick_limit = 20000
    getattr(s, name)(**kw)
    env.backend().grip = s.grip
    Setup.observe(env)


def open_hand(env):
    Setup.sync(env)
    Setup.zero_step(env, n=25, grip=0.0)
    s = sk(env)
    s.in_hand, s.grasp_kind, s.held_cube = None, None, None
    Setup.observe(env)


# --- robot conditions (hand empty) ---------------------------------------------


def E0(env):
    pass


def E1_after_return_wiper(env):
    scripted_call(env, "pick_wiper")
    env.backend().reset_wiper()
    env.controllers().on_objects_moved()
    open_hand(env)


def E2_after_place_in_box(env):
    s = sk(env)
    from hitl_pmp.environments.sweepoffshelf3d.scripted_skills import Frames as F

    rot = F.leaned(closing=np.array([0.0, 1.0, 0.0]), lean_toward=np.array([1.0, 0.0, 0.0]), lean_deg=30.0)
    base = np.array([0.75, 0.0, 0.0])
    arm, _ = s.ik(position=[1.235, 0.0, 0.36], rotation=rot, base=base)
    Setup.teleport_robot(env, base=base, arm=arm)
    Setup.observe(env)


def E3_base_elsewhere(env):
    Setup.teleport_robot(env, base=[0.25, 0.65, np.pi / 2])
    Setup.observe(env)


def E4_upstream_home_arm(env):
    Setup.teleport_robot(env, arm=UPSTREAM_HOME)
    Setup.observe(env)


def scripted_skill(env, name, cube=0):
    """A prefix through the env's own scripted dispatch (as practice would run it),
    outcome ignored, bookkeeping exactly as the shipped env leaves it."""
    from hitl_pmp.environments.sweepoffshelf3d.environment import SweepOffShelf3DEnvironment as Base
    from hitl_pmp.environments.sweepoffshelf3d.controllers import ControllerFailure

    ids = {"PickCubeFromShelf": 3, "PlaceCubeInBox": 5, "PickWiper": 0, "ReturnWiper": 2}
    env.controllers().reset_counter()
    try:
        Base._dispatch(env, skill_id=ids[name], values=np.array([ids[name], cube, 0.0, 0.0]))
    except ControllerFailure as exc:
        print("   prefix", name, "failed:", str(exc)[:120], flush=True)
    env.backend().grip = env.controllers()._skills.grip
    Setup.observe(env)


def E5_after_PickCubeFromShelf_attempt(env, seed=0):
    scripted_skill(env, "PickCubeFromShelf", cube=(seed + 1) % 5)
    if not has(env, "HandEmpty", "robot"):
        scripted_skill(env, "PlaceCubeInBox", cube=(seed + 1) % 5)


ROBOT = {"E0_start": E0, "E5_after_PickCubeFromShelf_attempt": E5_after_PickCubeFromShelf_attempt, "E1_after_ReturnWiper": E1_after_return_wiper,
         "E2_after_PlaceCubeInBox": E2_after_place_in_box, "E3_base_elsewhere": E3_base_elsewhere,
         "E4_upstream_home_arm": E4_upstream_home_arm}


def wiper_floor(env, xy, yaw):
    q = Setup.wiper_flat_quat(env, yaw)
    Setup.teleport_object(env, name="wiper_0", position=[xy[0], xy[1], 0.012], quat=q)
    Setup.observe(env)


def cube_to(env, cube, xy, z=0.011):
    Setup.teleport_object(env, name=cube, position=[xy[0], xy[1], z], yaw=0.4)
    Setup.zero_step(env, n=20)
    Setup.observe(env)


def held_cube_sync(env, cube):
    if has(env, "HoldingCube", "robot", cube):
        sk(env).held_cube = cube


# --- conditions per skill -------------------------------------------------------


def conditions(skill):
    c = {}
    if skill == "PickWiper":
        for k, f in ROBOT.items():
            c[k] = (lambda f: lambda env, seed: f(env, seed) if f is E5_after_PickCubeFromShelf_attempt else f(env))(f)
        c["F1_wiper_floor_by_box"] = lambda env, seed: wiper_floor(env, (0.95, 0.55), np.pi / 2)
        c["F2_wiper_floor_far"] = lambda env, seed: wiper_floor(env, (0.55, -0.60), 0.0)
        c["F3_wiper_floor_E2_robot"] = lambda env, seed: (wiper_floor(env, (0.95, 0.55), np.pi / 2), E2_after_place_in_box(env))
    elif skill in ("ReturnWiper", "SweepShelf"):
        c["H0_just_picked"] = lambda env, seed: scripted_call(env, "pick_wiper")
        c["H1_picked_base_moved"] = lambda env, seed: (
            scripted_call(env, "pick_wiper"), scripted_call(env, "move_base", target=[0.35, 0.5, 0.0]))
        if skill == "ReturnWiper":
            c["H2_after_SweepShelf"] = lambda env, seed: (
                scripted_call(env, "pick_wiper"), scripted_call(env, "sweep_shelf", height=0.005, speed=0.05))
        else:
            c["H2_second_sweep_after_reset_cubes"] = lambda env, seed: (
                scripted_call(env, "pick_wiper"), scripted_call(env, "sweep_shelf", height=0.005, speed=0.05),
                env.backend().reset_cubes(), env.controllers().on_objects_moved(), Setup.observe(env))
    elif skill == "PickCubeFromShelf":
        for k, f in ROBOT.items():
            c[k] = (lambda f: lambda env, seed: f(env, seed) if f is E5_after_PickCubeFromShelf_attempt else f(env))(f)
    elif skill == "PickCubeFromFloor":
        for p, xy in FLOOR.items():
            c[f"{p}_E0"] = (lambda xy: lambda env, seed: cube_to(env, f"cube_{seed}", xy))(xy)
        for k in ("E1_after_ReturnWiper", "E3_base_elsewhere", "E4_upstream_home_arm"):
            c[f"P1_{k[:2]}"] = (lambda f: lambda env, seed: (f(env), cube_to(env, f"cube_{seed}", FLOOR["P1"])))(ROBOT[k])
    elif skill == "PlaceCubeInBox":
        c["C0_picked_from_shelf_scripted"] = lambda env, seed: (
            scripted_call(env, "pick_cube_from_shelf", cube=f"cube_{seed}"))
        c["C1_picked_from_floor_P3_scripted"] = lambda env, seed: (
            cube_to(env, f"cube_{seed}", FLOOR["P3"]), scripted_call(env, "pick_cube_from_floor", cube=f"cube_{seed}"))
        c["C2_picked_from_floor_upstream"] = "upstream_pick"
        c["C3_C2_then_base_moved"] = lambda env, seed: (
            upstream_pick_prefix(env, seed), Setup.sync(env), held_cube_sync(env, f"cube_{seed}"),
            scripted_call(env, "move_base", target=[0.3, -0.5, 0.0]))
    elif skill == "ReturnCubeToShelf":
        for p, xy in BOX.items():
            c[f"{p}_in_box"] = (lambda xy: lambda env, seed: cube_to(env, f"cube_{seed}", xy, z=0.06))(xy)
        for p in ("P1", "P2"):
            c[f"{p}_floor"] = (lambda xy: lambda env, seed: cube_to(env, f"cube_{seed}", xy))(FLOOR[p])
        c["B1_E2_robot"] = lambda env, seed: (E2_after_place_in_box(env), cube_to(env, f"cube_{seed}", BOX["B1"], z=0.06))
    return c


def upstream_pick_prefix(env, seed):
    """Hold a cube picked by upstream tossing.PickCube (in either arm's env)."""
    cube = f"cube_{seed}"
    cube_to(env, cube, FLOOR["P1"])
    env.u_pick_cube(cube=cube, in_box=False)
    Setup.sync(env)
    Setup.observe(env)


def success(skill, env, cube, before):
    a = atoms(env)
    if skill == "PickWiper":
        return ("HoldingWiper", ("robot", "wiper_0")) in a
    if skill == "ReturnWiper":
        return ("WiperHome", ("wiper_0",)) in a and ("HandEmpty", ("robot",)) in a
    if skill == "SweepShelf":
        on = [x for x in before if x[0] == "OnShelf"]
        return bool(on) and all(("InBox", (x[1][0], "box_0")) in a for x in on)
    if skill in ("PickCubeFromShelf", "PickCubeFromFloor"):
        return ("HoldingCube", ("robot", cube)) in a
    if skill == "PlaceCubeInBox":
        return ("InBox", (cube, "box_0")) in a and ("HandEmpty", ("robot",)) in a
    if skill == "ReturnCubeToShelf":
        return ("OnShelf", (cube,)) in a and ("HandEmpty", ("robot",)) in a
    raise ValueError(skill)


def side_effects(before, after, cube):
    moved = []
    for atom in before - after:
        if cube in atom[1] or atom[0] in ("HandEmpty",) or atom[0].startswith("Holding"):
            continue
        moved.append(f"-{atom[0]}{atom[1]}")
    return moved


rows = []
path = OUT / f"{SKILL}__{ARM}{TAG}.jsonl"
env = make_env()
for cname, setup in conditions(SKILL).items():
    if ONLY and not cname.startswith(tuple(ONLY.split(","))):
        continue
    for seed in SEEDS:
        cube = f"cube_{seed}"
        row = {"skill": SKILL, "arm": ARM, "cond": cname, "seed": seed}
        env.reset_to_seed(seed=seed)
        try:
            if setup == "upstream_pick":
                upstream_pick_prefix(env, seed)
            else:
                setup(env, seed)
            held_cube_sync(env, cube)
        except Exception as exc:  # noqa: BLE001
            row.update(prefix_failed=f"{type(exc).__name__}: {exc}"[:200])
            rows.append(row)
            dump(path, rows)
            print(row, flush=True)
            continue
        before = atoms(env)
        pre_ok = {
            "PlaceCubeInBox": ("HoldingCube", ("robot", cube)) in before,
            "ReturnWiper": ("HoldingWiper", ("robot", "wiper_0")) in before,
            "SweepShelf": ("HoldingWiper", ("robot", "wiper_0")) in before
            and any(a[0] == "OnShelf" for a in before),
            "PickWiper": ("HandEmpty", ("robot",)) in before,
        }.get(SKILL, ("HandEmpty", ("robot",)) in before)
        if not pre_ok:
            row.update(prefix_failed=f"preconditions not met: {sorted(before)}"[:300])
            rows.append(row)
            dump(path, rows)
            print(row, flush=True)
            continue
        skill = SKILL
        if SKILL == "PickWiper" and cname.startswith("F") and ARM == "scripted":
            skill = "PickWiperFromFloor"  # the nearest scripted routine; see report
        t = time.time()
        clip = os.environ.get("CLIP")
        if clip:
            Frames.enabled, Frames.frames, Frames.count = True, [env.backend().env().render()], 0
        try:
            out = run_skill(env, skill, cube=seed)
        except Exception as exc:  # noqa: BLE001  (take_action itself raised: env bug)
            out = {"steps": env.controllers().steps, "error": f"CRASH take_action raised {type(exc).__name__}: {exc}"[:200]}
            Setup.observe = Setup.observe  # state may be unobservable; record and move on
            row.update(out, success=False, crash=True)
            rows.append(row)
            dump(path, rows)
            print(row, flush=True)
            continue
        if clip:
            import imageio

            Frames.enabled = False
            Frames.frames += [env.backend().env().render()] * 10
            imageio.mimsave(f"{clip}_{cname}_s{seed}.mp4", Frames.frames, fps=20, macro_block_size=8)
        after = atoms(env)
        row.update(out, success=success(SKILL, env, cube, before), side=side_effects(before, after, cube))
        core = env.backend().core()
        row["cube_xyz"] = [round(float(v), 3) for v in core.get_object(cube).get_pose()[0]]
        row["wiper_xyz"] = [round(float(v), 3) for v in core.get_object("wiper_0").get_pose()[0]]
        row["shelf1_z"] = round(core.shelf_top_z(shelf=1), 3)
        if SKILL == "SweepShelf":
            row["in_box"] = sum(a[0] == "InBox" for a in after)
            row["on_shelf_before"] = sum(a[0] == "OnShelf" for a in before)
        rows.append(row)
        dump(path, rows)
        print(row, flush=True)
env.close()
print("DONE", SKILL, ARM)
