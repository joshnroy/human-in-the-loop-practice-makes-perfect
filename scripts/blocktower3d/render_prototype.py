"""Prototype renders for the BlockTower3D design (Phase 1): stills and a stack video.

Not an environment: the arm is driven by a damped-least-squares IK on the scene's own
MuJoCo model, with absolute joint targets sent straight to TidyBot's PD controller. The
grasp and release are physical (gripper friction); nothing is teleported during a clip
except the episode-initial layout.

    run-heavy scripts/with_env.sh python scripts/blocktower3d/render_prototype.py OUT_DIR
"""

import json
import sys
from pathlib import Path

import imageio.v2 as iio
import kinder.envs.dynamic3d.envs  # noqa: F401  (import mujoco before registration)
import mujoco
import numpy as np
from kinder.envs.dynamic3d.envs import TidyBot3DConfig, TidyBot3DEnv
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
TASK = ROOT / "docs/experiments/blocktower3d/BlockTower3D-o7.json"
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

EDGE = 0.05
TABLE_TOP = 0.40
TOWER_XY = np.array([-0.02, 0.10])
SUPPLY = [np.array([0.17, -0.18 - 0.08 * i]) for i in range(4)]
BASE_POSE = (0.65, -0.05, np.pi)
HZ = 30
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 30)

env = TidyBot3DEnv(
    config=TidyBot3DConfig(
        act_delta=False, control_frequency=HZ, camera_width=1280, camera_height=720
    ),
    task_config_path=str(TASK),
    num_objects=7,
    scene_render_camera="task_view",
    render_mode="rgb_array",
    scene_bg=True,
    seed=0,
)
env.reset(seed=0)
robot = env._object_centric_env._robot_env
m, d = robot.sim.model.mj_model, robot.sim.data.mj_data
BLOCKS = [f"block{i}" for i in range(7)]


def jid(name):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)


QADR = {n: m.jnt_qposadr[jid(f"{n}_joint")] for n in BLOCKS}
VADR = {n: m.jnt_dofadr[jid(f"{n}_joint")] for n in BLOCKS}
ARM_Q = np.array([m.jnt_qposadr[jid(f"robot_joint_{i}")] for i in range(1, 8)])
ARM_V = np.array([m.jnt_dofadr[jid(f"robot_joint_{i}")] for i in range(1, 8)])
SITE = m.site("robot_pinch_site").id
# Site frame of a top-down grasp whose fingers close along world y (cube faces).
R_DOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
scratch = mujoco.MjData(m)


def block_pos(n):
    return d.qpos[QADR[n] : QADR[n] + 3].copy()


def set_block(n, xyz):
    d.qpos[QADR[n] : QADR[n] + 3] = xyz
    d.qpos[QADR[n] + 3 : QADR[n] + 7] = (1, 0, 0, 0)
    d.qvel[VADR[n] : VADR[n] + 6] = 0


def ik(target, q0, rot=R_DOWN):
    scratch.qpos[:] = d.qpos
    q = q0.copy()
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(300):
        scratch.qpos[ARM_Q] = q
        mujoco.mj_kinematics(m, scratch)
        mujoco.mj_comPos(m, scratch)
        R = scratch.site_xmat[SITE].reshape(3, 3)
        e_pos = target - scratch.site_xpos[SITE]
        e_rot = 0.5 * sum(np.cross(R[:, k], rot[:, k]) for k in range(3))
        err = np.concatenate([e_pos, e_rot])
        if np.linalg.norm(err) < 1e-5:
            break
        mujoco.mj_jacSite(m, scratch, jp, jr, SITE)
        J = np.vstack([jp[:, ARM_V], jr[:, ARM_V]])
        q = q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
    return q, float(np.linalg.norm(e_pos))


class Recorder:
    def __init__(self):
        self.frames, self.caption = [], ""

    def grab(self):
        img = Image.fromarray(np.asarray(env.render()).copy())
        if self.caption:
            draw = ImageDraw.Draw(img)
            draw.rectangle([0, 0, img.width, 52], fill=(20, 20, 20))
            draw.text((20, 10), self.caption, font=FONT, fill=(255, 255, 255))
        self.frames.append(np.asarray(img))


rec = Recorder()
gripper = 0.0


def step(q_arm, frames=True):
    action = np.concatenate([BASE_POSE, q_arm, [gripper]])
    robot.step(action)
    if frames:
        rec.grab()


def move(target, seconds, frames=True):
    """Straight-line Cartesian move of the pinch site, re-solving IK each tick."""
    start = d.site_xpos[SITE].copy()
    q = d.qpos[ARM_Q].copy()
    n = max(1, int(seconds * HZ))
    for k in range(1, n + 1):
        s = 0.5 - 0.5 * np.cos(np.pi * k / n)
        q, _ = ik(start + s * (target - start), q)
        step(q, frames)
    for _ in range(int(0.3 * HZ)):
        step(q, frames)


def move_joints(q_target, seconds, frames=True):
    q0 = d.qpos[ARM_Q].copy()
    n = max(1, int(seconds * HZ))
    for k in range(1, n + 1):
        s = 0.5 - 0.5 * np.cos(np.pi * k / n)
        step(q0 + s * (q_target - q0), frames)
    for _ in range(int(0.3 * HZ)):
        step(q_target, frames)


def hold(seconds, frames=True):
    q = d.qpos[ARM_Q].copy()
    for _ in range(int(seconds * HZ)):
        step(q, frames)


def layout(tower_height, held=None):
    """Episode-initial layout: tower, supply blocks, and optionally a block in hand."""
    global gripper
    mujoco.mj_resetData(m, d)
    robot.set_robot_base_pos_yaw(*BASE_POSE)
    supply = iter(SUPPLY + [np.array([0.17, 0.30]), np.array([0.17, 0.38])])
    for i, n in enumerate(BLOCKS):
        if i < tower_height:
            set_block(n, [*TOWER_XY, TABLE_TOP + EDGE / 2 + i * EDGE + 1e-4])
        elif n != held:
            set_block(n, [*next(supply), TABLE_TOP + EDGE / 2 + 1e-4])
    grasp_at = np.array([0.30, -0.05, 0.75])
    global HOME_Q
    q, err = ik(grasp_at, np.deg2rad([0, -20, 180, -146, 0, -50, 90]))
    HOME_Q = q.copy()
    d.qpos[ARM_Q] = q
    gripper = 0.0
    if held is not None:
        set_block(held, grasp_at)
    mujoco.mj_forward(m, d)
    hold(0.6, frames=False)
    if held is not None:
        # Pin the block between the fingers until the grip has closed on it.
        gripper = 1.0
        for _ in range(int(0.8 * HZ)):
            set_block(held, d.site_xpos[SITE].copy())
            hold(1 / HZ, frames=False)
        hold(0.5, frames=False)
    return err


def top_z(height):
    return TABLE_TOP + EDGE / 2 + height * EDGE


HOME_Q = None
report = {}

# Stills: start state (one block), tower of 3, tower of 5.
for h, name in [(1, "start"), (3, "tower3"), (5, "tower5")]:
    report[f"{name}_ik_err_m"] = layout(h)
    hold(1.5, frames=False)
    iio.imwrite(OUT / f"blocktower3d_{name}.png", np.asarray(env.render()))

# Clip 1: a successful stack onto a tower of 4.
layout(4, held="block4")
rec.caption = "1/2  Stack succeeds: block 5 onto a tower of 4"
hold(0.7)
place = np.array([*TOWER_XY, top_z(4)])
move(place + [0, 0, 0.12], 2.0)
move(place + [0, 0, 0.004], 1.4)
gripper = 0.0
hold(0.8)
move(place + [0, 0, 0.15], 1.2)
move_joints(HOME_Q, 1.4)
hold(1.0)
report["success_tower_top_xy_error_m"] = float(
    np.linalg.norm(block_pos("block4")[:2] - TOWER_XY)
)
report["held_block_z_before_release"] = None
report["success_tower_heights_z"] = [round(float(block_pos(n)[2]), 3) for n in BLOCKS[:5]]

# Clip 2: transport too low with a lateral error; the held block sweeps the tower.
layout(5, held="block5")
rec.caption = "2/2  Stack fails: transport too low, held block sweeps a tower of 5"
hold(0.7)
strike_z = TABLE_TOP + EDGE / 2 + 3 * EDGE
move(np.array([TOWER_XY[0] + 0.16, TOWER_XY[1] + 0.01, strike_z]), 1.8)
move(np.array([TOWER_XY[0] - 0.07, TOWER_XY[1] + 0.01, strike_z]), 2.0)
gripper = 0.0
hold(0.4)
move(d.site_xpos[SITE] + [0.0, 0.0, 0.12], 0.8)
move_joints(HOME_Q, 1.6)
rec.caption = "Scattered: the robot must now re-stack k blocks itself, or ask a human"
hold(2.5)
iio.imwrite(OUT / "blocktower3d_scattered.png", np.asarray(env.render()))

scattered = {}
for n in BLOCKS[:6]:
    p = block_pos(n)
    on_table = abs(p[0]) <= 0.30 and abs(p[1]) <= 0.60 and p[2] > TABLE_TOP
    scattered[n] = {"xyz": [round(float(v), 3) for v in p], "on_table": bool(on_table)}
report["after_collapse"] = scattered
report["blocks_still_stacked_on_base"] = int(
    sum(
        np.linalg.norm(block_pos(n)[:2] - TOWER_XY) < 0.02
        and abs(block_pos(n)[2] - (TABLE_TOP + EDGE / 2 + i * EDGE)) < 0.01
        for i, n in enumerate(BLOCKS[:5])
    )
)
iio.mimwrite(OUT / "blocktower3d_stack_and_collapse.mp4", rec.frames, fps=HZ, quality=8)
(OUT / "blocktower3d_render_report.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
