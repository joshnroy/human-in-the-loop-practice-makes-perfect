"""Prototype probe: can KINDER hold a stable block tower, and does it collapse plausibly?"""
import json, sys
from pathlib import Path
import numpy as np
import kinder.envs.dynamic3d.envs  # noqa: F401
from kinder.envs.dynamic3d.envs import TidyBot3DEnv
import mujoco, imageio.v2 as iio

ROOT = Path(__file__).resolve().parents[2]
TASK = ROOT / "docs/experiments/blocktower3d/BlockTower3D-o7.json"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
EDGE = 0.05; TOP = 0.40; TOWER_XY = np.array([0.02, 0.05])

env = TidyBot3DEnv(task_config_path=str(TASK), num_objects=7, scene_render_camera="task_view", render_mode="rgb_array", seed=0)
env.reset(seed=0)
sim = env._object_centric_env._robot_env.sim
m, d = sim.model.mj_model, sim.data.mj_data
names = [f"block{i}" for i in range(7)]
adr = {n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{n}_joint")] for n in names}
vadr = {n: m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{n}_joint")] for n in names}
supply = {n: d.qpos[adr[n]:adr[n]+7].copy() for n in names}
snapshot = (d.qpos.copy(), d.qvel.copy(), d.ctrl.copy())

def restore():
    d.qpos[:], d.qvel[:], d.ctrl[:] = snapshot; mujoco.mj_forward(m, d)
def place(n, xyz, quat=(1, 0, 0, 0)):
    a = adr[n]; d.qpos[a:a+3] = xyz; d.qpos[a+3:a+7] = quat; d.qvel[vadr[n]:vadr[n]+6] = 0
def build(k, jitter, rng):
    restore()
    for i, n in enumerate(names[:k]):
        xy = TOWER_XY + rng.normal(0, jitter, 2)
        place(n, [*xy, TOP + EDGE/2 + i*EDGE + 1e-4])
    mujoco.mj_forward(m, d)
def run(seconds, hook=None, frames=None, fps=30):
    steps = int(seconds / m.opt.timestep); every = int(1/(fps*m.opt.timestep))
    for s in range(steps):
        if hook: hook(s*m.opt.timestep)
        mujoco.mj_step(m, d)
        if frames is not None and s % every == 0: frames.append(np.asarray(env.render()).copy())
def p(n): return d.qpos[adr[n]:adr[n]+3].copy()

out = {}
rng = np.random.default_rng(0)
for k in (3, 5, 7):
    for jitter in (0.0, 0.003, 0.006):
        ok = 0
        for trial in range(5):
            build(k, jitter, rng); start = {n: p(n) for n in names[:k]}; run(3.0)
            disp = max(np.linalg.norm(p(n) - start[n]) for n in names[:k])
            ok += disp < 0.01
        out[f"k={k} jitter={jitter}"] = f"{ok}/5 stable (<1cm drift over 3s)"
print(json.dumps(out, indent=1))
build(5, 0.002, np.random.default_rng(1)); run(0.5)
iio.imwrite(OUT / "probe_tower5.png", np.asarray(env.render()))
