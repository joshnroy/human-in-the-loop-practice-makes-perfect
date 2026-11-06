"""Restore one recorded PickFood start state under a counter variant and plan only.

Usage: replan.py <states.json> <index> <variant> <out.json>
"""

import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import pybullet as p

from hitl_pmp.environments.racktoserving3d.backend import RackServingBackend
from hitl_pmp.environments.racktoserving3d.config import RackServingConfig
from hitl_pmp.environments.racktoserving3d.controllers import RackControllers
from hitl_pmp.environments.racktoserving3d.food import RackFoodController
from hitl_pmp.environments.racktoserving3d.planning import RackPyBulletSim
from hitl_pmp.recording.run_record.reader import RunRecordReader

VARIANTS = {
    "baseline": {},
    "w0.7": {"counter_width": 0.7},
    "w0.5": {"counter_width": 0.5},
    "shallow": {"counter_x_min": 1.08, "counter_x_max": 1.65},
    "w0.5_shallow": {"counter_width": 0.5, "counter_x_min": 1.08, "counter_x_max": 1.65},
}
RUNS = Path("/home/josh/Documents/repos/research/hitl-pmp-results/rack-80k-practice-videos-20261106")
WELDED = ("box_0", "rack_0")

states_path, index, variant, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
record = json.loads(Path(states_path).read_text())[index]
header = RunRecordReader.header(path=RUNS / record["run"] / "recording.jsonl")
scene = {k: v for k, v in header.scene.items() if k in RackServingConfig.model_fields}
config = RackServingConfig.model_validate({**scene, **VARIANTS[variant]})
backend = RackServingBackend(config=config, scene_bg=False)
backend.reset(seed=0)
controllers = RackControllers(backend=backend)
controllers.initialize()
model, data = backend.model(), backend.data()
state = record["state"]
for joint, value in zip(RackServingBackend.ROBOT_JOINTS, state["robot_joints"], strict=True):
    data.qpos[model.jnt_qposadr[model.joint(joint).id]] = float(value)
grip = float(state["robot"][3])
controllers.shelf.grip = grip
names = (*backend.cube_names, backend.wiper_name)
for name in (*names, *WELDED):
    pose = np.asarray(state[name][-7:], dtype=float)
    if name in WELDED:
        backend.core().get_object(name).set_pose(pose[:3], pose[3:])
        continue
    address = model.jnt_qposadr[model.joint(f"{name}_joint").id]
    data.qpos[address : address + 7] = pose
data.qvel[:] = 0.0
mujoco.mj_forward(model, data)

# Restore fidelity: the restored motion_state must equal the recorded one.
restored = backend.motion_state()
err = {
    name: float(np.max(np.abs(np.asarray(restored[name][-7:]) - np.asarray(state[name][-7:]))))
    for name in (*names, *WELDED)
}
err["robot_joints"] = float(
    np.max(np.abs(np.asarray(restored["robot_joints"]) - np.asarray(state["robot_joints"])))
)
held = {n: bool(backend.held(name=n)) for n in names}

# Off-footprint: anything resting at counter height outside the variant counter's rectangle.
off = []
for name in names:
    x, y, z = (float(v) for v in state[name][-7:-4])
    on_counter_height = abs(z - config.counter_height) < 0.08
    inside = config.counter_x_min <= x <= config.counter_x_max and abs(y) <= config.counter_width / 2
    if on_counter_height and not inside:
        off.append(name)

# Mirror check: PyBullet's counter AABB vs the config's counter top rectangle.
sim = RackPyBulletSim.from_shelf(shelf=controllers.shelf)
body = sim._mirrored["cupboard_1"]  # noqa: SLF001
lo = np.array([np.inf] * 3)
hi = -lo
for link in range(-1, p.getNumJoints(body, physicsClientId=sim.physics_client_id)):
    a, b = p.getAABB(body, link, physicsClientId=sim.physics_client_id)
    lo, hi = np.minimum(lo, a), np.maximum(hi, b)
sim.close()
mirror = {"aabb_lo": lo.tolist(), "aabb_hi": hi.tolist()}

food = RackFoodController(controllers=controllers)
t0 = time.monotonic()
try:
    plan, grasp, pre, stance = food._plan_pick_from_here(name=record["target"])  # noqa: SLF001
    result = {"planned": True, "stance": [float(v) for v in stance], "error": None}
except BaseException as exc:  # noqa: BLE001
    result = {"planned": False, "error": f"{type(exc).__name__}: {exc}"}
result.update(
    run=record["run"],
    seq=record["seq"],
    index=index,
    variant=variant,
    seconds=time.monotonic() - t0,
    restore_err=err,
    held=held,
    off_footprint=off,
    mirror=mirror,
    original_error=record["error"],
)
Path(out_path).write_text(json.dumps(result))
print(variant, record["run"], record["seq"], result["planned"], round(result["seconds"], 1), off)
