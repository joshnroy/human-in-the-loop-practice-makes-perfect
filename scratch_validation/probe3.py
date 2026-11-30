"""Diagnostics: site vs PyBullet EE frame; why PickWiperOri does not plan; where the
box place drops the cube."""

import numpy as np
from harness import Setup, UpstreamEnv, check_paths, run_skill
from kinder_models.dynamic3d.utils import PyBulletSim
from pybullet_helpers.geometry import Pose, multiply_poses
from pybullet_helpers.inverse_kinematics import inverse_kinematics
from pybullet_helpers.motion_planning import run_motion_planning
from kinder_models.dynamic3d.utils import WIPER_TRANSFORM_TO_OBJECT
from scipy.spatial.transform import Rotation

check_paths()
env = UpstreamEnv(scene_bg=True)
env.reset_to_seed(seed=0)
sk = env.controllers()._skills
x = env.oc()
sim = PyBulletSim(x)
sim.set_state(x)
ee = sim.get_ee_pose()
site = sk.site_pose()
print("pybullet ee", np.round(ee.position, 4), np.round(ee.orientation, 4))
print("mujoco site", np.round(site[:3, 3], 4), np.round(Rotation.from_matrix(site[:3, :3]).as_quat(), 4))
E = np.eye(4)
E[:3, :3] = Rotation.from_quat(ee.orientation).as_matrix()
E[:3, 3] = ee.position
print("site->ee\n", np.round(np.linalg.inv(site) @ E, 4))

w = x.get_object_from_name("wiper_0")
wp = Pose(tuple(x.get(w, k) for k in "xyz"), tuple(x.get(w, k) for k in ("qx", "qy", "qz", "qw")))
print("wiper", np.round(wp.position, 3), np.round(wp.orientation, 3))
r = x.get_object_from_name("robot")
for bx in (0.8, 0.7, 0.6):
    xx = x.copy()
    xx.set(r, "pos_base_x", bx)
    xx.set(r, "pos_base_y", float(wp.position[1]))
    xx.set(r, "pos_base_rot", 0.0)
    sim.set_state(xx)
    tgt = multiply_poses(wp, WIPER_TRANSFORM_TO_OBJECT)
    try:
        q = inverse_kinematics(sim.robot, tgt, set_joints=False)
        print(bx, "IK ok", np.round(q[:7], 2))
        plan = run_motion_planning(sim.robot, sim.get_robot_joints(), q, collision_bodies=sim.get_collision_bodies(), seed=0, physics_client_id=sim.physics_client_id)
        print("   plan", None if plan is None else len(plan))
    except BaseException as e:  # noqa: BLE001
        print(bx, "IK fail", type(e).__name__, str(e)[:100])

# Box place
env.reset_to_seed(seed=0)
Setup.teleport_object(env, name="cube_0", position=[0.95, 0.45, 0.011], yaw=0.3)
Setup.observe(env)
print(run_skill(env, "PickCubeFromFloor", cube=0))
print("cube in hand at", np.round(env.backend().core().get_object("cube_0").get_pose()[0], 3), "site", np.round(sk.site_pose()[:3, 3], 3))
print(run_skill(env, "PlaceCubeInBox", cube=0))
print("cube after", np.round(env.backend().core().get_object("cube_0").get_pose()[0], 3), "base", np.round(sk.data.qpos[sk.ba], 3))
