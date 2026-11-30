"""Planning-only: can upstream's own planning stack (PyBulletSim + IKFast IK + BiRRT)
reach the scripted controllers' *leaned* grasps inside the cupboard slots?"""

import numpy as np
from harness import UPSTREAM_HOME, Setup, UpstreamEnv, check_paths
from kinder_models.dynamic3d.utils import PyBulletSim
from pybullet_helpers.geometry import Pose
from pybullet_helpers.inverse_kinematics import inverse_kinematics
from pybullet_helpers.motion_planning import run_motion_planning
from scipy.spatial.transform import Rotation

check_paths()
env = UpstreamEnv(scene_bg=True)
SITE_TO_EE = np.eye(4)
SITE_TO_EE[:3, 3] = [0.0, 0.0005, -0.0052]


def to_pose(m):
    m = m @ SITE_TO_EE
    return Pose(tuple(m[:3, 3]), tuple(Rotation.from_matrix(m[:3, :3]).as_quat()))


def check(sim, x, robot, base, arm, hand):
    xx = x.copy()
    for k, v in zip(("pos_base_x", "pos_base_y", "pos_base_rot"), base, strict=True):
        xx.set(robot, k, float(v))
    for i, v in enumerate(arm):
        xx.set(robot, f"pos_arm_joint{i + 1}", float(v))
    sim.set_state(xx)
    try:
        q = inverse_kinematics(sim.robot, to_pose(hand), set_joints=False)
    except BaseException as e:  # noqa: BLE001
        return f"IK fail ({type(e).__name__})"
    sim.set_state(xx)
    plan = run_motion_planning(sim.robot, sim.get_robot_joints(), q, collision_bodies=sim.get_collision_bodies(),
                               seed=0, physics_client_id=sim.physics_client_id)
    return "plan ok" if plan is not None else "IK ok, no plan"


for seed in range(5):
    env.reset_to_seed(seed=seed)
    sk = env.controllers()._skills
    x = env.oc()
    robot = x.get_object_from_name("robot")
    sim = PyBulletSim(x)
    start_arm = sk.data.qpos[sk.qa].copy()
    wg = sk.wiper_grasp(kind="shelf")
    res = {}
    for label, arm in (("start_arm", start_arm), ("upstream_home", UPSTREAM_HOME)):
        for bx in (0.8, 0.72, 0.64):
            res[f"wiper {label} bx={bx}"] = check(sim, x, robot, (bx, wg[1, 3], 0.0), arm, wg)
    cube = f"cube_{seed}"
    cands = sk.shelf_cube_pose(cube=cube, centre=sk.cube_position(cube=cube))
    ok = 0
    for grasp, _ in cands[:6]:
        r = check(sim, x, robot, (0.8, grasp[1, 3], 0.0), UPSTREAM_HOME, grasp)
        res.setdefault("cube grasps", []).append(r)
    # Upstream's own top-down grasp on a shelf cube, for contrast
    c = x.get_object_from_name(cube)
    from kinder_models.dynamic3d.utils import GRASP_TRANSFORM_TO_OBJECT
    from pybullet_helpers.geometry import multiply_poses
    cp = Pose(tuple(x.get(c, k) for k in "xyz"), (0, 0, 0, 1))
    td = multiply_poses(cp, GRASP_TRANSFORM_TO_OBJECT)
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(td.orientation).as_matrix()
    m[:3, 3] = td.position
    res["cube top-down upstream grasp"] = check(sim, x, robot, (0.8, cp.position[1], 0.0), UPSTREAM_HOME, m @ np.linalg.inv(SITE_TO_EE))
    print(seed, res, flush=True)
    sim.close()
