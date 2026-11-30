"""Trace upstream (gated) place-on-shelf: commanded EE target vs achieved site."""

import numpy as np
from harness import Setup, UpstreamEnv, check_paths, run_skill

check_paths()
env = UpstreamEnv(scene_bg=True, gate=True)
env.reset_to_seed(seed=0)
Setup.teleport_object(env, name="cube_0", position=[1.235, 0.0, 0.06], yaw=0.4)
Setup.observe(env)
env.u_pick_cube(cube="cube_0", in_box=True)
Setup.observe(env)
print("held:", ("HoldingCube", ("robot", "cube_0")) in env.current_state.abstract_atoms)
sk = env.controllers()._skills
orig = UpstreamEnv.drive


def traced(self, *, ctrl, params, limit=4000):
    n = [0]
    orig_step = ctrl.step

    def step():
        a = orig_step()
        n[0] += 1
        if n[0] % 15 == 0:
            c = env.backend().core().get_object("cube_0").get_pose()[0]
            print(n[0], "base", np.round(sk.data.qpos[sk.ba], 2), "site", np.round(sk.site_pose()[:3, 3], 3),
                  "cube", np.round(c, 3), "grip", a[10], [k for k, v in vars(ctrl).items() if v is True])
        return a

    ctrl.step = step
    out = orig(self, ctrl=ctrl, params=params, limit=limit)
    import kinder_models.dynamic3d.shelf.parameterized_skills as SP
    print("params", np.round(params, 3), "ARM target", SP.ARM_MOVEMENT_CUPBOARD, out)
    if out["stage"] != "plan":
        sim = ctrl._pybullet_sim
        print("plan final ee (pybullet fk of approach end):")
        fin = ctrl._approach_start_joints + ctrl._approach_traj_dir * float(ctrl._approach_trajectory[-1])
        sim.robot.set_joints(list(fin) + [0.0] * 6)
        print("   ", np.round(sim.get_ee_pose().position, 3))
    return out


UpstreamEnv.drive = traced
env.u_place(cube="cube_0", where="shelf")
print("final cube", np.round(env.backend().core().get_object("cube_0").get_pose()[0], 3))
