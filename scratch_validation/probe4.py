"""Trace upstream PlaceShelf into the box step by step."""

import numpy as np
from harness import Setup, UpstreamEnv, check_paths, run_skill

check_paths()
env = UpstreamEnv(scene_bg=True)
env.reset_to_seed(seed=0)
Setup.teleport_object(env, name="cube_0", position=[0.95, 0.45, 0.011], yaw=0.3)
Setup.observe(env)
print(run_skill(env, "PickCubeFromFloor", cube=0))
sk = env.controllers()._skills
orig_drive = UpstreamEnv.drive


def traced(*, ctrl, params, limit=4000):
    orig_step = ctrl.step

    def step():
        a = orig_step()
        c = env.backend().core().get_object("cube_0").get_pose()[0]
        flags = {k: v for k, v in vars(ctrl).items() if isinstance(v, bool)}
        print(
            "base", np.round(sk.data.qpos[sk.ba], 3), "site", np.round(sk.site_pose()[:3, 3], 3),
            "cube", np.round(c, 3), "a", np.round(a[:3], 3), np.round(a[3:10], 2), a[10],
            [k for k, v in flags.items() if v],
        )
        return a

    ctrl.step = step
    out = orig_drive(env, ctrl=ctrl, params=params, limit=limit)
    print("params", params, out)
    return out


UpstreamEnv.drive = lambda self, **kw: traced(**kw)
print(run_skill(env, "PlaceCubeInBox", cube=0))
