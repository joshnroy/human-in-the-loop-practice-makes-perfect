import kinder.envs.dynamic3d.envs  # noqa: F401
from kinder.envs.dynamic3d.envs import TidyBot3DEnv, TidyBot3DConfig
import mujoco, numpy as np, sys
from pathlib import Path
TASK = Path(__file__).resolve().parents[2] / "docs/experiments/blocktower3d/BlockTower3D-o7.json"
env = TidyBot3DEnv(config=TidyBot3DConfig(act_delta=False, control_frequency=30, camera_width=1280, camera_height=720), task_config_path=str(TASK), num_objects=7, scene_render_camera="task_view", render_mode="rgb_array", scene_bg=True, seed=0)
env.reset(seed=0)
r = env._object_centric_env._robot_env; m, d = r.sim.model.mj_model, r.sim.data.mj_data

s = m.site("robot_pinch_site").id; print("site", d.site_xpos[s], d.site_xmat[s].reshape(3,3))
print("base qpos", r.qpos["base"], "arm", r.qpos["arm"])
import imageio.v2 as iio; iio.imwrite(sys.argv[1], np.asarray(env.render()))
print(env.action_space)
