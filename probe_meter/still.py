"""Render the spout-lid jug from above and the side; usage: still.py out.png"""

import json
import sys

sys.argv = [sys.argv[0], json.dumps({"variant": "B", "spout": True, "out": "/dev/null"}), sys.argv[1]]
out = sys.argv[2]
exec(open(__file__.replace("still.py", "probe.py")).read().split("# ------------------------------------------------------------------- tracking")[0])
import mujoco
from PIL import Image

env = KitchenEnvironment(requested_count=1)
c = env.controller()
m, d = c.model, c.data
r = mujoco.Renderer(m, height=480, width=640)
imgs = []
for az, el in ((90, -89), (0, -35), (180, -30)):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = m.body("pitcher").id
    cam.distance, cam.azimuth, cam.elevation = 0.35, az, el
    r.update_scene(d, camera=cam)
    imgs.append(Image.fromarray(r.render()))
canvas = Image.new("RGB", (640 * 3, 480))
for i, im in enumerate(imgs):
    canvas.paste(im, (640 * i, 0))
canvas.save(out)
print("lid strips", len([g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("pitcher_lid")]))
env.close()
