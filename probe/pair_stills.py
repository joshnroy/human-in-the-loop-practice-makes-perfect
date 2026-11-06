"""Same recorded state on baseline and a variant counter, with the planned stance if any.

Usage: pair_stills.py <out.png> <states.json> <index> <variant> <plans_dir>
"""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hitl_pmp.environments.racktoserving3d.recording import RackServingReplayRenderer
from hitl_pmp.recording.run_record.reader import RunRecordReader

sys.path.insert(0, str(Path(__file__).parent))
VARIANTS = {
    "baseline": {},
    "w0.5": {"counter_width": 0.5},
    "w0.5_shallow": {"counter_width": 0.5, "counter_x_min": 1.08, "counter_x_max": 1.65},
}
RUNS = Path("/home/josh/Documents/repos/research/hitl-pmp-results/rack-80k-practice-videos-20261106")
VIEW, HEAD = 520, 52
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
out, states, index, variant, plans = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], Path(sys.argv[5])
rec = json.loads(Path(states).read_text())[index]
header = RunRecordReader.header(path=RUNS / rec["run"] / "recording.jsonl")
cam = mujoco.MjvCamera()
cam.lookat[:] = [1.2, -0.25, 0.6]
cam.distance, cam.azimuth, cam.elevation = 3.4, 180, -89.5
panels = []
for var in ("baseline", variant):
    scene = {**header.scene, **VARIANTS[var]}
    renderer = RackServingReplayRenderer(scene=scene, scene_bg=True, width=VIEW, height=VIEW)
    renderer.show(state=rec["state"])
    backend = renderer._built()  # noqa: SLF001
    model, data = backend.model(), backend.data()
    plan = json.loads((plans / f"{rec['run']}_{index}_{var}.json").read_text())
    if plan["planned"]:
        x, y, th = plan["stance"]
        for axis, value in (("x", x), ("y", y), ("th", th)):
            data.qpos[model.jnt_qposadr[model.joint(f"robot_joint_{axis}").id]] = value
        mujoco.mj_forward(model, data)
    r = mujoco.Renderer(model, height=VIEW, width=VIEW)
    r.update_scene(data, camera=cam)
    img = Image.fromarray(r.render().copy())
    d = ImageDraw.Draw(img)
    verdict = (
        f"PLANS: robot shown at chosen stance ({x:.2f}, {y:.2f})"
        if plan["planned"]
        else "REFUSES: robot shown where the call started"
    )
    d.rectangle([0, 0, VIEW, 24], fill=(0, 0, 0))
    d.text((6, 4), f"{var}: {verdict}", fill=(255, 255, 255), font=font)
    panels.append(img)
canvas = Image.new("RGB", (2 * VIEW, VIEW + HEAD), (20, 20, 20))
for k, img in enumerate(panels):
    canvas.paste(img, (k * VIEW, HEAD))
ImageDraw.Draw(canvas).text(
    (8, 16),
    f"{rec['run']} practice step {rec['start_step']} session {rec['cycle']} seq {rec['seq']}  "
    f"PickFood target {rec['target']}  (top view; plate above the rack; counter outline is the variant)",
    fill=(255, 255, 255),
    font=font,
)
canvas.save(out)
print(out)
