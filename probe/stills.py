"""One still (oblique + top close-up) of every refused PickFood start state, as recorded.

Usage: stills.py <out_dir> <states.json>...
"""

import json
import re
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from hitl_pmp.environments.racktoserving3d.recording import RackServingReplayRenderer
from hitl_pmp.recording.run_record.reader import RunRecordReader

RUNS = Path("/home/josh/Documents/repos/research/hitl-pmp-results/rack-80k-practice-videos-20261106")
VIEW, HEAD = 480, 64
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
CAMS = (([1.45, 0.0, 0.95], 2.1, 35, -38), ([1.40, 0.0, 0.92], 0.80, 180, -89.5))


def project(cam: mujoco.MjvCamera, fovy: float, point: np.ndarray) -> tuple[float, float] | None:
    az, el = np.radians(cam.azimuth), np.radians(cam.elevation)
    fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    pos = np.asarray(cam.lookat) - cam.distance * fwd
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    v = point - pos
    z = v @ fwd
    if z <= 0:
        return None
    f = (VIEW / 2) / np.tan(np.radians(fovy) / 2)
    return VIEW / 2 + f * (v @ right) / z, VIEW / 2 - f * (v @ up) / z


def short(error: str) -> str:
    counts = {k: int(n) for k, n in re.findall(r"(stance blocked|hover|deadline): (\d+)", error)}
    prefix = "after escape: " if error.startswith("after escaping") else ""
    return prefix + "no collision-free food grasp (" + ", ".join(f"{k} {v}" for k, v in counts.items()) + ")"


renderer = None
extra = None
cams = []
index = []
for path in sys.argv[2:]:
    for i, rec in enumerate(json.loads(Path(path).read_text())):
        if not (rec["error"] and "No collision-free" in rec["error"]):
            continue
        if renderer is None:
            header = RunRecordReader.header(path=RUNS / rec["run"] / "recording.jsonl")
            renderer = RackServingReplayRenderer(
                scene=header.scene, scene_bg=True, width=VIEW, height=VIEW
            )
        renderer.show(state=rec["state"])
        backend = renderer._built()  # noqa: SLF001
        model, data = backend.model(), backend.data()
        if extra is None:
            extra = mujoco.Renderer(model, height=VIEW, width=VIEW)
            for lookat, distance, azimuth, elevation in CAMS:
                c = mujoco.MjvCamera()
                c.lookat[:] = lookat
                c.distance, c.azimuth, c.elevation = distance, azimuth, elevation
                cams.append(c)
        target = rec["target"]
        pose = np.asarray(rec["state"][target][-7:], dtype=float)
        centre = pose[:3]
        tilt = float(
            np.degrees(
                np.arccos(
                    np.clip(Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()[2, 2], -1, 1)
                )
            )
        )
        location = backend.location(name=target)
        locs = {n: backend.location(name=n) for n in backend.cube_names}
        panels = []
        for c in cams:
            extra.update_scene(data, camera=c)
            img = Image.fromarray(extra.render().copy())
            uv = project(c, float(model.vis.global_.fovy), centre)
            draw = ImageDraw.Draw(img)
            if uv is not None:
                u, v = uv
                r = 26 if c.distance < 1 else 16
                draw.ellipse([u - r, v - r, u + r, v + r], outline=(255, 0, 255), width=4)
                draw.line([u + r + 30, v - r - 30, u + r * 0.7, v - r * 0.7], fill=(255, 0, 255), width=4)
            panels.append(img)
        canvas = Image.new("RGB", (2 * VIEW, VIEW + HEAD), (20, 20, 20))
        for k, img in enumerate(panels):
            canvas.paste(img, (k * VIEW, HEAD))
        draw = ImageDraw.Draw(canvas)
        caption1 = (
            f"{rec['run']}  practice step {rec['start_step']}  session {rec['cycle']}  "
            f"seq {rec['seq']}  target {target} ({location}, tilt {tilt:.0f} deg)"
        )
        draw.text((8, 6), caption1, fill=(255, 255, 255), font=font)
        draw.text((8, 30), short(rec["error"]), fill=(255, 120, 120), font=font)
        name = f"{rec['run']}_seq{rec['seq']:04d}.png"
        canvas.save(out_dir / name)
        index.append({
            "file": name,
            "run": rec["run"],
            "seq": rec["seq"],
            "step": rec["start_step"],
            "cycle": rec["cycle"],
            "target": target,
            "location": location,
            "tilt_deg": tilt,
            "centre": centre.tolist(),
            "locations": locs,
            "short": short(rec["error"]),
            "state_index": i,
        })
        print(name, location, round(tilt), flush=True)
(out_dir / "index.json").write_text(json.dumps(index, indent=1))
