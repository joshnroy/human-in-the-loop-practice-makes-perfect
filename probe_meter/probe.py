"""Diagnostic pour-metering probe: one fresh pick, then one pour variant.

usage: probe.py '<json spec>'
spec keys: variant (A|B|E), spout (bool), out (path), video (optional path), params...
  A: tilt, amp, taps, direction ("side"|"axial")
  B: peak, hold, speed
  E: tilt, amp, dur, seed, mu_lo, mu_hi, arrange (bool)   -- current Pour skill
The pour is open loop, so the requested count never changes the motion; every run
uses requested_count=1 and is scored against 1, 2 and 3 afterwards.
"""

import hashlib
import json
import sys
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from hitl_pmp.environments.pouring3d.kitchen import native as kn
from hitl_pmp.environments.pouring3d.kitchen.environment import KitchenEnvironment
from hitl_pmp.environments.pouring3d.kitchen.native import KitchenController, KitchenScene
from hitl_pmp.environments.pouring3d.kitchen.skill_provider import KitchenSkillProvider
from hitl_pmp.environments.pouring3d.potsticker_native import PotstickerScene

spec = json.loads(sys.argv[1])
V = spec["variant"]
REQ = int(spec.get("requested", 1))
assert KitchenScene.HANDLE_TORSIONAL_FRICTION == 0.02
t_start = time.time()

# ---------------------------------------------------------------- scene patches
SLOT_W, SLOT_D = spec.get("slot_w", 0.045), spec.get("slot_d", 0.032)
orig_xml = KitchenScene._create_scene_xml


def lid_strips(p):
    """Thin lid inside the rim, open only in a SLOT_W x SLOT_D slot at the spout."""
    L2, W2, wt, H = p.length / 2, p.width / 2, p.wall_thickness, p.height
    x_spout = L2 + p.spout_flare - wt
    x0 = x_spout - SLOT_D
    ymax = W2 - wt
    hw = SLOT_W / 2
    edges = sorted(set(np.r_[np.linspace(-ymax, -hw, 5), np.linspace(-hw, hw, 6), np.linspace(hw, ymax, 5)].round(6)))
    out = []
    for y1, y2 in zip(edges[:-1], edges[1:]):
        yo = max(abs(y1), abs(y2))
        xh = L2 * np.sqrt(max(0.0, 1 - (yo / W2) ** 2)) - wt
        lo, hi = -xh, xh
        if y2 <= hw + 1e-9 and y1 >= -hw - 1e-9:
            hi = x0
        if hi - lo < 0.002:
            continue
        out.append(((lo + hi) / 2, (y1 + y2) / 2, (hi - lo) / 2, (y2 - y1) / 2))
    return out, H - 0.004


def patched_xml(self):
    root = ET.fromstring(orig_xml(self))
    if spec.get("spout"):
        body = root.find(".//body[@name='pitcher']")
        wall = root.find(".//geom[@name='pitcher_wall_1_0']")
        strips, z = lid_strips(self.get_object("pitcher"))
        for i, (cx, cy, hx, hy) in enumerate(strips):
            g = ET.SubElement(body, "geom", name=f"pitcher_lid_{i}", type="box",
                              pos=f"{cx} {cy} {z}", size=f"{hx} {hy} 0.0015", mass="0.0005")
            for k in ("contype", "conaffinity", "friction", "priority", "solref", "solimp", "condim", "group"):
                if k in wall.attrib:
                    g.set(k, wall.attrib[k])
            g.set("rgba", "0.55 0.6 0.65 0.85")
    if V == "E":
        rng = np.random.default_rng(1000 + int(spec["seed"]))
        mus = rng.uniform(spec.get("mu_lo", 0.08), spec.get("mu_hi", 0.14), len(self.cube_names))
        spec["mus"] = mus.tolist()
        for name, mu in zip(self.cube_names, mus):
            b = root.find(f".//body[@name='{name}']")
            for geom in b.findall("geom"):
                geom.set("friction", f"{mu} 0 0")
    return ET.tostring(root, encoding="unicode")


KitchenScene._create_scene_xml = patched_xml

if V == "E" and spec.get("arrange"):
    orig_respawn = PotstickerScene.respawn_payload_in_pitcher

    def respawn(self):
        orig_respawn(self)
        rng = np.random.default_rng(2000 + int(spec["seed"]))
        names = list(self.cube_names)
        order = rng.permutation(len(names))
        poses = [(np.array(self.get_object(n).get_position()), np.array(self.get_object(n).get_orientation())) for n in names]
        arr = []
        for n, j in zip(names, order):
            pos, quat = poses[j]
            yaw = rng.uniform(-0.08, 0.08)
            r = Rotation.from_quat(quat[[1, 2, 3, 0]])
            r = Rotation.from_euler("z", yaw) * r
            q = r.as_quat()
            pos = pos + np.r_[rng.uniform(-0.002, 0.002, 2), 0]
            self.get_object(n).set_pose(pos, q[[3, 0, 1, 2]])
            arr.append(dict(name=n, slot=int(j), yaw=float(yaw)))
        spec["arrangement"] = arr
        model, data = self._model_and_data()
        mujoco.mj_forward(model, data)

    PotstickerScene.respawn_payload_in_pitcher = respawn

# ------------------------------------------------------------------- tracking
DIR = {"v": None}
orig_wiggle = KitchenController.wiggle_direction


def wiggle(self):
    return orig_wiggle(self) if DIR["v"] is None else DIR["v"]


KitchenController.wiggle_direction = wiggle

env = KitchenEnvironment(requested_count=REQ)
c = env.controller()
m, d = c.model, c.data
names = list(c.scene.cube_names)
trace = []  # (t, phase, n_tray, n_pitcher)
st = {"skill": "", "ref": None, "maxrot": 0.0, "k": 0, "label": "", "verdict": ""}


def hand_in_jug():
    _, jr = c.body_pose(name="pitcher")
    _, hr = c.hand_pose()
    return jr.inv() * hr


video = spec.get("video")
writer = None
if video:
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont

    W, H = 760, 560
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, W), max(m.vis.global_.offheight, H)
    rend = mujoco.Renderer(m, height=H, width=W)
    near = mujoco.MjvCamera()
    near.type = mujoco.mjtCamera.mjCAMERA_FREE
    near.lookat[:] = d.xpos[m.body("tray").id] + [0.0, 0.0, 0.20]
    near.distance, near.azimuth, near.elevation = 0.95, 90.0, -12.0
    big = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    fps = round(4 * c.frequency)
    writer = imageio.get_writer(video, fps=fps, codec="libx264", quality=7, macro_block_size=1)


def frame(hold=1):
    rend.update_scene(d, camera="task_view")
    wide = Image.fromarray(rend.render())
    rend.update_scene(d, camera=near)
    close = Image.fromarray(rend.render())
    canvas = Image.new("RGB", (2 * W, H + 120), (15, 17, 26))
    canvas.paste(wide, (0, 120))
    canvas.paste(close, (W, 120))
    g = ImageDraw.Draw(canvas)
    loc = c.scene.cube_locations()
    g.text((12, 8), f"{st['label']}   |   {st['skill']} - {c.phase}", font=big, fill=(255, 210, 90))
    g.text((12, 46), f"dumplings in skillet: {loc.count('tray')}   in jug: {loc.count('pitcher')}   |   sim t = {d.time:6.1f} s   |   4x speed, every control step", font=small, fill=(230, 230, 230))
    g.text((12, 76), st["verdict"] or "Kitchen Pouring3D metering probe (diagnostic controller variant, throwaway)", font=small, fill=(255, 210, 90))
    for _ in range(hold):
        writer.append_data(np.asarray(canvas))


orig_motor = KitchenController.motor_step


def motor(self, *, target_q, grip):
    orig_motor(self, target_q=target_q, grip=grip)
    st["k"] += 1
    if st["ref"] is not None and self.held == "pitcher":
        st["maxrot"] = max(st["maxrot"], float(np.degrees((hand_in_jug() * st["ref"].inv()).magnitude())))
    if st["skill"] == "pour" and st["k"] % 2 == 0:
        loc = self.scene.cube_locations()
        trace.append((float(d.time), self.phase, loc.count("tray"), loc.count("pitcher")))
    if writer is not None:
        frame()


KitchenController.motor_step = motor

# ------------------------------------------------------------------ variants
def tilt_to(center, target, start=0.0):
    angle = start
    while angle < target:
        angle = min(target, angle + c.TILT_SPEED_DEG_S / c.frequency)
        c.phase = "feedback tilt pitcher"
        c.tracked_step(center=center, angle=angle)
    return angle


def hold(center, angle, steps, phase):
    for _ in range(steps):
        c.phase = phase
        c.tracked_step(center=center, angle=angle)


realised = {}


def pour_A(center):
    tilt, amp, taps = spec["tilt"], spec["amp"], int(spec["taps"])
    tilt_to(center, tilt)
    hold(center, tilt, 10, "tilt-and-tap dwell")
    if spec["direction"] == "axial":
        a = np.deg2rad(tilt)
        DIR["v"] = np.array([np.sin(a), 0.0, np.cos(a)])  # along the jug axis, towards the mouth
    else:
        DIR["v"] = None  # the existing sideways wiggle direction
    devs = []
    for _ in range(taps):
        base = c.hand_pose()[0].copy()
        c.phase = "tap out"
        c.tracked_step(center=center, angle=tilt, offset=amp)
        dvec = DIR["v"] if DIR["v"] is not None else c.wiggle_direction()
        devs.append(float(np.dot(c.hand_pose()[0] - base, dvec)))
        hold(center, tilt, 15, "tap back and rest")
    DIR["v"] = None
    realised["tap_hand_displacement_m"] = devs
    hold(center, tilt, 10, "tilt-and-tap dwell")
    return tilt


def pour_B(center):
    peak, hold_s, speed = spec["peak"], spec["hold"], spec["speed"]
    tilt_to(center, peak)
    hold(center, peak, int(round(hold_s * c.frequency)), "tip hold")
    angle = peak
    floor = 70.0
    t0, a0 = float(d.time), None
    while angle > floor:
        angle = max(floor, angle - speed / c.frequency)
        c.phase = "tip return"
        c.tracked_step(center=center, angle=angle)
    realised["fast_return_cmd_deg_per_s"] = speed
    realised["fast_return_seconds"] = float(d.time) - t0
    return angle


def run_variant_pour():
    if c.held != "pitcher":
        raise ValueError("Pour requires a retained handle grasp")
    c.mode = "joint_lateral"
    c.anticipation_seconds = 0.0
    c.continuous_return = False
    c.scene.requested_count = REQ
    c.outbound, c.mouth_history, c.feedback_trace, c.cutoff_reason = set(), {}, [], None
    center = c.prepare_to_pour()
    mujoco.mj_forward(m, d)
    error = None
    c.calibrate_joint_payload()
    c.joint_pour_active = True
    try:
        angle = pour_A(center) if V == "A" else pour_B(center)
        c.return_pitcher_upright(center=center, angle=angle, start_offset=0.0)
        for _ in range(round(15 * c.frequency)):
            actual = c.hand_pose()[1] * c.rotation_offset.inv()
            tilt = np.degrees(np.arccos(np.clip(actual.apply([0, 0, 1])[2], -1, 1)))
            if tilt < 3:
                break
            c.phase = "feedback return upright"
            c.tracked_step(center=center, angle=0)
        else:
            raise ValueError("Pitcher did not become upright after return")
        c.pause(phase="settle potstickers in pan", seconds=2)
        c.pause(phase="wait for potstickers to settle", seconds=c.pour_settle_seconds - 2)
    except ValueError as exc:
        error = str(exc)
    finally:
        c.joint_pour_active = False
    after = c.scene.physical_snapshot()
    loc = after["locations"]
    return {"error": error, "delivered": loc.count("tray"), "retained": loc.count("pitcher"), "locations": loc, "settled": after["settled"]}


rows = {}
try:
    p = KitchenSkillProvider(env=env)
    st["label"] = spec.get("label", V)
    st["skill"] = "PickPitcher"
    g = p.ground(name="PickPitcher", request=REQ, shrimp=0)
    env.take_action(action=p.encode(ground_skill=g, params=np.array(())))
    rows["pick"] = {k: env.last_info.get(k) for k in ("success", "error")}
    rows["start_locations"] = c.scene.cube_locations()
    st["ref"] = hand_in_jug()
    st["skill"] = "pour"
    if not rows["pick"]["success"]:
        rows["pour"] = {"error": "pick failed"}
    elif V == "E":
        g = p.ground(name=f"Pour{REQ}", request=REQ, shrimp=0)
        env.take_action(action=p.encode(ground_skill=g, params=np.array((spec["tilt"], spec["amp"], spec["dur"]))))
        rows["pour"] = {k: env.last_info.get(k) for k in ("error", "delivered", "retained", "locations", "settled")}
    else:
        rows["pour"] = run_variant_pour()
    rows["pour"]["held_after"] = c.held
    rows["pour"]["kinder_speed_settled"] = bool(c.scene.cubes_settled())
    if writer is not None:
        pr = rows["pour"]
        st["verdict"] = f"RESULT: delivered {pr.get('delivered')} of 3, settled-by-position={pr.get('settled')}, error={pr.get('error')}"
        frame(hold=3 * fps)
finally:
    if writer is not None:
        writer.close()
    final_hash = hashlib.sha256(d.qpos.tobytes()).hexdigest()[:16]
    env.close()

json.dump(dict(spec=spec, **rows, realised=realised, max_jug_rotation_in_hand_deg=st["maxrot"],
               trace=trace, final_qpos_hash=final_hash, wall=time.time() - t_start), open(spec["out"], "w"))
print(spec["out"], rows.get("pour"), realised, st["maxrot"])
