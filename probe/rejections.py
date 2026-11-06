"""Why PickFood rejects candidates: one rendered representative per rejection reason.

Hooks (this probe process only, never library code) record each candidate plan_reach
tries, how far it got (stance check, hover IK, descent check, paths) and, from the
run's own check_configuration, the base/arm it was rejected at and the robot contacts
(dist <= 0) in the planner's scratch data at that moment.

Usage: rejections.py <run> <seq> <variant> <out_dir>
"""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hitl_pmp.environments.racktoserving3d import food as F
from hitl_pmp.environments.racktoserving3d import planning as P
from hitl_pmp.environments.racktoserving3d.backend import RackServingBackend
from hitl_pmp.environments.racktoserving3d.config import RackServingConfig
from hitl_pmp.environments.racktoserving3d.controllers import RackControllers
from hitl_pmp.environments.racktoserving3d.recording import RackServingReplayRenderer
from hitl_pmp.recording.run_record.reader import RunRecordReader
from hitl_pmp.environments.sweepoffshelf3d.scripted_skills import SkillFailed

sys.path.insert(0, str(Path(__file__).parent))
from tally import categories  # noqa: E402

VARIANTS = {"baseline": {}, "w0.5": {"counter_width": 0.5}}
RUNS = Path("/home/josh/Documents/repos/research/hitl-pmp-results/rack-80k-practice-videos-20261106")
STATES = Path("/home/josh/Documents/repos/research/hitl-pmp-results/rack-counter-probe-20261106/states")
WELDED = ("box_0", "rack_0")
VIEW, HEAD = 520, 112
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)

run, seq, variant, out_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
out_dir.mkdir(parents=True, exist_ok=True)
rec = next(r for r in json.loads((STATES / f"{run}.json").read_text()) if r["seq"] == seq)
header = RunRecordReader.header(path=RUNS / run / "recording.jsonl")
scene = {**header.scene, **VARIANTS[variant]}
config = RackServingConfig.model_validate({k: v for k, v in scene.items() if k in RackServingConfig.model_fields})
state = rec["state"]


def restore(backend: RackServingBackend) -> None:
    model, data = backend.model(), backend.data()
    for joint, value in zip(RackServingBackend.ROBOT_JOINTS, state["robot_joints"], strict=True):
        data.qpos[model.jnt_qposadr[model.joint(joint).id]] = float(value)
    for name in (*backend.cube_names, backend.wiper_name, *WELDED):
        pose = np.asarray(state[name][-7:], dtype=float)
        if name in WELDED:
            backend.core().get_object(name).set_pose(pose[:3], pose[3:])
            continue
        address = model.jnt_qposadr[model.joint(f"{name}_joint").id]
        data.qpos[address : address + 7] = pose
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


backend = RackServingBackend(config=config, scene_bg=False)
backend.reset(seed=0)
controllers = RackControllers(backend=backend)
controllers.initialize()
restore(backend)
controllers.shelf.grip = float(state["robot"][3])
shelf = controllers.shelf
model = shelf.model

# ---------------------------------------------------------------- hooks
RECORDS: list[dict] = []
cur: dict = {"c": None, "phase": None}


def capture(*, base: np.ndarray, arm: np.ndarray, message: str) -> dict:
    scratch = shelf.ik_data
    robot = set(shelf.robot_geoms)
    contacts = []
    for contact in scratch.contact[: int(scratch.ncon)]:
        if contact.dist <= 0 and (contact.geom1 in robot or contact.geom2 in robot):
            names = [
                model.geom(g).name or f"{model.body(model.geom_bodyid[g]).name}/geom_{g}"
                for g in (contact.geom1, contact.geom2)
            ]
            contacts.append({"pos": [float(v) for v in contact.pos], "dist": float(contact.dist), "geoms": names})
    return {"base": [float(v) for v in base], "arm": [float(v) for v in arm], "message": message[:300], "contacts": contacts}


orig_check = F._FoodMotion.check_configuration  # noqa: SLF001


def check(self, *, base, arm, holding, inflate=0.0):  # noqa: ANN001, ANN202
    try:
        return orig_check(self, base=base, arm=arm, holding=holding, inflate=inflate)
    except SkillFailed as exc:
        if cur["c"] is not None:
            cur["c"]["fails"][cur["phase"]] = capture(base=np.asarray(base), arm=np.asarray(arm), message=str(exc))
        raise


F._FoodMotion.check_configuration = check  # noqa: SLF001

orig_fg = P.ScraperMotionPlanner.free_goal


def free_goal(**kwargs):  # noqa: ANN003, ANN202
    c = cur["c"]
    if c is not None:
        cur["phase"] = "hover"
        c["reached"] = "hover"
    result = orig_fg(**kwargs)
    if c is not None:
        c["hover_found"] = result is not None
    return result


P.ScraperMotionPlanner.free_goal = staticmethod(free_goal)
orig_pr = P.ScraperMotionPlanner.plan_reach


def plan_reach(*, candidates, **kwargs):  # noqa: ANN001, ANN003, ANN202
    def gen():  # noqa: ANN202
        for c in candidates:
            r = {
                "stance": [float(v) for v in c.stance],
                "position": [float(v) for v in c.position],
                "rotation": np.asarray(c.rotation, dtype=float).tolist(),
                "grasp": np.asarray(c.payload[0], dtype=float).tolist(),
                "reached": "stance",
                "fails": {},
                "hover": None,
                "hover_found": None,
                "contact_reason": None,
            }
            RECORDS.append(r)
            cur["c"], cur["phase"] = r, "stance"
            inner = c.contact

            def contact(stance, hover, _inner=inner, _r=r):  # noqa: ANN001, ANN202, PLR0917
                cur["phase"] = "descent"
                _r["reached"] = "descent"
                _r["hover"] = [float(v) for v in hover]
                why = _inner(stance, hover)
                _r["contact_reason"] = why
                cur["phase"] = "path"
                if why is None:
                    _r["reached"] = "path"
                return why

            yield c.model_copy(update={"contact": contact})
        cur["c"] = None

    return orig_pr(candidates=gen(), **kwargs)


P.ScraperMotionPlanner.plan_reach = staticmethod(plan_reach)

# ---------------------------------------------------------------- plan
food = F.RackFoodController(controllers=controllers)
grasps = [np.asarray(g) for g in food._grasp_candidates(name=rec["target"])]  # noqa: SLF001
restore(backend)
try:
    planned = food._plan_pick_from_here(name=rec["target"])  # noqa: SLF001
    outcome, chosen_stance = "PLANS", [float(v) for v in planned[3]]
except BaseException as exc:  # noqa: BLE001
    outcome, chosen_stance = f"REFUSES: {str(exc)[:80]}", None
cur["c"] = None
F._FoodMotion.check_configuration = orig_check  # noqa: SLF001


def grasp_index(r: dict) -> int:
    g = np.asarray(r["grasp"])
    return next((i for i, x in enumerate(grasps) if np.allclose(x, g, atol=1e-9)), -1)


def reason(r: dict) -> str:
    if r["reached"] == "stance":
        return "stance blocked (base at home arm)"
    if r["hover_found"] is False:
        return "hover (no IK/collision-free pre-grasp)"
    if r["contact_reason"] is not None:
        return next(iter(categories("(" + r["contact_reason"] + ": 1)")), "descent: " + r["contact_reason"])
    return "base/arm path" if r is not RECORDS[-1] or chosen_stance is None else "PLANNED"


groups: dict[str, list[dict]] = {}
for r in RECORDS:
    r["reason"] = reason(r)
    r["grasp_index"] = grasp_index(r)
    groups.setdefault(r["reason"], []).append(r)


def depth(r: dict, phase: str) -> float:
    contacts = (r["fails"].get(phase) or {}).get("contacts") or []
    return min((c["dist"] for c in contacts), default=-np.inf)


def representative(name: str, rows: list[dict]) -> tuple[dict, str | None]:
    """The candidate that got furthest: the shallowest worst contact at its failing check."""
    if name.startswith("stance"):
        return max(rows, key=lambda r: depth(r, "stance")), "stance"
    if name.startswith("hover"):
        # The last IK sample the collision check rejected, shallowest across candidates;
        # a candidate whose IK never reached a collision check has no contact to show.
        with_fail = [r for r in rows if r["fails"].get("hover")]
        if with_fail:
            return max(with_fail, key=lambda r: depth(r, "hover")), "hover"
        return rows[0], None
    if name == "PLANNED":
        return rows[0], "planned"
    phase = "descent" if any(r["fails"].get("descent") for r in rows) else "path"
    return max(rows, key=lambda r: depth(r, phase)), phase


# ---------------------------------------------------------------- render
renderer = RackServingReplayRenderer(scene=scene, scene_bg=True, width=VIEW, height=VIEW)
renderer.show(state=state)
rb = renderer._built()  # noqa: SLF001
rm, rd = rb.model(), rb.data()
arm_names = [model.joint(j).name for j in shelf.joints]
home_arm = np.asarray(shelf.home_arm, dtype=float)[:7]
target_centre = np.asarray(state[rec["target"]][-7:-4], dtype=float)
gl = mujoco.Renderer(rm, height=VIEW, width=VIEW)


def pose_robot(base: list[float], arm: np.ndarray) -> None:
    renderer.show(state=state)
    for axis, value in zip(("x", "y", "th"), base, strict=True):
        rd.qpos[rm.jnt_qposadr[rm.joint(f"robot_joint_{axis}").id]] = value
    for name, value in zip(arm_names, arm, strict=True):
        rd.qpos[rm.jnt_qposadr[rm.joint(name).id]] = value
    mujoco.mj_forward(rm, rd)


def add(scn: mujoco.MjvScene, kind: int, size, pos, mat, rgba) -> None:  # noqa: ANN001
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(
        scn.geoms[scn.ngeom], kind, np.asarray(size, float), np.asarray(pos, float),
        np.asarray(mat, float).reshape(9), np.asarray(rgba, np.float32),
    )
    scn.ngeom += 1


def view(lookat, distance, azimuth, elevation, markers) -> Image.Image:  # noqa: ANN001
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    gl.update_scene(rd, camera=cam)
    for m in markers:
        add(gl.scene, *m)
    return Image.fromarray(gl.render().copy())


index = []
eye = np.eye(3)
for name, rows in sorted(groups.items(), key=lambda kv: -len(kv[1])):
    r, phase = representative(name, rows)
    fail = r["fails"].get(phase) if phase else None
    markers = []
    if fail is not None:
        arm = np.asarray(fail["arm"])
        base = fail["base"]
    else:
        arm, base = home_arm, r["stance"]
    pose_robot(base, arm)
    focus = target_centre
    if fail and fail["contacts"]:
        pts = np.array([c["pos"] for c in fail["contacts"]])
        focus = pts.mean(axis=0)
        for c in fail["contacts"]:
            markers.append((mujoco.mjtGeom.mjGEOM_SPHERE, [0.012, 0, 0], c["pos"], eye, [1, 0, 0, 0.9]))
    if name.startswith("hover") or name == "PLANNED" or fail is None:
        # Ghost gripper at the pre-grasp the IK could not reach collision-free.
        rot = np.asarray(r["rotation"])
        pos = np.asarray(r["position"])
        markers.append((mujoco.mjtGeom.mjGEOM_BOX, [0.01, 0.04, 0.015], pos, rot, [0, 0.9, 1, 0.45]))
        tip = pos + 0.06 * rot[:, 2]
        markers.append((mujoco.mjtGeom.mjGEOM_SPHERE, [0.008, 0, 0], tip, eye, [0, 0.9, 1, 0.9]))
    markers.append((mujoco.mjtGeom.mjGEOM_SPHERE, [0.006, 0, 0], target_centre, eye, [1, 0, 1, 0.9]))
    s = np.asarray(r["stance"])
    az = float(np.degrees(np.arctan2(target_centre[1] - s[1], target_centre[0] - s[0]))) + 35
    close = view(focus, 0.55, az, -30, markers)
    wide = view([(s[0] + target_centre[0]) / 2, (s[1] + target_centre[1]) / 2, 0.7], 2.4, az, -35, markers)
    canvas = Image.new("RGB", (2 * VIEW, VIEW + HEAD), (20, 20, 20))
    canvas.paste(close, (0, HEAD))
    canvas.paste(wide, (VIEW, HEAD))
    d = ImageDraw.Draw(canvas)
    pen = (
        f"deepest contact {1000 * min(c['dist'] for c in fail['contacts']):.1f} mm"
        if fail and fail["contacts"]
        else "no contact recorded at the rejecting check"
    )
    pairs = sorted({f"{c['geoms'][0]} x {c['geoms'][1]}" for c in (fail or {}).get("contacts", [])})[:4]
    lines = [
        f"{run} seq {seq} [{variant} counter]  target {rec['target']}  outcome: {outcome[:70]}",
        f"REASON: {name}   ({len(rows)}/{len(RECORDS)} candidates)   grasp #{r['grasp_index']}  "
        f"stance ({s[0]:.2f}, {s[1]:.2f}, {s[2]:.2f} rad)",
        ("PLANNED: robot at the chosen stance, cyan ghost = its pre-grasp" if name == "PLANNED" else f"{pen}; rejected at: {phase or 'pre-grasp hover (PyBullet IK + collision sampling found no configuration)'}")
        + (f"; cyan ghost = pre-grasp gripper pose at ({r['position'][0]:.3f}, {r['position'][1]:.3f}, {r['position'][2]:.3f})" if name.startswith("hover") else ""),
        "contacts: " + ("; ".join(pairs) if pairs else "-"),
        "check said: " + ((fail or {}).get("message") or r.get("contact_reason") or "-")[:120],
    ]
    for k, text in enumerate(lines):
        d.text((8, 4 + 21 * k), text, fill=(255, 120, 120) if k == 1 else (255, 255, 255), font=font)
    fname = f"{run}_seq{seq:04d}_{variant}_{name.split(' (')[0].replace(' ', '-').replace('/', '-')}.png"
    canvas.save(out_dir / fname)
    index.append({"file": fname, "reason": name, "count": len(rows), "total": len(RECORDS), "caption": lines})
    print(fname, flush=True)
from collections import Counter  # noqa: E402

blockers = {}
for name, rows in groups.items():
    counter: Counter = Counter()
    for r in rows:
        for fail in r["fails"].values():
            worst = min(fail["contacts"], key=lambda c: c["dist"], default=None)
            if worst is not None:
                robot_part = [g for g in worst["geoms"] if g.startswith("robot")]
                other = [g for g in worst["geoms"] if not g.startswith("robot")]
                counter[f"{(other or ['?'])[0]} x {(robot_part or ['?'])[0].split('/')[0]}"] += 1
    blockers[name] = counter.most_common(8)
(out_dir / f"{run}_seq{seq:04d}_{variant}.json").write_text(
    json.dumps({"run": run, "seq": seq, "variant": variant, "outcome": outcome, "chosen_stance": chosen_stance, "images": index, "blockers": blockers}, indent=1)
)
