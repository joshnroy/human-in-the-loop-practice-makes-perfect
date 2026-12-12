"""The kitchen floor reaches the north and south walls, and the pick may park its base
at angled spots around the cube with its fingers still square to a face.

Every human reset ours made at reset cost 20 in Della v13 (seeds 0-4) followed a pick
refusal. The fixtures are two of those refusals, both of which an offline replay of these
two changes turned into picks that held the cube in MuJoCo: `seed0_toss74` needs only the
wider floor, `seed1_toss222` (a cube 0.39 m from the north wall, the bin between it and
the robot) needs the floor and an angled spot.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from hitl_pmp.environments.kitchen_recycling3d.domain import KitchenConfig
from hitl_pmp.environments.kitchen_recycling3d.drive_zone import KitchenDriveZone
from hitl_pmp.environments.kitchen_recycling3d.environment import KitchenRecycling3DEnvironment

needs_kinder = pytest.mark.skipif(
    importlib.util.find_spec("kinder") is None or importlib.util.find_spec("kinder_models") is None,
    reason="needs KINDER",
)
pytestmark = pytest.mark.xdist_group("kitchen_recycling3d_pick_refusal_fixes")

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parents[2] / "scripts/kitchen_recycling/experiment-config.json"
REFUSALS = json.loads((HERE / "fixtures/v13_c20_pick_refusals.json").read_text())
# The floor before the fix: its y extent stopped 0.5 m short of both room walls.
OLD_FLOOR = (-1.5, -2.5, 1.15, 2.5)
ROOM_WALL_Y = 3.0


def test_the_drivable_floor_reaches_the_north_and_south_walls():
    config = KitchenConfig()
    x0, y0, x1, y1 = config.kitchen_bounds
    assert (x0, x1) == (OLD_FLOOR[0], OLD_FLOOR[2])
    assert (y0, y1) == (-ROOM_WALL_Y, ROOM_WALL_Y)
    _, upper = KitchenDriveZone.bounds(config=config)
    assert upper[1] == pytest.approx(ROOM_WALL_Y - config.robot_radius - 0.04)


def test_the_object_scatter_stays_on_the_old_floor():
    """Task starts and human reset spots are drawn where they always were, so the wider
    floor changes where the robot may drive, not which tasks it is given."""
    assert KitchenConfig().object_scatter_bounds == OLD_FLOOR


def test_the_bin_is_heavy_for_tosses_and_light_while_the_robot_dumps_it():
    config = KitchenConfig()
    assert config.simulation_bin_mass == 1.0
    assert config.simulation_dump_bin_mass == 0.4


@pytest.fixture(scope="module")
def env():
    environment = KitchenRecycling3DEnvironment(
        kitchen_config=KitchenConfig.model_validate_json(CONFIG.read_text()), scene_bg=False
    )
    environment.hard_reset()
    yield environment
    environment.close()


def refusal_plain(*, env: KitchenRecycling3DEnvironment, name: str) -> dict[str, list[float]]:
    """The live scene with the recorded robot, cube and bin poses written in, at rest."""
    backend = env.kinder_backend()
    live = backend.live_state()
    names = {obj.name: list(live.type_features[obj.type]) for obj in live}
    plain = {
        key: list(value)
        for key, value in backend.snapshot_to_plain(snapshot=backend.snapshot()).items()
    }
    for obj, features in REFUSALS[name].items():
        if obj == "category":
            continue
        for feature, value in features.items():
            plain[obj][names[obj].index(feature)] = float(value)
    for obj, features in names.items():
        for feature in ("vx", "vy", "vz", "wx", "wy", "wz"):
            if feature in features:
                plain[obj][features.index(feature)] = 0.0
    return plain


@needs_kinder
@pytest.mark.parametrize("name", sorted(REFUSALS))
def test_the_recorded_c20_pick_refusals_now_plan(*, env, name):
    backend = env.kinder_backend()
    state = backend.plain_to_snapshot(plain=refusal_plain(env=env, name=name))
    features = {
        obj.name: {f: float(state.get(obj, f)) for f in state.type_features[obj.type]}
        for obj in state
    }
    assert not backend.pick_known_unplannable(features=features)
    assert backend.pick_cube_plan_failure(state=state) is None


@needs_kinder
def test_the_pick_beside_the_north_wall_behind_the_bin_holds_the_cube(*, env):
    backend = env.kinder_backend()
    env.restore_plain_snapshot(plain=refusal_plain(env=env, name="seed1_toss222"))
    run = backend.run_pick_cube()
    assert run.error is None, run.error
    atoms = backend.abstract_atoms(state=backend.live_state())
    assert any(atom[0] == "Holding" for atom in atoms), sorted(atoms)


@needs_kinder
def test_every_face_also_offers_angled_base_spots_with_square_fingers(*, env):
    state = env.reset_to_seed(seed=3).object_centric
    backend = env.kinder_backend()
    controller = backend._ground_controller(  # noqa: SLF001
        module="tossing",
        key="pick_cube",
        object_names=(backend.robot_name, backend.cube_name, backend.barrier_name),
        state=state,
    )
    candidates = controller.grasp_candidates(state)

    def yaw(*, quat) -> float:
        return float(Rotation.from_quat(quat).as_euler("xyz")[2])

    faces = [c for c in candidates if c.yaw_offset == 0.0]
    assert len(faces) == 4
    for face in faces:
        for degrees in (15, 30, 45, -15, -30):
            offset = np.deg2rad(degrees)
            matches = [
                c
                for c in candidates
                if np.isclose(c.yaw_offset, -offset)
                and np.isclose(
                    np.cos(yaw(quat=c.face_quat) - yaw(quat=face.face_quat) - offset), 1.0
                )
            ]
            assert len(matches) == 1, (degrees, yaw(quat=face.face_quat))
            # The base moves; the gripper does not: its approach is the face's own.
            assert np.isclose(
                np.cos(yaw(quat=matches[0].grasp_quat) - yaw(quat=face.grasp_quat)), 1.0
            )
            assert matches[0].opening == face.opening


@needs_kinder
def test_no_furniture_newly_stands_on_the_widened_floor(*, env):
    """The added strips, y in [2.5, 3.0] and [-3.0, -2.5], hold no collider the old floor
    did not already reach. The one that intrudes is the west counter's corner (x < -1.26),
    which stands on the old floor too, so the base planner already plans around it."""
    import mujoco

    backend = env.kinder_backend()
    sim = backend._object_centric()._robot_env.sim  # noqa: SLF001
    model, data = sim.model.mj_model, sim.data.mj_data
    x0, _, x1, _ = KitchenConfig().kitchen_bounds
    strips = [(x0, OLD_FLOOR[3], x1, ROOM_WALL_Y), (x0, -ROOM_WALL_Y, x1, OLD_FLOOR[1])]
    movable = {backend.robot_name, backend.bin_name, backend.cube_name}

    def overlaps(*, lo, hi, box) -> bool:
        return bool(lo[0] < box[2] and hi[0] > box[0] and lo[1] < box[3] and hi[1] > box[1])

    intruders = []
    for geom in range(model.ngeom):
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        body = model.body(model.geom_bodyid[geom])
        root = model.body(model.body_rootid[body.id]).name
        name = model.geom(geom).name
        if root in movable or any(root.startswith(m) for m in movable):
            continue
        if name.startswith("kitchen_wall_"):
            continue
        center = (
            data.geom_xpos[geom] + data.geom_xmat[geom].reshape(3, 3) @ model.geom_aabb[geom, :3]
        )
        half = np.abs(data.geom_xmat[geom].reshape(3, 3)) @ model.geom_aabb[geom, 3:]
        lo, hi = center[:2] - half[:2], center[:2] + half[:2]
        if any(overlaps(lo=lo, hi=hi, box=strip) for strip in strips):
            intruders.append((name or body.name, overlaps(lo=lo, hi=hi, box=OLD_FLOOR)))
    assert all(on_old_floor for _, on_old_floor in intruders), intruders
