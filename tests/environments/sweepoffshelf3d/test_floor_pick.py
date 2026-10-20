"""The floor and box picks (`floor_pick.py`) on states the skill benchmark restores:
cubes beside the box, beside the cupboard's side panel and inside the box, where
upstream's four vertical grasps all collide."""

import importlib.util
from pathlib import Path

import mujoco
import numpy as np
import pytest

from hitl_pmp.environments.sweepoffshelf3d.environment import (
    SKILL_IDS,
    SweepOffShelf3DEnvironment,
)
from hitl_pmp.environments.sweepoffshelf3d.kinder_skills import HOME_ARM, RETRACT_TOLERANCE
from hitl_pmp.environments.sweepoffshelf3d.skill_benchmark.states import StateCapture, StateSet

STATES = Path(__file__).resolve().parents[3] / "benchmarks/sweepoffshelf3d/states.jsonl"

# Module-scoped fixtures: keep them on one xdist worker (see tests/test_xdist_groups.py).
pytestmark = [
    pytest.mark.skipif(
        importlib.util.find_spec("kinder") is None
        or importlib.util.find_spec("kinder_models") is None,
        reason="needs KINDER",
    ),
    pytest.mark.xdist_group("sweepoffshelf3d_test_floor_pick"),
]


@pytest.fixture(name="env", scope="module")
def _env():
    # The benchmark states were captured in the lab2 scene; a state restores only there.
    env = SweepOffShelf3DEnvironment(scene_bg=True)
    try:
        yield env
    finally:
        env.close()


@pytest.fixture(name="states", scope="module")
def _states():
    return {state.state_id: state for state in StateSet.load(path=STATES)}


def _restore(*, env, states, state_id):
    StateCapture.restore(env=env, state=states[state_id])


def _act(*, env, skill, cube):
    action = np.array([float(SKILL_IDS[skill]), float(cube.split("_")[1]), 0.0, 0.0])
    env.take_action(action=action)
    return env.get_current_state().abstract_atoms


def _arm_from_home(*, env):
    backend = env.backend()
    model, data = backend.model(), backend.data()
    joints = [model.joint(f"robot_joint_{i}").id for i in range(1, 8)]
    arm = data.qpos[model.jnt_qposadr[joints]]
    return float(np.max(np.abs((arm - HOME_ARM + np.pi) % (2 * np.pi) - np.pi)))


@pytest.mark.parametrize(
    ("state_id", "cube"),
    [
        ("floor-out-near-centre", "cube_0"),  # 2 cm in front of the box's near wall
        ("floor-out-left-mid", "cube_3"),  # 2 cm beside the box's side wall
        ("floor-panel-left-front", "cube_3"),  # 2 cm beside the cupboard's side panel
        ("floor-panel-right-mid", "cube_1"),
    ],
)
def test_a_cube_on_the_floor_beside_a_wall_is_picked_up(*, env, states, state_id, cube):
    _restore(env=env, states=states, state_id=state_id)
    atoms = _act(env=env, skill="PickCubeFromFloor", cube=cube)
    assert ("HoldingCube", ("robot", cube)) in atoms, env.last_skill_error()
    assert _arm_from_home(env=env) < RETRACT_TOLERANCE


def test_a_cube_beside_the_box_is_returned_to_the_shelf(*, env, states):
    _restore(env=env, states=states, state_id="floor-out-right-near")
    atoms = _act(env=env, skill="ReturnCubeToShelfFromFloor", cube="cube_1")
    assert ("OnShelf", ("cube_1",)) in atoms, env.last_skill_error()
    assert ("HandEmpty", ("robot",)) in atoms


@pytest.mark.parametrize(
    ("state_id", "cube"),
    [
        # A real practice state: 4-6 cm from the box's far wall. (In -17, the same cube
        # picked is dropped onto cube_0, which sits where the return lets go.)
        ("harvest-ReturnCubeToShelfFromBox-18", "cube_1"),
        # The one box state upstream's pick already returned.
        ("container-in-mid-centre", "cube_4"),
    ],
)
def test_a_cube_in_the_box_is_returned_to_the_shelf(*, env, states, state_id, cube):
    _restore(env=env, states=states, state_id=state_id)
    atoms = _act(env=env, skill="ReturnCubeToShelfFromBox", cube=cube)
    assert ("OnShelf", (cube,)) in atoms, env.last_skill_error()
    assert ("HandEmpty", ("robot",)) in atoms


def test_a_cube_face_to_face_with_another_is_not_taken_with_it(*, env, states):
    # A real practice state: cube_2 rests against cube_1's side in the box. Pads closing
    # on cube_1 also close on cube_2's edge, and carried both out together; no grasp
    # keeps upstream's clearance from cube_2, so the pick is refused.
    _restore(env=env, states=states, state_id="harvest-ReturnCubeToShelfFromBox-19")
    atoms = _act(env=env, skill="ReturnCubeToShelfFromBox", cube="cube_1")
    assert {("InBox", ("cube_1", "box_0")), ("InBox", ("cube_2", "box_0"))} <= atoms
    assert env.last_skill_error() is not None


def test_a_cube_wedged_in_a_box_corner_is_refused_without_moving_it(*, env, states):
    # 4 mm from two walls: no pad fits between the cube and either wall.
    _restore(env=env, states=states, state_id="container-in-near-right")
    before = env.backend().core().get_object("cube_0").get_pose()[0].copy()
    atoms = _act(env=env, skill="ReturnCubeToShelfFromBox", cube="cube_0")
    assert env.last_skill_error() is not None
    assert ("InBox", ("cube_0", "box_0")) in atoms
    after = env.backend().core().get_object("cube_0").get_pose()[0]
    assert np.linalg.norm(after - before) < 0.005
    assert _arm_from_home(env=env) < RETRACT_TOLERANCE


@pytest.mark.parametrize(
    ("state_id", "cube"),
    [("harvest-ReturnCubeToShelfFromBox-17", "cube_1"), ("floor-out-left-near", "cube_0")],
)
def test_every_candidate_keeps_its_clearance_from_the_box_and_cupboard(
    *, env, states, state_id, cube
):
    """Measured independently of the search's own check: at the grasp, the pre-grasp and
    the end of the lift, no arm or gripper geom comes within the clearance -- upstream's
    `PickCubeController.GRASP_OBSTACLE_CLEARANCE` on the floor, `BOX_GRASP_CLEARANCE` in
    the box -- of the box, the cupboard or another cube."""
    from kinder_models.dynamic3d.tossing.parameterized_skills import PickCubeController

    from hitl_pmp.environments.sweepoffshelf3d.floor_pick import (
        BOX_GRASP_CLEARANCE,
        FloorPicks,
    )

    _restore(env=env, states=states, state_id=state_id)
    kinder = env.controllers()._kinder  # noqa: SLF001
    shelf = kinder.shelf
    m, d = shelf.model, mujoco.MjData(shelf.model)

    def collides(*, g):
        return bool(m.geom_contype[g] or m.geom_conaffinity[g])

    others = {
        g
        for g in range(m.ngeom)
        if str(m.body(m.geom_bodyid[g]).name).startswith("cube_")
        and m.body(m.geom_bodyid[g]).name != cube
    }
    fixed = [g for g in sorted(shelf.cupboard_geoms | shelf.box_geoms | others) if collides(g=g)]
    arm = [
        g
        for g in sorted(shelf.robot_geoms)
        if collides(g=g) and m.body(m.geom_bodyid[g]).name != "robot_base_link"
    ]
    in_box = ("InBox", (cube, "box_0")) in kinder.backend.abstract_atoms()
    clearance = BOX_GRASP_CLEARANCE if in_box else PickCubeController.GRASP_OBSTACLE_CLEARANCE
    assert FloorPicks(kinder=kinder).clearance(cube=cube) == clearance
    seen = 0
    for grasp in FloorPicks(kinder=kinder).candidates(cube=cube):
        for conf in (grasp.grasp_conf, grasp.pre_conf, grasp.lift_conf):
            d.qpos[:] = shelf.data.qpos
            d.qpos[shelf.ba] = grasp.base
            d.qpos[shelf.qa] = conf
            mujoco.mj_kinematics(m, d)
            nearest = min(
                mujoco.mj_geomDistance(m, d, g, f, clearance, None) for g in arm for f in fixed
            )
            assert nearest >= clearance - 1e-4
        seen += 1
        if seen >= 5:
            break
    assert seen > 0


def test_box_picks_reserve_5mm_and_floor_picks_keep_upstreams_1cm():
    from kinder_models.dynamic3d.tossing.parameterized_skills import PickCubeController

    from hitl_pmp.environments.sweepoffshelf3d.floor_pick import BOX_GRASP_CLEARANCE

    assert BOX_GRASP_CLEARANCE == 0.005
    assert PickCubeController.GRASP_OBSTACLE_CLEARANCE == 0.01
