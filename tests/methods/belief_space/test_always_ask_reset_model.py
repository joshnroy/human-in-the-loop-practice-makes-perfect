"""The always-ask belief-space planners know the forced reset is coming (Josh,
2026-10-19): in their model a skill with continuous parameters is followed by the
human's full reset to the start state. The reset is free in the plan cost (Josh,
2026-12-01): the planner keeps the transition but never sees the human's price, so its
choices do not move with that price. The real reset is still charged at its price. The
unwrapped arms' model is untouched.

Every sampled start scene of Tossing3D abstracts to one symbolic state (`START`), so
the reset's destination is a single state, not a distribution."""

import numpy as np
import pytest

from hitl_pmp.core.method.types import GroundSkill, LiftedAtom
from hitl_pmp.core.problem.human.types import SAMPLED_START_RESET_SKILL_NAME
from hitl_pmp.core.problem.tasks.types import Goal, GroundAtom, Task
from hitl_pmp.environments.tossing3d.environment import Tossing3DEnvironment
from hitl_pmp.environments.tossing3d.predicates import BIN_ON_GROUND, CLOSED_EMPTY, IN_BIN
from hitl_pmp.environments.tossing3d.skill_provider import Tossing3DSkillProvider
from hitl_pmp.environments.tossing3d.skills import Tossing3DSkills
from hitl_pmp.environments.tossing3d.types import Tossing3DState
from hitl_pmp.methods.belief_space.tossing3d_constants import PICK_SKILL, TOSS_SKILL
from hitl_pmp.methods.belief_space.tossing3d_method import Tossing3DPomdpMethod
from hitl_pmp.methods.belief_space.tossing3d_observation_model import mean_competence
from hitl_pmp.methods.belief_space.tossing3d_transition_model import (
    apply_success_effects,
    make_tossing3d_search_state,
    transition_outcomes,
)
from hitl_pmp.methods.belief_space.types.belief_state import Tossing3DBeliefState
from hitl_pmp.methods.practice_makes_perfect.always_ask_reset import AlwaysAskReset
from hitl_pmp.planning.grounding import SkillGrounder
from tests.practice_cost_fixtures import CostFixtures

PRICE = 5.0

# What every sampled start scene abstracts to (measured on 30 reset-start draws at
# seeds 0-2, their train tasks and the canonical scene 125: one state).
START = frozenset({
    "BinOnOppositeSide(bin_0, cuboid_barrier)",
    "BinOnGround(bin_0)",
    "CubeOnRobotSide(cube_0, cuboid_barrier)",
    "GraspClear(cube_0, bin_0)",
    "HandEmpty(robot)",
    "NotHolding(robot, cube_0)",
    "OnGround(cube_0)",
    "PickPlannable(robot, cube_0)",
    "PickupUnblocked(cube_0)",
})

# EXP-22c's belief-space settings, as the always-ask pilot ran them.
EXP22C: dict[str, object] = {
    "pomdp_competence_model": "local_trend",
    "pomdp_inference_engine": "grid",
    "pomdp_competence_process_noise_std": 0.03,
    "pomdp_learning_rate_decay": 0.9,
    "pomdp_learning_rate_max": 0.15,
    "pomdp_learning_rate_process_noise_std": 0.005,
    "pomdp_linear_cost_lambda": 3e-6,
    "pomdp_max_search_iterations": 100,
    "pomdp_num_samples": 100,
    "pomdp_observation_probability_weight": 0.0,
    "exploration_epsilon": 0.5,
}


def _render(*, atom: GroundAtom) -> str:
    return f"{atom.predicate.name}({', '.join(o.name for o in atom.objects)})"


def _method(
    *, solver: str, wrapped: bool, price: float = PRICE, seed: int = 0, pouring: bool = True
) -> Tossing3DPomdpMethod:
    env = Tossing3DEnvironment(scene_bg=False, enable_bin_pouring=pouring)
    return Tossing3DPomdpMethod(
        env=env,
        skill_provider=Tossing3DSkillProvider(env=env),
        seed=seed,
        pomdp_solver=solver,
        # Expectimax's depth; determinized A* is bounded by its iterations alone.
        pomdp_search_depth=6 if solver == "expectimax" else None,
        always_ask_reset=AlwaysAskReset(cost=price) if wrapped else None,
        **EXP22C,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize("wrapped", [False, True])
def test_pouring_ablation_changes_the_action_library_without_changing_priors(*, wrapped):
    enabled = _method(solver="determinized_astar", wrapped=wrapped, pouring=True)
    disabled = _method(solver="determinized_astar", wrapped=wrapped, pouring=False)
    assert "PourCubeOutOfBin" not in disabled.pomdp_state.skill_beliefs
    for name, belief in disabled.pomdp_state.skill_beliefs.items():
        assert enabled.pomdp_state.skill_beliefs[name] == belief
    enabled_names = {skill.name for skill in enabled.skill_provider.skills()}
    disabled_names = {skill.name for skill in disabled.skill_provider.skills()}
    assert enabled_names - disabled_names == {"PourCubeOutOfBin"}
    assert not disabled_names - enabled_names


def _atoms(*, method: Tossing3DPomdpMethod, names: frozenset[str]) -> frozenset[GroundAtom]:
    found = frozenset(
        atom
        for atom in SkillGrounder.all_possible_ground_atoms(
            objects=method.objects(), predicates=method.predicates()
        )
        if _render(atom=atom) in names
    )
    assert {_render(atom=atom) for atom in found} == names
    return found


@pytest.fixture
def legacy_open_applicability(*, monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate the original pilot regressions from deliberate held-cube opening."""
    opening = Tossing3DSkills.OPEN_GRIPPER
    robot, cube, bin_object = opening.parameters
    monkeypatch.setattr(
        Tossing3DSkills,
        "OPEN_GRIPPER",
        opening.model_copy(
            update={
                "preconditions": frozenset({
                    LiftedAtom(predicate=CLOSED_EMPTY, variables=(robot, cube)),
                    LiftedAtom(predicate=BIN_ON_GROUND, variables=(bin_object,)),
                })
            }
        ),
    )


def _ground(
    *, method: Tossing3DPomdpMethod, name: str, atoms: frozenset[GroundAtom]
) -> GroundSkill:
    return next(
        skill
        for skill in method._pomdp_model.ground_skills  # noqa: SLF001
        if skill.skill.name == name and skill.preconditions <= atoms
    )


def _start_session(*, method: Tossing3DPomdpMethod, monkeypatch: pytest.MonkeyPatch) -> None:
    """Open a practice session in a start scene, as the harness does."""
    start = _atoms(method=method, names=START)
    monkeypatch.setattr(type(method), "abstract_state", lambda self, **kwargs: start)
    state = Tossing3DState(
        data={obj: np.zeros(obj.type.dim) for obj in method.objects()},
        abstract_atoms=frozenset(),
    )
    goal = frozenset({GroundAtom(predicate=IN_BIN, objects=(method.env.cube, method.env.bin))})
    method.get_practice_policy(task=Task(initial_state=state, goal=Goal(atoms=goal)))
    method.observe_practice_action_budget(remaining_actions=20)


def _holding(*, method: Tossing3DPomdpMethod) -> frozenset[GroundAtom]:
    start = _atoms(method=method, names=START)
    pick = _ground(method=method, name=PICK_SKILL, atoms=start)
    return apply_success_effects(
        true_atoms=start,
        ground_skill=pick,
        effects=method._pomdp_model._effects,  # noqa: SLF001
    )


def _with_toss_competence(*, state: Tossing3DBeliefState, rate: float) -> Tossing3DBeliefState:
    """Ten practice cycles of five tosses at `rate` and five clean picks: a toss belief
    centred near `rate` whose learning rate has had time to settle, as late in a run."""
    beliefs = dict(state.skill_beliefs)
    toss, pick = beliefs[TOSS_SKILL], beliefs[PICK_SKILL]
    hits = 0.0
    for _cycle in range(10):
        for _attempt in range(5):
            hits += rate
            success = hits >= 1.0
            hits -= float(success)
            toss = toss.condition_outcome(success=success)
            pick = pick.condition_outcome(success=True)
        toss = toss.advance_cycle(training_examples=5)
        pick = pick.advance_cycle(training_examples=0)
    beliefs[TOSS_SKILL], beliefs[PICK_SKILL] = toss, pick
    return state.model_copy(update={"skill_beliefs": beliefs})


@pytest.mark.parametrize("rate", [0.2, 0.5, 0.7])
@pytest.mark.usefixtures("legacy_open_applicability")
def test_wrapped_astar_no_longer_stops_while_holding_the_cube(
    *, rate: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In the pilot's action library, a toss looked like a dead end, so sampling
    noise flipped a margin of about +0.01 to STOP. Knowing the reset follows, a toss is
    worth "learn, then practise again", and A* tosses every time."""
    method = _method(solver="determinized_astar", wrapped=True)
    _start_session(method=method, monkeypatch=monkeypatch)
    method._pomdp_state = _with_toss_competence(state=method.pomdp_state, rate=rate)  # noqa: SLF001
    competence = mean_competence(belief=method.pomdp_state.skill_beliefs[TOSS_SKILL])
    assert abs(competence - rate) < 0.1
    holding = _holding(method=method)
    choices = [method.select_skill_to_practice(true_atoms=holding)[0].skill.name for _ in range(6)]
    assert choices == [TOSS_SKILL] * 6, (competence, choices)


@pytest.mark.parametrize("solver", ["expectimax", "determinized_astar"])
def test_a_wrapped_toss_ends_in_the_start_state_without_pricing_the_reset(
    *, solver: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every branch, success and failure alike, keeps the toss's own belief update and
    cost, then lands in the start state; the reset adds nothing to the plan cost."""
    wrapped = _method(solver=solver, wrapped=True)
    _start_session(method=wrapped, monkeypatch=monkeypatch)
    holding = _holding(method=wrapped)
    toss = _ground(method=wrapped, name=TOSS_SKILL, atoms=holding)
    state = wrapped.pomdp_state
    search_state = make_tossing3d_search_state(state=state, true_atoms=holding)
    model = wrapped._pomdp_model  # noqa: SLF001
    reset_aware = model.outcomes(environment_state=search_state, state=state, action=toss)
    naive = transition_outcomes(
        environment_state=search_state,
        state=state,
        action=toss,
        ground_skills=model.ground_skills,
        effects=model._effects,  # noqa: SLF001
        exploration_epsilon=model.exploration_epsilon,
        random_toss_competence=model.random_toss_competence,
        competence_evidence=model.competence_evidence,
    )
    assert len(reset_aware) == len(naive)
    start = _atoms(method=wrapped, names=START)
    for (p, belief, atoms), (q, naive_belief, naive_atoms) in zip(reset_aware, naive, strict=True):
        assert p == q
        assert atoms == start
        assert naive_atoms != start
        assert belief == naive_belief


@pytest.mark.parametrize("solver", ["expectimax", "determinized_astar"])
@pytest.mark.usefixtures("legacy_open_applicability")
def test_the_reset_price_does_not_move_the_planners_choice_or_values(
    *, solver: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tom, 2026-12-01: always-ask's curve must not fall with the human-reset cost.
    At a fixed belief the chosen action and every root value are identical whatever
    the reset costs, from free to a price that outweighs anything a toss could teach."""
    decisions = {}
    for price in (0.0, 20.0, 100.0, 1e6):
        method = _method(solver=solver, wrapped=True, price=price)
        _start_session(method=method, monkeypatch=monkeypatch)
        method._pomdp_state = _with_toss_competence(state=method.pomdp_state, rate=0.5)  # noqa: SLF001
        action = method.select_skill_to_practice(true_atoms=_holding(method=method))
        decisions[price] = (action, method.practice_action_values())
    assert decisions[0.0][0][0].skill.name == TOSS_SKILL
    for price in (20.0, 100.0, 1e6):
        assert decisions[price] == decisions[0.0], price


@pytest.mark.parametrize("solver", ["expectimax", "determinized_astar"])
@pytest.mark.usefixtures("legacy_open_applicability")
def test_a_charged_forced_reset_stays_out_of_the_session_cost_the_planner_scores(
    *, solver: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under step accounting the host reports each forced reset's real charge. The
    planner records it, but the session cost it plans from is not raised by it, so
    the next decision after a reset is identical at every price."""
    decisions = {}
    for price in (20.0, 100.0):
        method = _method(solver=solver, wrapped=True)
        CostFixtures.priced(
            method=method,
            human={**CostFixtures.TOSSING3D_RESETS, SAMPLED_START_RESET_SKILL_NAME: price},
        )
        _start_session(method=method, monkeypatch=monkeypatch)
        method._pomdp_state = _with_toss_competence(state=method.pomdp_state, rate=0.5)  # noqa: SLF001
        before = method.pomdp_state.accumulated_cost
        assert method.start_reset_cost() == price
        method.record_forced_reset(
            reason="parameterized_skill", cost=method.start_reset_cost(), consecutive_stranded=0
        )
        method.observe_execution_cost(cost=price, steps=1, complete=True)
        method.observe_help_granted(state=None)  # type: ignore[arg-type]
        assert method.pomdp_state.accumulated_cost == before
        action = method.select_skill_to_practice(true_atoms=_holding(method=method))
        decisions[price] = (action, method.practice_action_values())
    assert decisions[20.0] == decisions[100.0]


def test_the_forced_reset_is_still_requested_at_its_real_price(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the planner's view is free: the wrapper still asks the host for the reset
    at the costs file's price, which the host charges."""
    for price in (20.0, 100.0):
        method = _method(solver="expectimax", wrapped=True)
        CostFixtures.priced(
            method=method,
            human={**CostFixtures.TOSSING3D_RESETS, SAMPLED_START_RESET_SKILL_NAME: price},
        )
        _start_session(method=method, monkeypatch=monkeypatch)
        assert method.stop_only_session_reset() == price


def test_the_reset_keeps_the_search_cost_bookkeeping_exact(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expectimax carries `summed_cost + step cost` beside each belief's own
    accumulated cost and asserts they agree. Adding the toss and the reset as two
    separate float additions broke that on a real run (decision 80 of the first smoke
    run); these values are one case where (a + c) + 5 - a, added back to a, misses."""
    method = _method(solver="expectimax", wrapped=True)
    _start_session(method=method, monkeypatch=monkeypatch)
    holding = _holding(method=method)
    toss = _ground(method=method, name=TOSS_SKILL, atoms=holding)
    state = method.pomdp_state.model_copy(
        update={
            "accumulated_cost": 2.054962064177668,
            "expected_execution_costs": {str(toss): 0.779211200935358},
        }
    )
    model = method._pomdp_model  # noqa: SLF001
    search_state = make_tossing3d_search_state(state=state, true_atoms=holding)
    for next_environment, cost, _ in model.transition_outcomes(
        environment_state=search_state, practice_action=toss, belief_state=state
    ):
        assert state.accumulated_cost + cost == next_environment.state.accumulated_cost
    method._pomdp_state = state  # noqa: SLF001
    method.select_skill_to_practice(true_atoms=holding)


def test_a_skill_without_continuous_parameters_is_not_followed_by_a_reset(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    method = _method(solver="expectimax", wrapped=True)
    _start_session(method=method, monkeypatch=monkeypatch)
    start = _atoms(method=method, names=START)
    pick = _ground(method=method, name=PICK_SKILL, atoms=start)
    state = method.pomdp_state
    outcomes = method._pomdp_model.outcomes(  # noqa: SLF001
        environment_state=make_tossing3d_search_state(state=state, true_atoms=start),
        state=state,
        action=pick,
    )
    model = method._pomdp_model  # noqa: SLF001
    assert outcomes == transition_outcomes(
        environment_state=make_tossing3d_search_state(state=state, true_atoms=start),
        state=state,
        action=pick,
        ground_skills=model.ground_skills,
        effects=model._effects,  # noqa: SLF001
        exploration_epsilon=model.exploration_epsilon,
        random_toss_competence=model.random_toss_competence,
        competence_evidence=model.competence_evidence,
    )
    assert any(atoms != start for _, _, atoms in outcomes)


@pytest.mark.parametrize("solver", ["expectimax", "determinized_astar"])
@pytest.mark.usefixtures("legacy_open_applicability")
def test_the_unwrapped_planner_is_unchanged_with_legacy_open_applicability(
    *, solver: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Values pinned from the code before the reset-aware model existed: the canonical
    arm's decision and root values on a fixed belief are exactly what they were.
    Disable pouring and restore OpenGripper's old closed-empty/bin-on-ground
    preconditions: the snapshots predate deliberate held-cube opening. Retain the
    original values rather than freeze a different domain's sampled A* decision.

    Re-pinned once when the human reset was split into two skills with separate
    beliefs. Both decisions are unchanged; with the two resets mapped back onto one
    shared belief the previous values reproduce exactly, so the shift is the split.
    """
    method = _method(solver=solver, wrapped=False, pouring=False)
    _start_session(method=method, monkeypatch=monkeypatch)
    method._pomdp_state = _with_toss_competence(state=method.pomdp_state, rate=0.5)  # noqa: SLF001
    action = method.select_skill_to_practice(true_atoms=_holding(method=method))
    values = method.practice_action_values()
    pinned_action, pinned_values = UNWRAPPED_PINNED[solver]
    assert action[0].skill.name == pinned_action
    assert values == pytest.approx(pinned_values, rel=1e-12)


@pytest.mark.parametrize("solver", ["expectimax", "determinized_astar"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_held_cube_opening_is_available_without_inventing_a_reset_or_retrieval(
    *, solver: str, wrapped: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The expanded domain offers opening, but a drop is not a free reset/pick.

    Both solvers must score it using its own success/failure evidence and cost,
    without changing the toss belief or applying the always-ask reset.
    """
    method = _method(solver=solver, wrapped=wrapped, pouring=False)
    _start_session(method=method, monkeypatch=monkeypatch)
    method._pomdp_state = _with_toss_competence(state=method.pomdp_state, rate=0.5)  # noqa: SLF001
    holding = _holding(method=method)
    state = method.pomdp_state
    model = method._pomdp_model  # noqa: SLF001
    search_state = make_tossing3d_search_state(state=state, true_atoms=holding)
    opening = _ground(method=method, name="OpenGripper", atoms=holding)
    assert opening in model.get_valid_actions(environment_state=search_state)
    outcomes = model.outcomes(environment_state=search_state, state=state, action=opening)
    assert outcomes == transition_outcomes(
        environment_state=search_state,
        state=state,
        action=opening,
        ground_skills=model.ground_skills,
        effects=model._effects,  # noqa: SLF001
        exploration_epsilon=model.exploration_epsilon,
        random_toss_competence=model.random_toss_competence,
        competence_evidence=model.competence_evidence,
    )
    success, failure = outcomes
    assert success[0] == pytest.approx(mean_competence(belief=state.skill_beliefs["OpenGripper"]))
    assert failure[0] == pytest.approx(1.0 - success[0])
    assert failure[2] == holding
    released = success[2]
    assert opening.add_effects <= released
    assert not opening.delete_effects & released
    assert not any(
        atom.predicate in opening.expected_ignore_effects(before_atoms=holding) for atom in released
    )
    assert released != _atoms(method=method, names=START)
    assert not any(
        action.skill.name.startswith("Pick")
        for action in model.get_valid_actions(
            environment_state=make_tossing3d_search_state(state=success[1], true_atoms=released)
        )
    )
    for _, belief, _ in outcomes:
        assert belief.accumulated_cost == pytest.approx(
            state.accumulated_cost + state.skill_beliefs["OpenGripper"].mean_cost()
        )
        assert belief.skill_beliefs[TOSS_SKILL] == state.skill_beliefs[TOSS_SKILL]
        assert belief.pending_examples.get(TOSS_SKILL, 0) == state.pending_examples.get(
            TOSS_SKILL, 0
        )
    action = method.select_skill_to_practice(true_atoms=holding)[0]
    values = method.practice_action_values()
    assert "OpenGripper" in values
    assert action.skill.name == "STOP" or action in model.get_valid_actions(
        environment_state=search_state
    )


_SAME = "ResetCubeBinSameSide"
_OPPOSITE = "ResetCubeBinOppositeSide"
UNWRAPPED_PINNED: dict[str, tuple[str, dict[str, float]]] = {
    "expectimax": (
        TOSS_SKILL,
        {
            "STOP": 0.5677313363747786,
            TOSS_SKILL: 0.5807424172737732,
            _SAME: 0.5776336168350523,
            _OPPOSITE: 0.5766936757169572,
        },
    ),
    "determinized_astar": (
        "ResetCubeBinSameSide",
        {
            "STOP": 0.5677313363747786,
            TOSS_SKILL: 0.5448128406697347,
            _SAME: 0.700301724883326,
            _OPPOSITE: 0.5677253364050446,
        },
    ),
}


def test_without_a_session_the_wrapped_model_has_no_reset_destination() -> None:
    """The start state is read from the first practice session's scene; until then the
    wrapped model is the naive one, and the method says so rather than guessing."""
    method = _method(solver="expectimax", wrapped=True)
    assert method._pomdp_model.forced_start_reset is None  # noqa: SLF001


def test_a_forced_reset_to_a_different_symbolic_start_is_logged(
    *, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """The model assumes every start scene abstracts alike; a reset that lands
    elsewhere is reported in the decision log, never silently adopted."""
    method = _method(solver="expectimax", wrapped=True)
    method.decision_log = tmp_path / "decisions.jsonl"
    _start_session(method=method, monkeypatch=monkeypatch)
    expected = method._pomdp_model.forced_start_reset  # noqa: SLF001
    assert expected is not None
    method.record_forced_reset(reason="parameterized_skill", cost=PRICE, consecutive_stranded=0)
    elsewhere = _holding(method=method)
    monkeypatch.setattr(type(method), "abstract_state", lambda self, **kwargs: elsewhere)
    method.observe_help_granted(state=None)  # type: ignore[arg-type]
    log = method.decision_log.read_text()
    assert "forced_reset_start_mismatch" in log
    assert method._pomdp_model.forced_start_reset == expected  # noqa: SLF001
