import numpy as np
import pytest

from hitl_pmp.core.problem.environment.types import State
from hitl_pmp.environments.cleanup.environment import (
    HUMAN_RESET,
    CleanupEnvironment,
)
from hitl_pmp.environments.cleanup.predicates import CleanupPredicates
from hitl_pmp.environments.cleanup.skill_provider import DRAWER_PLANS
from hitl_pmp.environments.cleanup.skills import CleanupSkills


def run_plan(*, env: CleanupEnvironment, plan: tuple[str, ...]) -> None:
    centres = env.box_centres(half_width=env.box_half_width)
    for skill in plan:
        env.take_action(action=env.action_for(skill=skill, params=centres[skill]))
        assert env.last_success, env.last_error


@pytest.mark.parametrize(
    ("drawer", "length"), [("Top", 2), ("Middle", 3), ("Bottom", 4)]
)  # fmt: skip
def test_each_drawer_is_reached_by_its_plan_and_a_lower_one_needs_more_skills(
    *, drawer: str, length: int
) -> None:
    env = CleanupEnvironment(noise_std=0.0)
    env.hard_reset()
    assert len(DRAWER_PLANS[drawer]) == length
    run_plan(env=env, plan=DRAWER_PLANS[drawer])
    assert env.flags()[f"in_{drawer.lower()}"] and env.flags()["cleared"]


def test_an_open_drawer_above_blocks_placing_below() -> None:
    env = CleanupEnvironment(noise_std=0.0)
    env.hard_reset()
    run_plan(env=env, plan=("Pick",))
    centres = env.box_centres(half_width=env.box_half_width)
    env.take_action(action=env.action_for(skill="PlaceMiddle", params=centres["PlaceMiddle"]))
    assert not env.last_success and "preconditions" in (env.last_error or "")
    assert env.flags()["holding"]


def test_parameters_outside_the_box_fail_and_change_nothing() -> None:
    env = CleanupEnvironment(noise_std=0.0)
    env.hard_reset()
    before = env.get_current_state()
    centre = env.box_centres(half_width=env.box_half_width)["Pick"]
    far = np.where(centre > 0.5, 0.0, 1.0)
    env.take_action(action=env.action_for(skill="Pick", params=far))
    assert not env.last_success
    assert np.array_equal(env.get_current_state()[env.robot], before[env.robot])


def test_an_untrained_draw_succeeds_about_a_quarter_of_the_time() -> None:
    env = CleanupEnvironment(seed=3)
    rng = np.random.default_rng(0)
    wins = 0
    for _ in range(2000):
        env.hard_reset()
        env.take_action(action=env.action_for(skill="Pick", params=rng.uniform(0, 1, 2)))
        wins += bool(env.last_success)
    assert 0.15 < wins / 2000 < 0.3


def test_the_human_reset_restores_the_start() -> None:
    env = CleanupEnvironment(noise_std=0.0)
    env.hard_reset()
    run_plan(env=env, plan=DRAWER_PLANS["Bottom"])
    assert env.reset_movables(destination=HUMAN_RESET)
    assert np.array_equal(env.get_current_state()[env.robot], env.initial_state()[env.robot])


def test_the_operators_match_what_the_environment_executes() -> None:
    """From every reachable state, a skill is applicable symbolically exactly when the
    environment's preconditions hold, and its symbolic successor is what it reaches."""
    env = CleanupEnvironment(noise_std=0.0)
    centres = env.box_centres(half_width=env.box_half_width)

    def atoms(*, state: State) -> frozenset[str]:
        return frozenset(p.name for p in CleanupPredicates.all() if p.holds(state, (env.robot,)))

    frontier, seen = [env.initial_state()], set()
    while frontier:
        state = frontier.pop()
        if (key := tuple(state[env.robot])) in seen:
            continue
        seen.add(key)
        for skill in CleanupSkills.all():
            assert skill.param_dim == 2
            pre = {a.predicate.name for a in skill.preconditions}
            env.set_state(state=state)
            env.take_action(action=env.action_for(skill=skill.name, params=centres[skill.name]))
            assert bool(env.last_success) == (pre <= atoms(state=state)), skill.name
            if env.last_success:
                after = env.get_current_state()
                expected = (
                    atoms(state=state) - {a.predicate.name for a in skill.delete_effects}
                ) | {a.predicate.name for a in skill.add_effects}
                assert atoms(state=after) == expected, skill.name
                frontier.append(after)
    assert len(seen) > 8
