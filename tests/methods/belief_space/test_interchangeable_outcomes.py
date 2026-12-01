"""A forecast pour's outcomes that differ only by which dumpling is which are one outcome.

`KitchenSkills` gives Pour1 and Pour2 one success alternative per subset of dumplings,
so each Pour1 success branch carried a third of the pour's competence and the
determinized planner charged it -w*ln(c/3) where Pour3's single branch paid -w*ln(c):
an extra 0.011 at w = 0.01, about the value of one practice, against Pour1 and Pour2.
With `merge_interchangeable_outcomes` the model sums outcomes whose states are equal up
to a relabelling the whole model is invariant under, as the always-ask wrapper's reset
already did by sending every outcome to one start state.
"""

import math

import pytest

from hitl_pmp.core.method.types import GroundSkill
from hitl_pmp.core.problem.tasks.types import GroundAtom
from hitl_pmp.methods.belief_space.determinized import DeterminizedAStarPlanner
from hitl_pmp.methods.belief_space.failure_effect_model import EmpiricalFailureEffects
from hitl_pmp.methods.belief_space.practice_domain import (
    SWEEP_OFF_SHELF_DOMAIN,
    TOSSING3D_DOMAIN,
)
from hitl_pmp.methods.belief_space.rack_serving_domain import RACK_SERVING_DOMAIN
from hitl_pmp.methods.belief_space.tossing3d_method import Tossing3DPomdpMethod
from hitl_pmp.methods.belief_space.tossing3d_model import Tossing3DPracticeModel
from hitl_pmp.methods.belief_space.tossing3d_observation_model import (
    make_default_tossing3d_belief,
    mean_competence,
)
from hitl_pmp.methods.belief_space.tossing3d_transition_model import make_tossing3d_search_state
from hitl_pmp.methods.belief_space.types.belief_state import Tossing3DBeliefState
from hitl_pmp.methods.belief_space.types.search_state import Tossing3DSearchState
from hitl_pmp.methods.belief_space.types.search_trace import SearchTrace
from tests.environments.pouring3d.kitchen_symbolic import KitchenSymbols as K
from tests.methods.belief_space.test_kitchen_pour_planning import HUMAN, _domain

WEIGHT = 0.01


def _model(
    *, merge: bool, counts: tuple = (), state_costs: dict[str, float] | None = None
) -> tuple[Tossing3DPracticeModel, Tossing3DBeliefState, Tossing3DSearchState]:
    domain = _domain()
    grounds = K.ground_skills()
    model = Tossing3DPracticeModel(
        domain=domain,
        ground_skills=grounds,
        exploration_epsilon=0.0,
        linear_cost_lambda=0.0003,
        failure_effect_counts=counts,
        merge_interchangeable_outcomes=merge,
    )
    costs = {str(g): 20.0 if g.skill.name == HUMAN else 5.0 for g in grounds}
    costs.update(state_costs or {})
    state = make_default_tossing3d_belief(domain=domain, num_particles=64).model_copy(
        update={"expected_execution_costs": costs}
    )
    search = make_tossing3d_search_state(state=state, true_atoms=K.holding_a_full_jug())
    return model, state, search


def _children(
    *, model: Tossing3DPracticeModel, state: Tossing3DBeliefState, search, count: int
) -> list[tuple[frozenset[GroundAtom], float]]:
    return [
        (child.true_atoms, probability)
        for child, _, probability in model.transition_outcomes(
            environment_state=search, practice_action=K.pour(count=count), belief_state=state
        )
    ]


def _successes(*, children: list[tuple[frozenset[GroundAtom], float]], count: int) -> list[float]:
    split = K.atom(text=f"Split{count}()")
    return [probability for atoms, probability in children if split in atoms]


@pytest.mark.parametrize("count", [1, 2])
def test_a_pours_success_is_one_branch_at_the_pours_competence(*, count: int) -> None:
    model, state, search = _model(merge=True)
    children = _children(model=model, state=state, search=search, count=count)
    competence = mean_competence(belief=state.skill_beliefs[f"Pour{count}"])
    assert _successes(children=children, count=count) == [pytest.approx(competence)]
    assert sum(p for _, p in children) == pytest.approx(1.0)
    (success,) = (atoms for atoms, _ in children if K.atom(text=f"Split{count}()") in atoms)
    assert sum(a.predicate.name == "InTray" for a in success) == count


def test_without_the_flag_each_subset_stays_its_own_branch() -> None:
    model, state, search = _model(merge=False)
    competence = mean_competence(belief=state.skill_beliefs["Pour1"])
    assert (
        _successes(children=_children(model=model, state=state, search=search, count=1), count=1)
        == [pytest.approx(competence / 3)] * 3
    )


def _root_surprises(*, merge: bool) -> dict[str, list[float]]:
    model, state, search = _model(merge=merge)
    assert mean_competence(belief=state.skill_beliefs["Pour1"]) == mean_competence(
        belief=state.skill_beliefs["Pour3"]
    )
    trace = SearchTrace()
    DeterminizedAStarPlanner(
        max_iterations=100,
        seed=0,
        observation_probability_weight=WEIGHT,
        variant="curtis",
        log_full_search_tree=True,
    ).solve(
        environment_state=search,
        summed_cost=state.accumulated_cost,
        belief_state=state,
        remaining_actions=20,
        model=model,
        num_samples=1,
        trace=trace,
    )
    found: dict[str, list[float]] = {}
    for event in trace.events:
        if event["event"] == "tree_edge" and event["node"] == 0 and "observation_surprise" in event:
            name = event["action"]["skill"]["name"]
            found.setdefault(name, []).append(round(event["observation_surprise"], 12))
    return {name: sorted(values) for name, values in found.items()}


def test_the_planner_charges_pour1_and_pour3_the_same_surprise_at_equal_competence() -> None:
    before = _root_surprises(merge=False)
    after = _root_surprises(merge=True)
    # As run: Pour1's success edges each paid -w*ln(3) more than Pour3's one.
    assert len(before["Pour1"]) == len(before["Pour3"]) + 2
    _, state, _ = _model(merge=False)
    competence = mean_competence(belief=state.skill_beliefs["Pour3"])
    extra = sorted(set(before["Pour1"]) - set(before["Pour3"]))
    assert extra == [pytest.approx(-WEIGHT * math.log(competence / 3))]
    assert after["Pour1"] == after["Pour3"]
    assert after["Pour2"] == after["Pour3"]


def _one_dumpling_falls(*, before: frozenset[GroundAtom]) -> frozenset[GroundAtom]:
    """A failed pour that drops only potsticker_2: the swap of 0 and 2 is then no
    longer a symmetry of what the model has learned."""
    kept = frozenset(
        a
        for a in before
        if not (a.predicate.name == "InPitcher" and a.objects[0].name == "potsticker_2")
    )
    return kept | K.atoms(texts=["OnFloor(potsticker_2)"])


def test_an_asymmetric_failure_record_merges_only_the_dumplings_it_leaves_symmetric() -> None:
    start = K.holding_a_full_jug()
    counts = EmpiricalFailureEffects.observe(
        counts=(),
        ground_skill=K.pour(count=1),
        before_atoms=start,
        after_atoms=_one_dumpling_falls(before=start),
        was_random_exploration=False,
    )
    model, state, search = _model(merge=True, counts=counts)
    competence = mean_competence(belief=state.skill_beliefs["Pour1"])
    successes = sorted(
        _successes(children=_children(model=model, state=state, search=search, count=1), count=1)
    )
    assert successes == [pytest.approx(competence / 3), pytest.approx(2 * competence / 3)]


def test_per_dumpling_costs_that_differ_keep_the_branches_apart() -> None:
    """The merge is exact only when nothing the search reads tells the dumplings apart,
    so an unpooled cost forecast leaves the as-run branches."""
    dumpling = K.DUMPLINGS[0]
    costs = {
        str(g): 9.0
        for g in K.ground_skills()
        if g.skill.name == "PickShrimpFromTray" and dumpling in g.objects
    }
    model, state, search = _model(merge=True, state_costs=costs)
    competence = mean_competence(belief=state.skill_beliefs["Pour1"])
    successes = sorted(
        _successes(children=_children(model=model, state=state, search=search, count=1), count=1)
    )
    assert successes == [pytest.approx(competence / 3), pytest.approx(2 * competence / 3)]


def test_a_skill_without_alternatives_has_the_same_outcomes_either_way() -> None:
    model_off, state, search = _model(merge=False)
    model_on, _, _ = _model(merge=True)
    place = next(g for g in K.ground_skills() if g.skill.name == "PlacePitcherAtHome")
    outcomes = [
        [
            (child.true_atoms, cost, probability)
            for child, cost, probability in model.transition_outcomes(
                environment_state=search, practice_action=place, belief_state=state
            )
        ]
        for model in (model_off, model_on)
    ]
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize("domain", [TOSSING3D_DOMAIN, SWEEP_OFF_SHELF_DOMAIN, RACK_SERVING_DOMAIN])
def test_no_other_domain_merges_interchangeable_outcomes(*, domain) -> None:
    assert domain.merge_interchangeable_outcomes is False


def _ground(*, name: str, index: int) -> GroundSkill:
    dumpling = K.DUMPLINGS[index]
    return next(g for g in K.ground_skills() if g.skill.name == name and dumpling in g.objects)


def test_pooled_durations_take_every_grounding_of_the_skill() -> None:
    picks = [_ground(name="PickShrimpFromTray", index=i) for i in range(3)]
    drop = _ground(name="DropShrimpIntoPitcher", index=0)
    durations = {picks[0]: [600, 700], picks[1]: [500], drop: [400]}
    for pick in picks:
        assert Tossing3DPomdpMethod.observed_durations(
            ground=pick, durations=durations, pooled=True
        ) == [600, 700, 500]
    assert (
        Tossing3DPomdpMethod.observed_durations(ground=picks[2], durations=durations, pooled=False)
        == []
    )
    assert Tossing3DPomdpMethod.observed_durations(
        ground=picks[1], durations=durations, pooled=False
    ) == [500]
