"""`--pomdp-heuristic-from-parent` (Josh, 2026-11-15): the value-bound heuristic is read
off the parent's belief, before the imagined outcome, so the success and the failure child
of one try get the same h and an imagined success cannot raise how optimistic the search
is about that route. Off (the default) each child's h is read off its own belief."""

import json
from pathlib import Path

import pytest

from hitl_pmp.core.practice_costs import (
    ChargeFunction,
    HumanCharge,
    PracticeAccounting,
    PracticeCosts,
)
from hitl_pmp.environments.tworoutes.environment import TwoRoutesEnvironment
from hitl_pmp.environments.tworoutes.skill_provider import TwoRoutesSkillProvider
from hitl_pmp.methods.belief_space.determinized import DeterminizedAStarPlanner
from hitl_pmp.methods.belief_space.rewarded_routes_domain import RewardedRoutesPracticeDomain
from hitl_pmp.methods.belief_space.tossing3d_method import Tossing3DPomdpMethod

# The toy's spread priors (sweep-toy ours-prior): an imagined outcome moves the belief.
PRIORS = (("RouteA", 0.5, 10.0, 0.25, 0.125), ("RouteB", 0.1, 10.0, 0.05, 0.025))


def _method(*, decision_log: Path) -> Tossing3DPomdpMethod:
    env = TwoRoutesEnvironment(both_resets=True, route_a_reward=5.0, route_b_reward=10.0)
    provider = TwoRoutesSkillProvider(env=env)
    domain = RewardedRoutesPracticeDomain.from_provider(provider=provider).model_copy(
        update={
            "known_competence_curves": (("human_reset_b", 1.0, 0.0),),
            "skill_priors": PRIORS,
        }
    )
    method = Tossing3DPomdpMethod(
        env=env,
        skill_provider=provider,
        practice_try_skills=frozenset({"RouteA", "RouteB"}),
        pomdp_solver="determinized_astar",
        pomdp_determinized_variant="curtis",
        pomdp_observation_probability_weight=0.01,
        pomdp_inference_engine="grid",
        pomdp_learning_rate_process_noise_std=0.0,
        pomdp_value_bound_heuristic=True,
        pomdp_plan_beyond_session=True,
        pomdp_max_search_iterations=40,
        pomdp_domain=domain,
        decision_log=decision_log,
    )
    method.configure_practice_accounting(
        accounting=PracticeAccounting(
            costs=PracticeCosts(
                robot_step=ChargeFunction(value=0.1),
                human_skills={
                    "human_reset_b": HumanCharge(
                        cost=ChargeFunction(value=0.1), duration=ChargeFunction(value=1)
                    )
                },
                objective_lambda=1.0,
            )
        )
    )
    return method


@pytest.fixture
def from_parent():
    yield
    DeterminizedAStarPlanner.HEURISTIC_FROM_PARENT = False


def _root_try_children(*, tmp_path: Path) -> dict[str, list[float]]:
    log = tmp_path / "tree.jsonl"
    method = _method(decision_log=log)
    method.pomdp_planner.log_full_search_tree = True
    method.env.hard_reset()
    atoms = method.abstract_state(state=method.env.get_current_state())
    method.observe_practice_action_budget(
        remaining_actions=10, remaining_steps=20 * 6 + 20, remaining_episodes=6
    )
    method.select_skill_to_practice(true_atoms=atoms)
    events = json.loads(log.read_text().splitlines()[-1])["search"]
    h = {e["node"]: e["h"] for e in events if e["event"] == "tree_enqueue"}
    out: dict[str, list[float]] = {}
    for e in events:
        if e["event"] == "tree_edge" and e["node"] == 0 and e["child_node"] in h:
            out.setdefault(e["action"]["skill"]["name"], []).append(h[e["child_node"]])
    return out


def test_by_default_the_success_child_of_a_low_competence_try_gets_a_bigger_h(
    *, tmp_path: Path, from_parent
) -> None:
    children = _root_try_children(tmp_path=tmp_path)
    assert len(children["RouteB"]) == 2
    assert max(children["RouteB"]) > min(children["RouteB"]) + 1e-6


def test_from_the_parent_both_outcome_children_of_a_try_share_h(
    *, tmp_path: Path, from_parent
) -> None:
    DeterminizedAStarPlanner.HEURISTIC_FROM_PARENT = True
    children = _root_try_children(tmp_path=tmp_path)
    for route in ("RouteA", "RouteB"):
        assert len(children[route]) == 2
        assert children[route][0] == pytest.approx(children[route][1])
