"""`--two-routes`: Serving as the chained toy's two routes, Sweep3 and Gather -> Sweep5."""

import argparse
from types import SimpleNamespace

import numpy as np
import pytest

from hitl_pmp.core.method.types import GroundSkill
from hitl_pmp.core.problem.environment.types import State
from hitl_pmp.environments.racktoserving3d.config import RackServingConfig
from hitl_pmp.environments.racktoserving3d.controllers import RackControllers
from hitl_pmp.environments.racktoserving3d.environment import RackServingEnvironment
from hitl_pmp.environments.racktoserving3d.objects import RackServing3DObjects as Objects
from hitl_pmp.environments.racktoserving3d.routes import RackRoutes
from hitl_pmp.environments.racktoserving3d.semantics import HUMAN_FULL_RESET
from hitl_pmp.environments.racktoserving3d.skill_provider import (
    RackServingActions,
    RackServingSkillProvider,
)
from hitl_pmp.environments.racktoserving3d.skills import ROUTE_REWARDS, SKILL_IDS
from hitl_pmp.environments.racktoserving3d.skills import RackServing3DSkills as Skills
from hitl_pmp.environments.racktoserving3d.step_protocol import RackServingStepProtocol
from hitl_pmp.environments.racktoserving3d.tasks import RackServingTasks
from hitl_pmp.environments.sweepoffshelf3d.scripted_skills import SkillFailed
from hitl_pmp.methods.belief_space.rack_serving_domain import RACK_SERVING_DOMAIN
from hitl_pmp.methods.belief_space.rewarded_routes_domain import RewardedRoutesPracticeDomain
from hitl_pmp.methods.practice_makes_perfect.cli import Tossing3DPomdpCli


def _provider(*, two_routes: bool, offer: bool = True) -> RackServingSkillProvider:
    return RackServingSkillProvider(
        env=RackServingEnvironment(config=RackServingConfig(), two_routes=two_routes),
        offer_human_reset=offer,
    )


def _ground(*, skill):
    return GroundSkill(skill=skill, objects=(Objects.robot, Objects.scraper))


def test_two_routes_offers_only_the_scraper_skills_and_the_two_routes():
    names = [skill.name for skill in _provider(two_routes=True).skills()]
    assert sorted(names) == ["Gather", "PickScraper", "ReturnScraper", "Sweep3", "Sweep5"]


def test_without_the_flag_the_skills_and_goal_are_the_old_ones():
    provider = _provider(two_routes=False)
    assert provider.skills() == Skills.robot_skills()
    assert provider.goal_rewards() == {}
    assert [g.skill.name for g in provider.human_cube_bin_reset_skills()] == [
        "human_batch_return",
        "human_tool_recovery",
    ]
    tasks = RackServingTasks(env=provider.env)
    assert {atom.predicate.name for atom in tasks.goal().atoms} == {"OnTray"}


def test_each_route_is_priced_and_the_chain_is_worth_more():
    provider = _provider(two_routes=True)
    assert provider.goal_rewards() == dict(ROUTE_REWARDS)
    assert ROUTE_REWARDS["ServedByChain"] > ROUTE_REWARDS["ServedBySweep3"] > 0


def test_the_goal_is_served_by_either_route():
    tasks = RackServingTasks(env=RackServingEnvironment(two_routes=True))
    assert {atom.predicate.name for atom in tasks.goal().atoms} == {"Served"}


def test_the_routes_domain_reads_sweep5_as_needing_gather_first():
    domain = RewardedRoutesPracticeDomain.from_provider(provider=_provider(two_routes=True))
    assert dict(domain.route_rewards) == {
        "Sweep3": ROUTE_REWARDS["ServedBySweep3"],
        "Sweep5": ROUTE_REWARDS["ServedByChain"],
    }
    assert dict(domain.route_prerequisites) == {
        "Sweep3": ("PickScraper",),
        "Sweep5": ("PickScraper", "Gather"),
    }
    assert domain.deterministic_skills == frozenset({"ReturnScraper"})
    assert domain.human_skill_names == frozenset({HUMAN_FULL_RESET})


def test_ours_takes_the_routes_domain_only_when_the_provider_prices_routes():
    entry = Tossing3DPomdpCli.DOMAINS["RackServingCli"]
    assert callable(entry)
    assert isinstance(entry(_provider(two_routes=True)), RewardedRoutesPracticeDomain)
    assert entry(_provider(two_routes=False)) is RACK_SERVING_DOMAIN


def test_the_human_resets_everything_in_one_offering():
    provider = _provider(two_routes=True)
    (reset,) = provider.human_cube_bin_reset_skills()
    assert reset.skill.name == HUMAN_FULL_RESET
    adds = {atom.predicate.name for atom in reset.skill.add_effects}
    assert {"AnyFoodOnRack", "ScraperHome", "HandEmpty"} <= adds
    deletes = {atom.predicate.name for atom in reset.skill.delete_effects}
    assert {"Served", "ServedBySweep3", "ServedByChain", "HoldingScraper"} <= deletes
    assert provider.movables_reset_destination(ground_skill=reset) == HUMAN_FULL_RESET
    assert _provider(two_routes=True, offer=False).human_cube_bin_reset_skills() == ()


def test_split_skills_sample_and_encode_their_own_slice_of_the_old_parameters():
    provider = _provider(two_routes=True)
    rng = np.random.default_rng(3)
    (s_bounds, delta_bounds, d_bounds) = Skills.GATHER_AND_SWEEP_BOUNDS
    gather = np.array([provider.sample_params(ground_skill=_ground(skill=Skills.GATHER), rng=rng)])
    assert gather.shape == (1, 2)
    assert s_bounds[0] <= gather[0, 0] <= s_bounds[1]
    assert delta_bounds[0] <= gather[0, 1] <= delta_bounds[1]
    for skill in (Skills.SWEEP3, Skills.SWEEP5):
        (d,) = provider.sample_params(ground_skill=_ground(skill=skill), rng=rng)
        assert d_bounds[0] <= d <= d_bounds[1]
    np.testing.assert_array_equal(
        RackServingActions.encode(
            ground_skill=_ground(skill=Skills.GATHER), params=np.array([0.07, 0.03])
        ),
        [SKILL_IDS["Gather"], 0, 0.07, 0.03, 0],
    )
    for name, skill in (("Sweep3", Skills.SWEEP3), ("Sweep5", Skills.SWEEP5)):
        np.testing.assert_array_equal(
            provider.compute_action(
                ground_skill=_ground(skill=skill), params=np.array([0.1]), state=State(data={})
            ),
            [SKILL_IDS[name], 0, 0, 0, 0.1],
        )
    with pytest.raises(ValueError, match="outside"):
        RackServingActions.encode(ground_skill=_ground(skill=Skills.SWEEP3), params=np.array([0.5]))


def test_sweep5_needs_gathered_food_and_gather_makes_it():
    assert "Gathered" in {a.predicate.name for a in Skills.SWEEP5.preconditions}
    assert "Gathered" not in {a.predicate.name for a in Skills.SWEEP3.preconditions}
    assert {a.predicate.name for a in Skills.GATHER.add_effects} == {"Gathered"}
    assert "ServedByChain" in {a.predicate.name for a in Skills.SWEEP5.add_effects}
    assert "ServedBySweep3" in {a.predicate.name for a in Skills.SWEEP3.add_effects}


@pytest.mark.parametrize(
    ("ys", "gathered"),
    [
        ([0.0, 0.05, -0.05], True),
        ([0.0, 0.09], True),
        ([0.0, 0.11], False),
        ([-0.11], False),
        ([], False),
    ],
)
def test_gathered_means_every_food_on_the_rack_lies_inside_the_blade_band(*, ys, gathered):
    half_food = 0.03
    corners = [np.array([[1.5, y - half_food, 0.93], [1.5, y + half_food, 0.93]]) for y in ys]
    assert RackRoutes.gathered(on_rack_corners=corners, center_y=0.0, blade_width=0.25) is gathered


@pytest.mark.parametrize(
    ("locations", "served"),
    [
        (["OnTray", "OnTray", "OnRack"], True),
        (["OnTray"] * 5, True),
        (["OnTray", "SpilledCounter"], True),
        (["OnTray", None], True),
        (["OnRack"] * 5, False),
        (["SpilledCounter", None, "OnRack"], False),
    ],
)
def test_a_sweep_serves_when_any_food_reached_the_plate_spilled_or_not(*, locations, served):
    assert RackRoutes.served(locations=locations) is served


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda c: c.gather(s=0.2, delta=0.03), "Gather requires"),
        (lambda c: c.gather(s=0.07, delta=0.0), "Gather requires"),
        (lambda c: c.sweep(d=0.2), "Sweep requires"),
        (lambda c: c.sweep(d=float("nan")), "Sweep requires"),
    ],
)
def test_split_skills_reject_parameters_outside_the_old_bounds_before_touching_the_scene(
    *, call, match
):
    with pytest.raises(SkillFailed, match=match):
        call(RackControllers.__new__(RackControllers))


def test_the_cli_flag_reaches_the_environment_and_defaults_off():
    from hitl_pmp.environments.racktoserving3d.cli import RackServingCli

    parser = argparse.ArgumentParser()
    RackServingCli.add_arguments(parser=parser)
    assert parser.parse_args([]).two_routes is False
    assert parser.parse_args(["--two-routes"]).two_routes is True


def test_the_step_protocol_knows_the_full_reset_and_scores_by_the_environment(*, monkeypatch):
    assert HUMAN_FULL_RESET in RackServingStepProtocol.human_skill_names()
    monkeypatch.setattr(RackServingEnvironment, "task_succeeded", lambda self: True)
    problem = SimpleNamespace(env=RackServingEnvironment(two_routes=True))
    check = RackServingStepProtocol.goal_check(problem=problem, task=None)
    assert check() is True
