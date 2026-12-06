"""--pomdp-cost-estimator histogram: ours prices each skill by the posterior mean of a
histogram filter over its cost -- Gaussian observation noise, flat prior (Josh,
2 Dec) -- instead of the running mean of the costs it was charged. With a flat prior
the posterior mean is the sample mean, so the two agree on every observation; before a
skill's first observation the flat prior's mean, 0, is its price."""

import re

import numpy as np
import pytest

from hitl_pmp.core.practice_costs import (
    ChargeFunction,
    HumanCharge,
    PracticeAccounting,
    PracticeCosts,
)
from hitl_pmp.environments.tworoutes.environment import TwoRoutesEnvironment
from hitl_pmp.environments.tworoutes.skill_provider import TwoRoutesSkillProvider
from hitl_pmp.methods.belief_space.rewarded_routes_domain import RewardedRoutesPracticeDomain
from hitl_pmp.methods.belief_space.tossing3d_method import Tossing3DPomdpMethod
from hitl_pmp.methods.belief_space.types.histogram_cost_belief import HistogramCostBelief


def test_a_flat_prior_is_priced_at_zero_before_any_observation() -> None:
    assert HistogramCostBelief.flat().price() == 0.0


@pytest.mark.parametrize(
    "observations",
    [[0.0], [0.0] * 15, [100.0], [2.0, 4.0], [0.15], [8.31, 8.2, 7.9, 9.4], [0.2] * 400],
)
def test_the_posterior_mean_is_the_running_mean(*, observations: list[float]) -> None:
    belief = HistogramCostBelief.flat()
    for cost in observations:
        belief = belief.condition(observed_cost=cost)
    assert belief.price() == pytest.approx(np.mean(observations), abs=1e-9)


def test_the_posterior_mean_tracks_the_running_mean_over_thousands_of_observations() -> None:
    costs = np.random.default_rng(0).uniform(0.1, 20.0, 3000)
    belief = HistogramCostBelief.flat()
    worst = 0.0
    for count, cost in enumerate(costs, start=1):
        belief = belief.condition(observed_cost=float(cost))
        if count in (1, 10, 100, 1500, 3000):
            worst = max(worst, abs(belief.price() - float(costs[:count].mean())))
    assert worst < 1e-9


def test_a_negative_cost_is_refused() -> None:
    with pytest.raises(ValueError):
        HistogramCostBelief.flat().condition(observed_cost=-1.0)


def _method(*, estimator: str) -> Tossing3DPomdpMethod:
    env = TwoRoutesEnvironment(both_resets=True, chained_route_b=True)
    provider = TwoRoutesSkillProvider(env=env, both_resets=True, chained_route_b=True)
    method = Tossing3DPomdpMethod(
        env=env,
        skill_provider=provider,
        pomdp_solver="determinized_astar",
        pomdp_determinized_variant="curtis",
        pomdp_domain=RewardedRoutesPracticeDomain.from_provider(provider=provider),
        pomdp_cost_estimator=estimator,
        skill_cost_prior_steps=3.0,
    )
    method.configure_practice_accounting(
        accounting=PracticeAccounting(
            costs=PracticeCosts(
                robot_step=ChargeFunction(value=0.01),
                human_skills={"human_reset_b": HumanCharge(cost=ChargeFunction(value=0.3))},
            )
        )
    )
    return method


def _named(*, method: Tossing3DPomdpMethod) -> dict[str, float]:
    costs = method._pomdp_state.expected_execution_costs
    return {re.search(r"name='(\w+)'", key).group(1): cost for key, cost in costs.items()}


def test_the_running_mean_stays_the_default_and_keeps_its_prior() -> None:
    assert Tossing3DPomdpMethod.model_fields["pomdp_cost_estimator"].default == "running_mean"
    assert _named(method=_method(estimator="running_mean"))["human_reset_b"] == pytest.approx(0.03)


def test_the_histogram_prices_an_untried_skill_at_its_flat_prior_mean() -> None:
    named = _named(method=_method(estimator="histogram"))
    assert named["human_reset_b"] == 0.0
    assert named["RouteA"] == 0.0


def test_the_histogram_and_the_running_mean_price_observed_skills_alike() -> None:
    prices = {}
    for estimator in ("running_mean", "histogram"):
        method = _method(estimator=estimator)
        for key in method._human_resets():
            method._human_execution_costs[key] = [0.3, 0.5, 0.1]
        for ground in method._pomdp_model.ground_skills:
            if method._human_reset(ground=ground, resets=method._human_resets()) is None:
                method._execution_durations[ground] = [12, 7, 30, 4]
        method._refresh_execution_forecasts()
        prices[estimator] = dict(method._pomdp_state.expected_execution_costs)
    assert prices["running_mean"].keys() == prices["histogram"].keys()
    for key, cost in prices["running_mean"].items():
        assert prices["histogram"][key] == pytest.approx(cost, abs=1e-9), key
