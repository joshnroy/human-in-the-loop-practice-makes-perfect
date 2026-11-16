import numpy as np

from hitl_pmp.methods.belief_space.rewarded_plans_domain import RewardedPlansPracticeDomain
from hitl_pmp.methods.belief_space.rewarded_routes_domain import OPTIMISTIC_QUANTILE
from hitl_pmp.methods.belief_space.types.practice_example_source import PracticeExampleSource
from hitl_pmp.methods.belief_space.types.weighted_hypothesis_belief import (
    WeightedHypothesisBelief,
)

PLANS = (
    (("Pick", "PlaceTop"), 1.0),
    (("CloseTop", "Pick", "PlaceMiddle"), 2.0),
)


def domain() -> RewardedPlansPracticeDomain:
    names = ("Pick", "PlaceTop", "CloseTop", "PlaceMiddle")
    return RewardedPlansPracticeDomain(
        plan_rewards=PLANS,
        belief_sources=tuple((n, PracticeExampleSource.SAMPLER) for n in names),
    )


def belief(*, competence: float, rng: np.random.Generator) -> WeightedHypothesisBelief:
    k = 7
    weights = rng.uniform(0.1, 1.0, k)
    return WeightedHypothesisBelief(
        competences=tuple(np.clip(competence + rng.normal(0, 0.1, k), 0.0, 1.0)),
        learning_rates=tuple(rng.uniform(0.0, 0.05, k)),
        costs=tuple(np.zeros(k)),
        probabilities=tuple(weights / weights.sum()),
    )


def test_a_known_competence_is_worth_the_best_plans_reward_times_its_product() -> None:
    rng = np.random.default_rng(0)
    beliefs = {n: belief(competence=0.9, rng=rng) for n in ("Pick", "PlaceTop", "CloseTop")}
    beliefs["PlaceMiddle"] = belief(competence=0.9, rng=rng)
    value = domain().expected_policy_value(beliefs=beliefs)
    assert 0.6 < value <= 2.0
    assert domain().expected_policy_value(beliefs=beliefs) == value


def test_reach_is_the_quantile_of_the_extrapolated_competences() -> None:
    rng = np.random.default_rng(1)
    b = belief(competence=0.4, rng=rng)
    for tries in (0.0, 3.0, 40.0):
        pairs = sorted(
            (min(1.0, c + r * tries), p)
            for c, r, p in zip(b.competences, b.learning_rates, b.probabilities, strict=True)
        )
        mass, expected = 0.0, pairs[-1][0]
        for value, p in pairs:
            mass += p
            if mass >= OPTIMISTIC_QUANTILE:
                expected = value
                break
        assert RewardedPlansPracticeDomain.reach(belief=b, tries_left=tries) == expected


def test_the_bound_is_at_least_the_value() -> None:
    rng = np.random.default_rng(2)
    beliefs = {n: belief(competence=0.5, rng=rng) for n in ("Pick", "PlaceTop", "CloseTop")}
    beliefs["PlaceMiddle"] = belief(competence=0.5, rng=rng)
    d = domain()
    assert (
        d.optimistic_policy_value(beliefs=beliefs, tries_left=10)
        >= d.expected_policy_value(beliefs=beliefs) - 0.05
    )
