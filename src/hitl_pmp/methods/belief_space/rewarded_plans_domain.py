"""Deployment value when the goal can be reached by several fixed skill plans of
unequal reward (the Deliberate Practice paper's Cleanup).

Each plan is attempted once and a failed skill ends the task, as an absorbing failure
does in DP's task MDP, so a set of competences is worth `max_p(reward_p * prod_{s in p}
competence_s)`: the value the deployed policy that picks the best plan attains."""

from collections.abc import Collection, Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from hitl_pmp.core.method.skill_provider import SkillProvider

from .practice_domain import PracticeDomain, SampleSkills
from .rewarded_routes_domain import OPTIMISTIC_QUANTILE, ROUTES_EXPECTATION_SAMPLES
from .types.practice_example_source import PracticeExampleSource
from .types.skill_belief import SkillBelief
from .types.weighted_hypothesis_belief import WeightedHypothesisBelief

PLANS_EXPECTATION_SEED = 0


class RewardedPlansPracticeDomain(PracticeDomain):
    """Every robot skill is learned through its sampler and carries an inferred
    competence; the human's reset is inferred from its outcomes."""

    deployment_horizon: int = 4
    default_search_depth: int = 4
    initial_competence_alpha: float | None = 1.0
    initial_competence_beta: float | None = 3.0
    # (plan, reward of the goal state it reaches).
    plan_rewards: tuple[tuple[tuple[str, ...], float], ...]

    @staticmethod
    def from_provider(*, provider: SkillProvider) -> "RewardedPlansPracticeDomain":
        plans = getattr(provider, "rewarded_plans", None)
        if plans is None:
            raise ValueError(f"{type(provider).__name__} offers no rewarded plans")
        humans = tuple(dict.fromkeys(g.skill.name for g in provider.human_cube_bin_reset_skills()))
        robots = tuple(skill.name for skill in provider.skills())
        return RewardedPlansPracticeDomain(
            plan_rewards=plans(),
            belief_sources=(
                *((name, PracticeExampleSource.SAMPLER) for name in robots),
                *((name, PracticeExampleSource.OUTCOME) for name in humans),
            ),
            human_skill_names=frozenset(humans),
            failure_effect_skills=frozenset((*robots, *humans)),
        )

    def plan_skills(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(name for plan, _ in self.plan_rewards for name in plan))

    @staticmethod
    def reach(*, belief: SkillBelief, tries_left: float) -> float:
        """The OPTIMISTIC_QUANTILE of min(1, competence + rate * tries_left) over the
        belief, as `RewardedRoutesPracticeDomain.optimistic_policy_value` takes it."""
        if isinstance(belief, WeightedHypothesisBelief):
            reaches = sorted(
                (min(1.0, competence + rate * tries_left), probability)
                for competence, rate, probability in zip(
                    belief.competences, belief.learning_rates, belief.probabilities, strict=True
                )
            )
            mass = 0.0
            for value, probability in reaches:
                mass += probability
                if mass >= OPTIMISTIC_QUANTILE:
                    return value
            return reaches[-1][0]
        rows = belief.sample(rng=np.random.default_rng(PLANS_EXPECTATION_SEED), count=512)
        return float(np.quantile(np.minimum(1.0, rows[:, 0] + rows[:, 1] * tries_left), 0.9))

    def optimistic_policy_value(
        self,
        *,
        beliefs: Mapping[str, SkillBelief],
        tries_left: float,
        routes: Collection[str] | None = None,
    ) -> float:
        """An optimistic bound for the determinized search's open-list order: every
        skill (or, with `routes`, every named skill; the rest at their mean) at its
        reach as if every try left went to it."""
        competence = {
            name: (
                self.reach(belief=beliefs[name], tries_left=tries_left)
                if routes is None or name in routes
                else beliefs[name].mean_competence()
            )
            for name in self.plan_skills()
        }
        return max(
            reward * float(np.prod([competence[name] for name in plan]))
            for plan, reward in self.plan_rewards
        )

    def sample_thetas(
        self, *, beliefs: Mapping[str, SkillBelief], sample_skills: SampleSkills, count: int
    ) -> list[Any]:
        draws = {name: sample_skills(beliefs[name], count) for name in self.plan_skills()}
        return [{name: rows[i] for name, rows in draws.items()} for i in range(count)]

    def evaluate_theta(self, *, theta: Any) -> float:
        return max(
            reward * float(np.prod([theta[name].competence for name in plan]))
            for plan, reward in self.plan_rewards
        )

    def sample_policy_values(
        self, *, beliefs: Mapping[str, SkillBelief], rng: np.random.Generator, count: int
    ) -> NDArray[np.float64]:
        draws = {
            name: beliefs[name].sample(rng=rng, count=count)[:, 0] for name in self.plan_skills()
        }
        return np.max(
            [
                reward * np.prod([draws[name] for name in plan], axis=0)
                for plan, reward in self.plan_rewards
            ],
            axis=0,
        )

    def expected_policy_value(self, *, beliefs: Mapping[str, SkillBelief]) -> float:
        return float(
            self.sample_policy_values(
                beliefs=beliefs,
                rng=np.random.default_rng(PLANS_EXPECTATION_SEED),
                count=ROUTES_EXPECTATION_SAMPLES,
            ).mean()
        )
