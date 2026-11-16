"""Deployment value when the goal can be reached by several fixed skill plans of
unequal reward (the Deliberate Practice paper's Cleanup).

Each plan is attempted once and a failed skill ends the task, as an absorbing failure
does in DP's task MDP, so a set of competences is worth `max_p(reward_p * prod_{s in p}
competence_s)`: the value the deployed policy that picks the best plan attains."""

from collections import OrderedDict
from collections.abc import Collection, Mapping
from typing import Any, ClassVar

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
            values = np.minimum(
                1.0, np.asarray(belief.competences) + np.asarray(belief.learning_rates) * tries_left
            )
            order = np.argsort(values, kind="stable")
            mass = np.cumsum(np.asarray(belief.probabilities)[order])
            crossing = int(np.searchsorted(mass, OPTIMISTIC_QUANTILE - 1e-12))
            return float(values[order][min(crossing, len(order) - 1)])
        rows = belief.sample(rng=np.random.default_rng(PLANS_EXPECTATION_SEED), count=512)
        return float(np.quantile(np.minimum(1.0, rows[:, 0] + rows[:, 1] * tries_left), 0.9))

    # A belief's mean, by object: the bound asks for the same belief's mean once per
    # try count it weighs. The belief is kept with its mean, so an id is never reused
    # while its entry lives.
    MEAN_MEMO_SIZE: ClassVar[int] = 4096
    _mean_memo: ClassVar[OrderedDict[int, tuple[SkillBelief, float]]] = OrderedDict()

    @staticmethod
    def mean_of(*, belief: SkillBelief) -> float:
        memo = RewardedPlansPracticeDomain._mean_memo
        entry = memo.get(id(belief))
        if entry is not None and entry[0] is belief:
            return entry[1]
        mean = belief.mean_competence()
        memo[id(belief)] = (belief, mean)
        while len(memo) > RewardedPlansPracticeDomain.MEAN_MEMO_SIZE:
            memo.popitem(last=False)
        return mean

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
                else self.mean_of(belief=beliefs[name])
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
        key = self.value_memo_key(beliefs=beliefs)
        memo = RewardedPlansPracticeDomain._value_memo
        if key is not None and (cached := memo.get(key)) is not None:
            memo.move_to_end(key)
            return cached
        value = float(
            self.sample_policy_values(
                beliefs=beliefs,
                rng=np.random.default_rng(PLANS_EXPECTATION_SEED),
                count=ROUTES_EXPECTATION_SAMPLES,
            ).mean()
        )
        if key is not None:
            memo[key] = value
            while len(memo) > RewardedPlansPracticeDomain.VALUE_MEMO_SIZE:
                memo.popitem(last=False)
        return value

    # The fixed-seed value is a pure function of each plan skill's weights and
    # competences (`RewardedRoutesPracticeDomain.value_memo_key`), and a search values
    # the same beliefs many times.
    VALUE_MEMO_SIZE: ClassVar[int] = 4096
    _value_memo: ClassVar[OrderedDict[tuple[object, ...], float]] = OrderedDict()

    def value_memo_key(self, *, beliefs: Mapping[str, SkillBelief]) -> tuple[object, ...] | None:
        parts: list[object] = [self.plan_rewards]
        for name in self.plan_skills():
            belief = beliefs[name]
            if type(belief) is not WeightedHypothesisBelief:
                return None
            parts.append(
                np.array(belief.probabilities).tobytes() + np.array(belief.competences).tobytes()
            )
        return tuple(parts)
