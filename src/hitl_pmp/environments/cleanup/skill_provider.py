import numpy as np

from hitl_pmp.core.method.skill_provider import OraclePolicyProvider, SkillProvider
from hitl_pmp.core.method.types import GroundSkill, LabeledAction, Skill
from hitl_pmp.core.problem.environment.types import Action, Object, State, Type
from hitl_pmp.core.problem.tasks.types import Goal, Predicate

from .environment import DRAWERS, PICK, CleanupEnvironment
from .predicates import CleanupPredicates
from .skills import CleanupSkills


class CleanupSkillProvider(SkillProvider):
    """Every robot skill draws its two parameters uniformly from the unit square: the
    base sampler knows nothing of where a skill's success box is."""

    env: CleanupEnvironment
    offer_human_reset: bool = True

    def skills(self) -> tuple[Skill, ...]:
        return CleanupSkills.all()

    def predicates(self) -> tuple[Predicate, ...]:
        return CleanupPredicates.all()

    def types(self) -> tuple[Type, ...]:
        return (CleanupEnvironment.robot_type,)

    def objects(self) -> tuple[Object, ...]:
        return (self.env.robot,)

    def ground(self, *, name: str) -> GroundSkill:
        skill = next(s for s in (*self.skills(), CleanupSkills.human_reset()) if s.name == name)
        return GroundSkill(skill=skill, objects=(self.env.robot,))

    def sample_params(self, *, ground_skill: GroundSkill, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(0.0, 1.0, size=ground_skill.skill.param_dim)

    def compute_action(
        self, *, ground_skill: GroundSkill, params: np.ndarray, state: State
    ) -> Action:
        del state
        return self.env.action_for(skill=ground_skill.skill.name, params=params)

    def hand_selected_feature_transform(
        self, *, ground_skill: GroundSkill, state: State, params: np.ndarray
    ) -> list[float] | None:
        """A skill's outcome depends on its parameters alone, so they are all the
        sampler's classifier sees."""
        del ground_skill, state
        return [1.0, *(float(p) for p in params)]

    def goal_rewards(self) -> dict[str, float]:
        return {
            "InTop": self.env.top_reward,
            "InMiddle": self.env.middle_reward,
            "InBottom": self.env.bottom_reward,
        }

    def rewarded_plans(self) -> tuple[tuple[tuple[str, ...], float], ...]:
        """Each drawer's plan from the start and what its goal state is worth, for the
        belief-space method's deployment value (`RewardedPlansPracticeDomain`)."""
        rewards = self.goal_rewards()
        return tuple((plan, rewards[f"In{d}"]) for d, plan in DRAWER_PLANS.items())

    def human_cube_bin_reset_skill(self) -> GroundSkill | None:
        if not self.offer_human_reset:
            return None
        return self.ground(name=CleanupSkills.human_reset().name)

    def movables_reset_destination(self, *, ground_skill: GroundSkill) -> str | None:
        return ground_skill.skill.name


# Each drawer's plan from the start state, in order.
DRAWER_PLANS: dict[str, tuple[str, ...]] = {
    d: (*(f"Close{a}" for a in DRAWERS[:i]), PICK, f"Place{d}") for i, d in enumerate(DRAWERS)
}


class CleanupOracle(OraclePolicyProvider):
    """The bottom drawer's plan, the best-rewarded, at the centre of each success box."""

    env: CleanupEnvironment

    def get_labeled_action(self, *, state: State, goal: Goal) -> LabeledAction:
        del goal
        centres = CleanupEnvironment.box_centres(half_width=self.env.box_half_width)
        flags = {
            name: bool(v)
            for name, v in zip(
                CleanupEnvironment.robot_type.feature_names, state[self.env.robot], strict=True
            )
        }
        for skill in DRAWER_PLANS["Bottom"]:
            if CleanupEnvironment.preconditions_hold(skill=skill, flags=flags):
                return LabeledAction(
                    action=self.env.action_for(skill=skill, params=centres[skill]), label=skill
                )
        return LabeledAction(action=self.env.noop_action(), label="no-op")
