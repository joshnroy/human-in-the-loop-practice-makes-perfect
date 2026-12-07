"""DpMethod learns nothing from a human reset it asks for as setup on the way to its
practice target. Here rather than beside the other DpMethod tests because a real
reset builds the MuJoCo scene, which only the simulator CI job can render."""

from hitl_pmp.core.method.types import GroundSkill
from hitl_pmp.environments.sweepoffshelf3d.environment import SweepOffShelf3DEnvironment
from hitl_pmp.environments.sweepoffshelf3d.skill_provider import SweepOffShelf3DSkillProvider
from hitl_pmp.methods.practice_makes_perfect.dp_method import DpMethod


class TestSetupResetsTrainNothing:
    """The paper's learner updates only the skill being practiced (Josh, 2026-11-17):
    a human reset DP asks for on the way to its practice target is setup, so its outcome
    leaves DP's estimate of that reset where it was, as a robot reset's already does."""

    @staticmethod
    def _ground(*, method: DpMethod, name: str) -> GroundSkill:
        skill = next(skill for skill in method.skills() if skill.name == name)
        used: list = []
        for parameter in skill.parameters:
            used.append(
                next(o for o in method.objects() if o.type == parameter.type and o not in used)
            )
        return GroundSkill(skill=skill, objects=tuple(used))

    @staticmethod
    def _observed_human_tries(*, target: bool) -> int:
        env = SweepOffShelf3DEnvironment()
        method = DpMethod(
            env=env,
            skill_provider=SweepOffShelf3DSkillProvider(env=env),
            dp_budget=100.0,
            dp_solver="enumeration",
        )
        method.env.hard_reset()
        human = method.skill_provider.human_cube_bin_reset_skills()[0]
        if target:
            method.begin_practice_attempt(
                ground_skill=TestSetupResetsTrainNothing._ground(method=method, name="PickWiper")
            )
        method.record_human_skill_dispatch(ground_skill=human, before_atoms=frozenset())
        method.observe_help_granted(state=method.env.get_current_state())
        model = method.human_competence_model(ground_skill=human)
        return sum(len(cycle) for cycle in model.cycle_observations)

    def test_a_human_reset_on_the_way_to_a_target_is_not_learned_from(self) -> None:
        assert self._observed_human_tries(target=True) == 0

    def test_a_human_reset_outside_practice_setup_still_is(self) -> None:
        assert self._observed_human_tries(target=False) == 1
