"""`--pomdp-practice-skills`: ours plans only with the named skills' groundings; without
it every grounding stays."""

from types import SimpleNamespace

from hitl_pmp.methods.belief_space.tossing3d_method import Tossing3DPomdpMethod


def ground(*, name: str) -> SimpleNamespace:
    return SimpleNamespace(skill=SimpleNamespace(name=name), preconditions=frozenset())


def test_only_the_named_skills_are_kept() -> None:
    skills = tuple(
        ground(name=n) for n in ("Sweep", "PickFood", "GatherAndSweep", "ReturnFoodToRack")
    )
    kept = Tossing3DPomdpMethod.practice_skill_groundings(
        ground_skills=skills, names=frozenset({"Sweep", "GatherAndSweep"})
    )
    assert [g.skill.name for g in kept] == ["Sweep", "GatherAndSweep"]


def test_no_names_keeps_everything() -> None:
    skills = tuple(ground(name=n) for n in ("Sweep", "PickFood"))
    assert (
        Tossing3DPomdpMethod.practice_skill_groundings(ground_skills=skills, names=None) == skills
    )
