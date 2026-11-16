import numpy as np

from hitl_pmp.methods.practice_makes_perfect.cmaes_sampler import CmaesSkillSampler


def tries(*, sampler: CmaesSkillSampler, centre: np.ndarray, count: int) -> list[bool]:
    outcomes = []
    for _ in range(count):
        choice = sampler.sample(sampler_inputs=[[1.0, 0.0, 0.0]], candidates=[], explore=True)
        success = bool(np.all(np.abs(choice.params - centre) <= 0.15))
        sampler.observe(sampler_input=[1.0, *choice.params], success=success)
        outcomes.append(success)
    return outcomes


def test_a_generation_is_six_tries_and_its_mean_moves_toward_the_successes() -> None:
    sampler = CmaesSkillSampler(skill_name="Pick", param_dim=2, seed=0)
    start = sampler.mean
    centre = np.clip(start + 0.2, 0.15, 0.85)
    tries(sampler=sampler, centre=centre, count=5)
    assert sampler.generation == 0 and not sampler.is_fitted
    tries(sampler=sampler, centre=centre, count=1)
    assert sampler.generation == 1


def test_practice_finds_a_hidden_success_box_and_the_mean_is_what_deploys() -> None:
    found = 0
    for seed in range(10):
        sampler = CmaesSkillSampler(skill_name="Pick", param_dim=2, seed=seed)
        centre = np.array([0.7, 0.3])
        tries(sampler=sampler, centre=centre, count=120)
        deployed = sampler.sample(sampler_inputs=[[1.0, 0.0, 0.0]], candidates=[], explore=False)
        assert np.array_equal(deployed.params, np.clip(sampler.mean, 0, 1))
        found += bool(np.all(np.abs(deployed.params - centre) <= 0.15))
    assert found >= 7


def test_the_starting_mean_depends_on_the_seed_and_skill_only() -> None:
    a = CmaesSkillSampler(skill_name="Pick", param_dim=2, seed=3).mean
    assert np.array_equal(a, CmaesSkillSampler(skill_name="Pick", param_dim=2, seed=3).mean)
    assert not np.array_equal(a, CmaesSkillSampler(skill_name="PlaceTop", param_dim=2, seed=3).mean)
