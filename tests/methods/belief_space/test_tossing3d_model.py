import inspect
from itertools import product

import numpy as np
import pytest

from hitl_pmp.core.method.types import GroundSkill
from hitl_pmp.core.problem.tasks.types import GroundAtom
from hitl_pmp.environments.tossing3d.environment import Tossing3DEnvironment
from hitl_pmp.environments.tossing3d.predicates import (
    BIN_ON_OPPOSITE_SIDE,
    BIN_ON_ROBOT_SIDE,
    CUBE_ON_OPPOSITE_SIDE,
    CUBE_ON_ROBOT_SIDE,
    HOLDING,
    NOT_HOLDING,
)
from hitl_pmp.environments.tossing3d.skill_provider import Tossing3DSkillProvider
from hitl_pmp.methods.belief_space.competence_inference.belief import BayesianSkillBelief
from hitl_pmp.methods.belief_space.expectimax import ExpectimaxPlanner
from hitl_pmp.methods.belief_space.tossing3d_constants import (
    HUMAN_RESET_SKILLS,
    OPEN_GRIPPER_SKILL,
    PICK_SKILL,
    POUR_BIN_SKILL,
    RESET_OPPOSITE_SIDE_SKILL,
    RESET_SAME_SIDE_SKILL,
    TOSS_SKILL,
)
from hitl_pmp.methods.belief_space.tossing3d_model import Tossing3DPracticeModel
from hitl_pmp.methods.belief_space.tossing3d_observation_model import (
    condition_skill_belief,
    make_default_tossing3d_belief,
    make_skill_belief_prior,
    mean_competence,
    mean_cost,
    mean_learning_rate,
    refit_belief_state,
    refit_skill_belief,
)
from hitl_pmp.methods.belief_space.tossing3d_transition_model import (
    GroundSkillText,
    estimated_action_cost,
    make_tossing3d_search_state,
    render_atoms,
)
from hitl_pmp.methods.belief_space.types.belief_state import Tossing3DBeliefState
from hitl_pmp.methods.belief_space.types.particle_filter_belief import (
    ParticleFilterBelief,
    create_broad_particle_prior,
    create_fixed_performance_cost_prior,
)
from hitl_pmp.methods.belief_space.types.search_state import Tossing3DSearchState
from hitl_pmp.methods.belief_space.types.skill_belief import (
    SkillBelief,
    SkillHypothesis,
    WeightedHypothesis,
)
from hitl_pmp.methods.belief_space.types.stop_action import STOP_ACTION
from hitl_pmp.methods.belief_space.types.theta import Tossing3DTheta
from hitl_pmp.methods.belief_space.types.weighted_hypothesis_belief import (
    WeightedHypothesisBelief,
)
from hitl_pmp.planning.grounding import SkillGrounder


def _domain_model(**kwargs: object) -> Tossing3DPracticeModel:
    env = Tossing3DEnvironment(scene_bg=False)
    provider = Tossing3DSkillProvider(env=env)
    skills = provider.skills()
    reset_cost = kwargs.pop("reset_cost", None)
    if reset_cost is not None:
        resets = provider.human_cube_bin_reset_skills()
        assert resets
        skills = (*skills, *(reset.skill for reset in resets))
    ground_skills = SkillGrounder.applicable_ground_skills(
        skills=skills,
        objects=provider.objects(),
        true_atoms=SkillGrounder.all_possible_ground_atoms(
            objects=provider.objects(), predicates=provider.predicates()
        ),
    )
    return Tossing3DPracticeModel(ground_skills=tuple(ground_skills), **kwargs)


def _priced(*, state: Tossing3DBeliefState, model: Tossing3DPracticeModel) -> Tossing3DBeliefState:
    """The forecast a run's accounting supplies: one unit per ground skill."""
    return state.model_copy(
        update={"expected_execution_costs": {str(g): 1.0 for g in model.ground_skills}}
    )


def _ground_skill(*, model: Tossing3DPracticeModel, name: str):
    return next(skill for skill in model.ground_skills if skill.skill.name == name)


def _belief(*, state: Tossing3DBeliefState, skill_name: str) -> SkillBelief:
    return state.skill_beliefs[skill_name]


def _pending_examples(*, state: Tossing3DBeliefState, skill_name: str) -> int:
    return state.pending_examples.get(skill_name, 0)


def _point_state(
    *, toss: float, pick: float, open_gripper: float, accumulated_cost: float = 0.0
) -> Tossing3DBeliefState:
    return Tossing3DBeliefState(
        skill_beliefs={
            TOSS_SKILL: _point_belief(competence=toss, learning_rate=0.0),
            PICK_SKILL: _point_belief(competence=pick, learning_rate=0.0),
            OPEN_GRIPPER_SKILL: _point_belief(competence=open_gripper, learning_rate=0.0),
        },
        accumulated_cost=accumulated_cost,
    )


def _weighted_default_state() -> Tossing3DBeliefState:
    return Tossing3DBeliefState(
        skill_beliefs={
            skill: make_skill_belief_prior()
            for skill in (PICK_SKILL, TOSS_SKILL, OPEN_GRIPPER_SKILL)
        }
    )


def _search_state(
    *, model: Tossing3DPracticeModel, state: Tossing3DBeliefState, action_name: str
) -> Tossing3DSearchState:
    action = _ground_skill(model=model, name=action_name)
    env = Tossing3DEnvironment(scene_bg=False)
    invariants = {
        GroundAtom(
            predicate=BIN_ON_OPPOSITE_SIDE,
            objects=(env.bin, env.barrier),
        ),
    }
    if all(atom.predicate != HOLDING for atom in action.preconditions):
        invariants.add(GroundAtom(predicate=NOT_HOLDING, objects=(env.robot, env.cube)))
    return make_tossing3d_search_state(state=state, true_atoms=action.preconditions | invariants)


def _action(
    *, model: Tossing3DPracticeModel, search_state: Tossing3DSearchState, name: str
) -> GroundSkill:
    return next(
        action
        for action in model.get_valid_actions(environment_state=search_state)
        if action.skill.name == name
    )


def _outcomes(*, model: Tossing3DPracticeModel, state: Tossing3DBeliefState, name: str):
    search_state = _search_state(model=model, state=state, action_name=name)
    return model.outcomes(
        environment_state=search_state,
        state=state,
        action=_action(model=model, search_state=search_state, name=name),
    )


def _expected_stop_value(*, model: Tossing3DPracticeModel, state: Tossing3DBeliefState) -> float:
    projected = refit_belief_state(state=state)
    deployment_value = sum(
        pick.probability
        * toss.probability
        * opened.probability
        * model.evaluate_policy(
            sampled_theta=Tossing3DTheta(
                pick=pick.hypothesis,
                toss=toss.hypothesis,
                open_gripper=opened.hypothesis,
            )
        )
        for pick, toss, opened in product(
            _belief(state=projected, skill_name=PICK_SKILL).hypotheses,
            _belief(state=projected, skill_name=TOSS_SKILL).hypotheses,
            _belief(state=projected, skill_name=OPEN_GRIPPER_SKILL).hypotheses,
        )
    )
    return model.G(policy_value=deployment_value, summed_cost=state.accumulated_cost)


def test_G_returns_policy_value_within_hard_budget() -> None:
    model = Tossing3DPracticeModel()
    assert model.G(policy_value=2.5, summed_cost=20.0) == pytest.approx(2.5)


def test_G_returns_negative_infinity_beyond_hard_budget() -> None:
    model = Tossing3DPracticeModel()
    assert model.G(policy_value=2.5, summed_cost=20.001) == -float("inf")


def test_G_subtracts_linear_cost() -> None:
    model = Tossing3DPracticeModel(linear_cost_lambda=0.01)
    assert model.G(policy_value=0.8, summed_cost=5.0) == pytest.approx(0.75)


def test_linear_G_has_no_hard_budget() -> None:
    model = Tossing3DPracticeModel(linear_cost_lambda=0.01)
    assert model.G(policy_value=0.8, summed_cost=25.0) == pytest.approx(0.55)


def test_zero_linear_cost_lambda_is_unconstrained() -> None:
    model = Tossing3DPracticeModel(linear_cost_lambda=0.0)
    assert model.G(policy_value=0.8, summed_cost=1_000_000.0) == pytest.approx(0.8)


def test_budget_does_not_change_environment_action_applicability() -> None:
    model = _domain_model(reset_cost=1.0)
    state = make_default_tossing3d_belief().model_copy(update={"accumulated_cost": 21.0})
    search_state = _search_state(model=model, state=state, action_name=PICK_SKILL)
    assert model.get_valid_actions(environment_state=search_state)


def test_search_prunes_state_beyond_hard_budget() -> None:
    model = _domain_model(reset_cost=1.0)
    state = make_default_tossing3d_belief().model_copy(update={"accumulated_cost": 21.0})
    search_state = _search_state(model=model, state=state, action_name=PICK_SKILL)
    value, action = ExpectimaxPlanner().solve(
        environment_state=search_state,
        belief_state=state,
        summed_cost=state.accumulated_cost,
        horizon=3,
        model=model,
    )
    assert value == -float("inf")
    assert action == STOP_ACTION


def test_search_chooses_stop_when_every_continuation_crosses_hard_budget() -> None:
    model = _domain_model(reset_cost=1.0)
    state = make_default_tossing3d_belief(include_human_reset=True).model_copy(
        update={"accumulated_cost": 20.0}
    )
    search_state = _search_state(model=model, state=state, action_name=PICK_SKILL)
    value, action = ExpectimaxPlanner().solve(
        environment_state=search_state,
        belief_state=state,
        summed_cost=state.accumulated_cost,
        horizon=1,
        model=model,
    )
    assert np.isfinite(value)
    assert action == STOP_ACTION


def test_search_protocol_charges_accumulated_cost_once() -> None:
    state = _point_state(toss=0.8, pick=0.5, open_gripper=1.0, accumulated_cost=3.0)
    model = Tossing3DPracticeModel(linear_cost_lambda=0.01)
    value, action = ExpectimaxPlanner().solve(
        environment_state=make_tossing3d_search_state(state=state, true_atoms=frozenset()),
        belief_state=state,
        summed_cost=state.accumulated_cost,
        horizon=3,
        model=model,
    )
    assert value == pytest.approx(_expected_stop_value(model=model, state=state))
    assert action == STOP_ACTION


def test_search_protocol_merges_identical_exploration_successors() -> None:
    state = make_default_tossing3d_belief()
    state = state.model_copy(
        update={
            "skill_beliefs": {
                **state.skill_beliefs,
                TOSS_SKILL: _point_belief(competence=0.5),
            }
        }
    )
    model = _domain_model(random_toss_competence=0.5)
    state = _priced(state=state, model=model)
    environment_state = _search_state(model=model, state=state, action_name=TOSS_SKILL)
    action = _action(model=model, search_state=environment_state, name=TOSS_SKILL)
    successors = model.sample_next_states(
        environment_state=environment_state,
        practice_action=action,
        belief_state=state,
    )
    assert len(successors) == 2
    probabilities = [
        model.transition_probability(
            potential_next_environment_state=successor,
            sampled_cost=cost,
            environment_state=environment_state,
            practice_action=action,
            belief_state=state,
        )
        for successor, cost in successors
    ]
    assert probabilities == pytest.approx([0.5, 0.5])


def test_unseen_toss_failure_retains_empirical_identity_prior() -> None:
    """Side-aware operators retain the measured failure model rather than assuming release."""
    model = _domain_model(exploration_epsilon=0.0)
    state = _priced(state=_point_state(toss=0.5, pick=0.5, open_gripper=1.0), model=model)
    before = _search_state(model=model, state=state, action_name=TOSS_SKILL)
    outcomes = _outcomes(model=model, state=state, name=TOSS_SKILL)
    assert len(outcomes) == 2
    assert outcomes[1][2] == before.true_atoms
    assert any(
        atom.predicate in {CUBE_ON_ROBOT_SIDE, CUBE_ON_OPPOSITE_SIDE} for atom in outcomes[0][2]
    )
    assert not any(atom.predicate == HOLDING for atom in outcomes[0][2])


def _point_belief(*, competence: float, learning_rate: float = 0.1) -> SkillBelief:
    return WeightedHypothesisBelief(
        hypotheses=(
            WeightedHypothesis(
                hypothesis=SkillHypothesis(competence=competence, learning_rate=learning_rate),
                probability=1.0,
            ),
        )
    )


def test_particle_prior_is_continuous_seeded_and_normalized() -> None:
    first = create_broad_particle_prior(num_particles=128, seed=7)
    second = create_broad_particle_prior(num_particles=128, seed=7)

    assert first == second
    assert isinstance(first, ParticleFilterBelief)
    parameters, weights = first.arrays()
    assert parameters.shape == (128, 3)
    assert weights.sum() == pytest.approx(1.0)
    assert np.all((parameters[:, :2] >= 0.0) & (parameters[:, :2] <= 1.0))
    assert np.all((parameters[:, 2] >= 0.0) & (parameters[:, 2] <= 20.0))
    assert np.max(parameters[:, 1]) > 0.9
    assert np.any(~np.isin(parameters[:, 1], (0.0, 1.0)))


def test_particle_prior_matches_configured_marginal_moments_and_quantiles() -> None:
    prior = create_broad_particle_prior(num_particles=16_384, seed=31)
    parameters, _ = prior.arrays()

    # Beta(10, 1), Uniform(0, 1), and 20*Beta(1, 9), respectively.
    np.testing.assert_allclose(parameters.mean(axis=0), [10 / 11, 0.5, 2.0], atol=2e-3)
    np.testing.assert_allclose(
        np.quantile(parameters, 0.5, axis=0),
        [0.5 ** (1 / 10), 0.5, 20 * (1 - 0.5 ** (1 / 9))],
        atol=2e-3,
    )


def test_particle_prior_stratified_marginals_are_approximately_independent() -> None:
    for seed in (0, 1, 7, 31, 99):
        prior = create_broad_particle_prior(num_particles=1_024, seed=seed)
        parameters, _ = prior.arrays()
        correlations = np.corrcoef(parameters, rowvar=False)

        np.testing.assert_allclose(np.diag(correlations), 1.0)
        assert np.max(np.abs(correlations[np.triu_indices(3, k=1)])) < 0.1


def test_fixed_performance_prior_uses_the_same_stratified_cost_marginal() -> None:
    prior = create_fixed_performance_cost_prior(
        num_particles=16_384, seed=33, competence=1.0, learning_rate=0.0
    )
    parameters, weights = prior.arrays()

    np.testing.assert_allclose(parameters[:, 0], 1.0)
    np.testing.assert_allclose(parameters[:, 1], 0.0)
    assert parameters[:, 2].min() > 0.0
    assert parameters[:, 2].max() < 20.0
    assert parameters[:, 2].mean() == pytest.approx(2.0, abs=2e-3)
    assert np.median(parameters[:, 2]) == pytest.approx(20 * (1 - 0.5 ** (1 / 9)), abs=2e-3)
    np.testing.assert_allclose(weights, 1 / len(weights))


def test_finite_grid_prior_uses_full_learning_rate_range() -> None:
    prior = make_skill_belief_prior()

    learning_rates = {item.hypothesis.learning_rate for item in prior.hypotheses}
    assert min(learning_rates) == 0.0
    assert max(learning_rates) == 1.0
    assert len(learning_rates) == 21


def test_particle_and_legacy_hypothesis_priors_share_parameter_bounds() -> None:
    weighted = make_skill_belief_prior()
    particle = create_broad_particle_prior(num_particles=1_024, seed=7)
    particle_parameters, _ = particle.arrays()
    weighted_parameters = np.asarray([
        [item.hypothesis.competence, item.hypothesis.learning_rate] for item in weighted.hypotheses
    ])

    np.testing.assert_allclose(weighted_parameters.min(axis=0), [0.0, 0.0])
    np.testing.assert_allclose(weighted_parameters.max(axis=0), [1.0, 1.0])
    assert particle_parameters[:, 0].mean() == pytest.approx(10 / 11, abs=1e-3)
    assert particle_parameters[:, 1].mean() == pytest.approx(0.5, abs=1e-3)


def test_belief_state_round_trips_particle_representation() -> None:
    state = make_default_tossing3d_belief(num_particles=32, seed=3)

    restored = Tossing3DBeliefState.model_validate_json(state.model_dump_json())

    assert restored == state


def test_belief_state_round_trips_legacy_weighted_representation() -> None:
    state = Tossing3DBeliefState(skill_beliefs={PICK_SKILL: make_skill_belief_prior()})

    restored = Tossing3DBeliefState.model_validate_json(state.model_dump_json())

    assert restored == state


def test_particle_belief_round_trips_through_json_without_expanding_particles() -> None:
    prior = create_broad_particle_prior(num_particles=128, seed=8)

    restored = ParticleFilterBelief.model_validate_json(prior.model_dump_json())

    assert restored == prior
    actual_parameters, actual_weights = restored.arrays()
    expected_parameters, expected_weights = prior.arrays()
    np.testing.assert_array_equal(actual_parameters, expected_parameters)
    np.testing.assert_array_equal(actual_weights, expected_weights)


def test_particle_filter_conditions_with_bernoulli_likelihood() -> None:
    prior = create_broad_particle_prior(num_particles=1_000, seed=9)
    posterior = prior.condition_outcome(success=True)

    assert mean_competence(belief=posterior) > mean_competence(belief=prior)
    assert float(posterior.diagnostics()["effective_sample_size"]) > 0.0


def test_no_run_conditions_a_belief_on_cost() -> None:
    """The particle-filter cost posterior was never fed (observed_cost=None at both
    real call sites) and its support stopped at 20; it is deleted. A skill's price is
    the cost estimator's (--pomdp-cost-estimator); a belief's cost column is its fixed
    prior, read only when no practice-cost file prices the skill."""
    assert (
        "observed_cost" not in inspect.signature(Tossing3DPracticeModel.observe_outcome).parameters
    )
    for belief_type in (ParticleFilterBelief, BayesianSkillBelief):
        assert not hasattr(belief_type, "condition_cost")
        assert not hasattr(belief_type, "condition_execution")


def test_sampled_theta_contains_joint_cost_particle() -> None:
    model = _domain_model()
    state = make_default_tossing3d_belief(num_particles=128, seed=19)

    theta = model.sample_theta_from_belief(belief_state=state)

    assert 0.0 <= theta.pick.cost <= 20.0
    assert 0.0 <= theta.toss.cost <= 20.0
    assert 0.0 <= theta.open_gripper.cost <= 20.0


def test_search_transition_uses_certainty_equivalent_mean_cost() -> None:
    state = make_default_tossing3d_belief(num_particles=128, seed=21)
    model = _domain_model()

    outcomes = _outcomes(model=model, state=state, name=PICK_SKILL)

    costs = {next_state.accumulated_cost - state.accumulated_cost for _, next_state, _ in outcomes}
    assert len(costs) == 1
    assert next(iter(costs)) == pytest.approx(mean_cost(belief=state.skill_beliefs[PICK_SKILL]))


def test_cycle_refit_does_not_manufacture_learning_rate_evidence() -> None:
    prior = create_broad_particle_prior(num_particles=128, seed=12)
    state = Tossing3DBeliefState(
        skill_beliefs={TOSS_SKILL: prior}, pending_examples={TOSS_SKILL: 2}
    )
    posterior = refit_belief_state(state=state)
    assert posterior.skill_beliefs[TOSS_SKILL] == prior.refit(training_examples=2)
    assert posterior.pending_examples == {}


def test_cycle_refit_without_examples_is_an_identity_forecast() -> None:
    prior = create_broad_particle_prior(num_particles=128, seed=14)
    state = Tossing3DBeliefState(skill_beliefs={TOSS_SKILL: prior})
    assert refit_belief_state(state=state).skill_beliefs[TOSS_SKILL] == prior


def test_particle_filter_resampling_is_seeded_and_reports_diagnostics() -> None:
    prior = create_broad_particle_prior(num_particles=128, seed=11)
    first = prior
    second = prior
    for _ in range(8):
        first = first.condition_outcome(success=False)
        second = second.condition_outcome(success=False)

    assert first == second
    diagnostics = first.diagnostics()
    assert int(diagnostics["resampling_count"]) > 0
    assert diagnostics["num_particles"] == 128


def test_particle_filter_resampling_rejuvenates_learning_rate_particles() -> None:
    prior = create_broad_particle_prior(num_particles=256, seed=15)
    posterior = prior
    for _ in range(12):
        posterior = posterior.condition_outcome(success=False)

    parameters, _ = posterior.arrays()
    learning_rates = parameters[:, 1]
    assert int(posterior.diagnostics()["resampling_count"]) > 0
    assert np.all((learning_rates >= 0.0) & (learning_rates <= 1.0))
    assert np.unique(learning_rates).size > 1


def test_particle_filter_rejuvenation_preserves_joint_parameter_correlation() -> None:
    prior = create_broad_particle_prior(num_particles=2_000, seed=16)
    parameters, weights = prior.arrays()
    parameters = parameters.copy()
    parameters[:, 1] = parameters[:, 0] * 0.1
    correlated = prior.from_arrays(parameters=parameters, weights=weights)
    posterior = correlated
    for _ in range(8):
        posterior = posterior.condition_outcome(success=True)

    parameters, _ = posterior.arrays()
    assert np.corrcoef(parameters.T)[0, 1] > 0.95


def test_particle_filter_accepts_observation_after_boundary_rejuvenation() -> None:
    prior = create_broad_particle_prior(num_particles=256, seed=17)
    posterior = prior
    for _ in range(30):
        posterior = posterior.condition_outcome(success=True)

    posterior = posterior.condition_outcome(success=False)

    _, weights = posterior.arrays()
    assert weights.sum() == pytest.approx(1.0)


def test_particle_prediction_advances_competence_but_not_learning_rate() -> None:
    prior = create_broad_particle_prior(num_particles=128, seed=13)
    predicted = refit_skill_belief(belief=prior, training_examples=2)

    assert isinstance(predicted, ParticleFilterBelief)
    before, _ = prior.arrays()
    assert isinstance(predicted, ParticleFilterBelief)
    after, _ = predicted.arrays()
    np.testing.assert_array_equal(after[:, 1], before[:, 1])
    assert np.all(after[:, 0] >= before[:, 0])


def test_learning_rate_process_transition_is_seeded_and_changes_only_eta() -> None:
    prior = create_broad_particle_prior(num_particles=256, seed=23)

    first = prior.advance_learning_rate(process_noise_std=0.05)
    second = prior.advance_learning_rate(process_noise_std=0.05)

    assert first == second
    before, before_weights = prior.arrays()
    after, after_weights = first.arrays()
    np.testing.assert_array_equal(after[:, 0], before[:, 0])
    np.testing.assert_array_equal(after[:, 2], before[:, 2])
    np.testing.assert_array_equal(after_weights, before_weights)
    assert np.any(after[:, 1] != before[:, 1])
    assert np.all((after[:, 1] >= 0.0) & (after[:, 1] <= 1.0))
    assert first.process_transition_count == 1


def test_learning_rate_process_transition_advances_replayable_random_stream() -> None:
    prior = create_broad_particle_prior(num_particles=256, seed=25)
    first = prior.advance_learning_rate(process_noise_std=0.05)
    second = first.advance_learning_rate(process_noise_std=0.05)
    reloaded = ParticleFilterBelief.model_validate_json(first.model_dump_json())
    replayed_second = reloaded.advance_learning_rate(process_noise_std=0.05)

    first_parameters, _ = first.arrays()
    second_parameters, _ = second.arrays()
    replayed_parameters, _ = replayed_second.arrays()
    assert second.process_transition_count == 2
    assert np.any(second_parameters[:, 1] != first_parameters[:, 1])
    np.testing.assert_array_equal(replayed_parameters, second_parameters)
    assert not np.any(np.isin(second_parameters[:, 1], (0.0, 1.0)))


def test_cycle_refit_applies_learning_rate_process_noise_without_examples() -> None:
    prior = create_broad_particle_prior(num_particles=128, seed=24)
    state = Tossing3DBeliefState(skill_beliefs={TOSS_SKILL: prior})

    posterior = refit_belief_state(
        state=state,
        learning_rate_process_noise_std=0.05,
    )

    before, _ = prior.arrays()
    after, _ = posterior.skill_beliefs[TOSS_SKILL].arrays()
    np.testing.assert_array_equal(after[:, 0], before[:, 0])
    assert np.any(after[:, 1] != before[:, 1])


def test_applicable_actions_include_same_destination_reset_self_loops() -> None:
    model = _domain_model(reset_cost=0.2)
    belief = make_default_tossing3d_belief()
    reset = _ground_skill(model=model, name=RESET_SAME_SIDE_SKILL)
    pick = _ground_skill(model=model, name=PICK_SKILL)
    ready = make_tossing3d_search_state(
        state=belief, true_atoms=pick.preconditions | reset.preconditions | reset.add_effects
    )
    actions = model.get_valid_actions(environment_state=ready)
    assert pick in actions
    assert reset in actions
    assert any(action.skill.name == RESET_OPPOSITE_SIDE_SKILL for action in actions)


def test_search_state_serializes_ees_atoms_without_serializing_predicate_functions() -> None:
    model = _domain_model()
    state = _search_state(
        model=model, state=make_default_tossing3d_belief(), action_name=PICK_SKILL
    )
    serialized = state.model_dump(mode="json")
    assert serialized["atoms"] == sorted(str(atom) for atom in state.true_atoms)
    assert "true_atoms" not in serialized
    assert "state" not in serialized


def test_search_state_reuses_rendered_atoms() -> None:
    model = _domain_model()
    belief = make_default_tossing3d_belief()
    true_atoms = _ground_skill(model=model, name=PICK_SKILL).preconditions
    render_atoms.cache_clear()

    first = make_tossing3d_search_state(state=belief, true_atoms=true_atoms)
    cache_after_first = render_atoms.cache_info()
    second = make_tossing3d_search_state(state=belief, true_atoms=true_atoms)

    assert first.atoms == second.atoms
    assert render_atoms.cache_info().hits == cache_after_first.hits + 1


def test_batched_sampling_and_evaluation_matches_individual_theta_path() -> None:
    belief = make_default_tossing3d_belief()
    individual_model = Tossing3DPracticeModel(seed=123)
    batched_model = Tossing3DPracticeModel(seed=123)
    samples = individual_model.sample_thetas_from_belief(belief_state=belief, num_samples=100)

    assert batched_model.sample_policy_values_from_belief(
        belief_state=belief, num_samples=100
    ) == pytest.approx([
        individual_model.evaluate_policy(sampled_theta=sample) for sample in samples
    ])


@pytest.mark.parametrize("action_name", [PICK_SKILL, OPEN_GRIPPER_SKILL])
def test_human_reset_is_available_when_not_holding(*, action_name: str) -> None:
    model = _domain_model(reset_cost=1.0)
    state = make_default_tossing3d_belief()
    search_state = _search_state(model=model, state=state, action_name=action_name)
    reset = _ground_skill(model=model, name=RESET_SAME_SIDE_SKILL)
    assert reset.preconditions == frozenset()
    assert reset.preconditions <= search_state.true_atoms
    assert RESET_SAME_SIDE_SKILL in {
        action.skill.name for action in model.get_valid_actions(environment_state=search_state)
    }  # The other destination changes the symbolic state.


def test_human_reset_remains_available_while_holding() -> None:
    model = _domain_model(reset_cost=1.0)
    state = make_default_tossing3d_belief()
    search_state = _search_state(model=model, state=state, action_name=TOSS_SKILL)
    assert RESET_SAME_SIDE_SKILL in {
        action.skill.name for action in model.get_valid_actions(environment_state=search_state)
    }


def test_disabling_human_reset_removes_only_that_ees_skill() -> None:
    with_reset = _domain_model(reset_cost=1.0)
    without_reset = _domain_model(reset_cost=None)
    state = make_default_tossing3d_belief()
    with_state = _search_state(model=with_reset, state=state, action_name=TOSS_SKILL)
    without_state = _search_state(model=without_reset, state=state, action_name=TOSS_SKILL)
    assert {
        action.skill.name for action in with_reset.get_valid_actions(environment_state=with_state)
    } - {
        action.skill.name
        for action in without_reset.get_valid_actions(environment_state=without_state)
    } == HUMAN_RESET_SKILLS


def test_human_reset_observation_updates_its_joint_belief_without_training_credit() -> None:
    model = _domain_model(reset_cost=0.25)
    state = make_default_tossing3d_belief(include_human_reset=True)
    reset = _ground_skill(model=model, name=RESET_SAME_SIDE_SKILL)
    success_only = condition_skill_belief(
        belief=state.skill_beliefs[RESET_SAME_SIDE_SKILL], success=True
    )
    assert mean_competence(belief=success_only) > mean_competence(
        belief=state.skill_beliefs[RESET_SAME_SIDE_SKILL]
    )
    observed = model.observe_outcome(
        state=state,
        ground_skill=reset,
        success=True,
        was_random_exploration=False,
    )
    assert (
        observed.skill_beliefs[RESET_SAME_SIDE_SKILL] != state.skill_beliefs[RESET_SAME_SIDE_SKILL]
    )
    assert observed.pending_examples.get(RESET_SAME_SIDE_SKILL, 0) == 1


def test_human_reset_transition_uses_posterior_competence() -> None:
    model = _domain_model(reset_cost=0.25)
    state = make_default_tossing3d_belief(include_human_reset=True)
    outcomes = _outcomes(model=model, state=state, name=RESET_SAME_SIDE_SKILL)
    competence = mean_competence(belief=state.skill_beliefs[RESET_SAME_SIDE_SKILL])
    assert [outcome[0] for outcome in outcomes] == pytest.approx([competence, 1 - competence])
    estimated_cost = mean_cost(belief=state.skill_beliefs[RESET_SAME_SIDE_SKILL])
    assert all(outcome[1].accumulated_cost == pytest.approx(estimated_cost) for outcome in outcomes)
    assert all(
        outcome[1].pending_examples == {**state.pending_examples, RESET_SAME_SIDE_SKILL: 1}
        for outcome in outcomes
    )
    assert mean_competence(belief=outcomes[0][1].skill_beliefs[RESET_SAME_SIDE_SKILL]) > competence
    assert mean_competence(belief=outcomes[1][1].skill_beliefs[RESET_SAME_SIDE_SKILL]) < competence


@pytest.mark.parametrize("engine", ["grid", "particle"])
def test_human_reset_uses_bayesian_competence_without_mutating_prior(*, engine: str) -> None:
    model = _domain_model(reset_cost=0.25)
    state = make_default_tossing3d_belief(
        include_human_reset=True, model="local_trend", engine=engine, num_particles=32
    )
    original = state.model_dump_json()
    competence = mean_competence(belief=state.skill_beliefs[RESET_SAME_SIDE_SKILL])
    outcomes = _outcomes(model=model, state=state, name=RESET_SAME_SIDE_SKILL)
    assert [p for p, _, _ in outcomes] == pytest.approx([competence, 1 - competence])
    assert mean_competence(belief=outcomes[0][1].skill_beliefs[RESET_SAME_SIDE_SKILL]) > competence
    assert mean_competence(belief=outcomes[1][1].skill_beliefs[RESET_SAME_SIDE_SKILL]) < competence
    assert all(s.pending_examples[RESET_SAME_SIDE_SKILL] == 1 for _, s, _ in outcomes)
    assert state.model_dump_json() == original


def test_human_reset_refit_preserves_performance_without_synthetic_learning() -> None:
    model = _domain_model(reset_cost=0.25)
    reset = _ground_skill(model=model, name=RESET_SAME_SIDE_SKILL)
    observed = model.observe_outcome(
        state=make_default_tossing3d_belief(include_human_reset=True),
        ground_skill=reset,
        success=True,
        was_random_exploration=False,
    )
    posterior = refit_belief_state(state=observed)
    assert posterior.skill_beliefs[RESET_SAME_SIDE_SKILL] == observed.skill_beliefs[
        RESET_SAME_SIDE_SKILL
    ].refit(training_examples=1).advance_learning_rate(process_noise_std=0.0)
    assert posterior.pending_examples == {}


def test_pick_outcomes_update_only_its_own_posterior() -> None:
    state = make_default_tossing3d_belief()
    model = _domain_model()
    search_state = _search_state(model=model, state=state, action_name=PICK_SKILL)
    outcomes = _outcomes(model=model, state=state, name=PICK_SKILL)
    competence = mean_competence(belief=state.skill_beliefs[PICK_SKILL])
    assert [outcome[0] for outcome in outcomes] == pytest.approx([competence, 1 - competence])
    assert all(
        _belief(state=outcome[1], skill_name=TOSS_SKILL)
        == _belief(state=state, skill_name=TOSS_SKILL)
        for outcome in outcomes
    )
    assert all(
        _pending_examples(state=outcome[1], skill_name=TOSS_SKILL) == 0 for outcome in outcomes
    )
    assert all(
        _pending_examples(state=outcome[1], skill_name=PICK_SKILL) == 1 for outcome in outcomes
    )
    assert mean_competence(
        belief=_belief(state=outcomes[0][1], skill_name=PICK_SKILL)
    ) > mean_competence(belief=_belief(state=state, skill_name=PICK_SKILL))
    assert mean_competence(
        belief=_belief(state=outcomes[1][1], skill_name=PICK_SKILL)
    ) < mean_competence(belief=_belief(state=state, skill_name=PICK_SKILL))
    assert outcomes[1][2] == search_state.true_atoms


@pytest.mark.parametrize("skill_name", [PICK_SKILL, OPEN_GRIPPER_SKILL])
def test_fixed_controller_data_advances_its_own_clock(*, skill_name: str) -> None:
    model = _domain_model()
    skill = _ground_skill(model=model, name=skill_name)
    state = _weighted_default_state()
    for _ in range(3):
        for success in [True, False] * 5:
            state = model.observe_outcome(
                state=state,
                ground_skill=skill,
                success=success,
                was_random_exploration=False,
            )
        assert state.pending_examples == {skill_name: 10}
        state = refit_belief_state(state=state)
        assert state.pending_examples == {}


def test_first_session_cannot_identify_learning_rate() -> None:
    model = _domain_model()
    pick = _ground_skill(model=model, name=PICK_SKILL)
    state = _weighted_default_state()
    for success in [True, False] * 50:
        state = model.observe_outcome(
            state=state,
            ground_skill=pick,
            success=success,
            was_random_exploration=False,
        )
    stationary_mass = sum(
        item.probability
        for item in _belief(state=state, skill_name=PICK_SKILL).hypotheses
        if item.hypothesis.learning_rate == 0
    )
    assert stationary_mass == pytest.approx(1.0 / 21.0)


def test_open_gripper_success_is_inferred_not_assumed() -> None:
    state = make_default_tossing3d_belief()
    model = _domain_model()
    open_gripper = _ground_skill(model=model, name=OPEN_GRIPPER_SKILL)
    closed_atoms = open_gripper.preconditions | frozenset(
        atom
        for atom in _ground_skill(model=model, name=PICK_SKILL).preconditions
        if atom.predicate.name != "HandEmpty"
    )
    search_state = make_tossing3d_search_state(state=state, true_atoms=closed_atoms)
    outcomes = model.outcomes(
        environment_state=search_state,
        state=state,
        action=_action(model=model, search_state=search_state, name=OPEN_GRIPPER_SKILL),
    )
    competence = mean_competence(belief=state.skill_beliefs[OPEN_GRIPPER_SKILL])
    assert [o[0] for o in outcomes] == pytest.approx([competence, 1 - competence])
    assert outcomes[1][2] == closed_atoms
    assert outcomes[0][2] == (closed_atoms - open_gripper.delete_effects) | open_gripper.add_effects
    for _ in range(100):
        state = model.observe_outcome(
            state=state,
            ground_skill=open_gripper,
            success=True,
            was_random_exploration=False,
        )
    open_gripper_belief = _belief(state=state, skill_name=OPEN_GRIPPER_SKILL)
    assert mean_competence(belief=open_gripper_belief) > 0.99
    projected = refit_skill_belief(belief=open_gripper_belief, training_examples=1)
    assert mean_competence(belief=projected) - mean_competence(belief=open_gripper_belief) < 0.01


def test_weighted_belief_refit_preserves_rate_weights_without_new_outcomes() -> None:
    prior = make_skill_belief_prior()
    state = Tossing3DBeliefState(
        skill_beliefs={TOSS_SKILL: prior}, pending_examples={TOSS_SKILL: 2}
    )
    posterior = refit_belief_state(state=state)
    assert mean_learning_rate(belief=posterior.skill_beliefs[TOSS_SKILL]) == pytest.approx(
        mean_learning_rate(belief=prior)
    )


def test_an_imagined_toss_success_leaves_the_cube_pickable_rather_than_forgetting_it() -> None:
    """The toss operator forgets `GraspClear` and `PickPlannable` (facts the physics
    decides, re-read from observation), but imagination used to drop such an atom --
    i.e. claim the landed cube is NOT pickable -- so after any imagined success only a
    reset could follow. In real practice `GraspClear` held after 233/430 toss
    successes. An ignored predicate the operator does not re-assert is left as it was;
    one it re-asserts (the cube's side here, both side atoms for a reset) is still
    replaced, not duplicated. `PickPlannable` is what the pick requires now, and it is
    carried as present while the cube is held for exactly this forecast."""
    from hitl_pmp.environments.tossing3d.predicates import (
        GRASP_CLEAR,
        PICK_PLANNABLE,
        PICKUP_UNBLOCKED,
    )
    from hitl_pmp.methods.belief_space.tossing3d_transition_model import apply_success_effects

    model = _domain_model(reset_cost=0.2)
    env = Tossing3DEnvironment(scene_bg=False)
    pick = next(g for g in model.ground_skills if g.skill.name == PICK_SKILL)
    toss = next(ground for ground in model.ground_skills if ground.skill.name == TOSS_SKILL)
    held = toss.preconditions | {
        GroundAtom(predicate=BIN_ON_ROBOT_SIDE, objects=(env.bin, env.barrier)),
        GroundAtom(predicate=GRASP_CLEAR, objects=(env.cube, env.bin)),
        GroundAtom(predicate=PICK_PLANNABLE, objects=(env.robot, env.cube)),
        GroundAtom(predicate=CUBE_ON_OPPOSITE_SIDE, objects=(env.cube, env.barrier)),
    }
    effects = {g: (g.add_effects, g.delete_effects, g.ignore_effects) for g in model.ground_skills}
    landed = apply_success_effects(true_atoms=held, ground_skill=toss, effects=effects)
    assert GroundAtom(predicate=GRASP_CLEAR, objects=(env.cube, env.bin)) in landed
    assert GroundAtom(predicate=PICK_PLANNABLE, objects=(env.robot, env.cube)) in landed
    assert GroundAtom(predicate=PICKUP_UNBLOCKED, objects=(env.cube,)) in landed
    assert {a for a in landed if a.predicate in {CUBE_ON_ROBOT_SIDE, CUBE_ON_OPPOSITE_SIDE}} == {
        GroundAtom(predicate=CUBE_ON_ROBOT_SIDE, objects=(env.cube, env.barrier))
    }
    actions = model.get_valid_actions(
        environment_state=make_tossing3d_search_state(
            state=make_default_tossing3d_belief(), true_atoms=landed
        )
    )
    assert pick in actions

    reset = _ground_skill(model=model, name=RESET_SAME_SIDE_SKILL)
    after_reset = apply_success_effects(
        true_atoms=landed | reset.preconditions, ground_skill=reset, effects=effects
    )
    for predicate in reset.ignore_effects:
        assert {a for a in after_reset if a.predicate == predicate} == {
            a for a in reset.add_effects if a.predicate == predicate
        }


def test_stopping_pays_the_stop_skills_price() -> None:
    # STOP is a skill with competence 1 and a one-step price: every stopping value,
    # hard budget or linear, is taken after paying it.
    linear = Tossing3DPracticeModel(linear_cost_lambda=0.01, stop_cost=2.0)
    assert linear.G(policy_value=0.8, summed_cost=5.0) == pytest.approx(0.8 - 0.01 * 7.0)
    hard = Tossing3DPracticeModel(stop_cost=1.0)
    assert hard.G(policy_value=2.5, summed_cost=19.5) == -float("inf")
    assert Tossing3DPracticeModel().stop_cost == 0.0


def test_search_cost_lookup_renders_each_ground_skill_once(
    *, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every search transition prices its action, and rendering the ground skill's
    pydantic repr for the key was a fifth of search time. The key stays that exact
    text -- `expected_execution_costs` is keyed by it -- rendered once per object.
    Per object, not per equal value: frozenset reprs follow hash order, so two equal
    ground skills built apart need not render alike, and each must keep its own."""
    model = _domain_model()
    pick = _ground_skill(model=model, name=PICK_SKILL)
    toss = _ground_skill(model=model, name=TOSS_SKILL)
    twin = pick.model_copy()
    state = Tossing3DBeliefState(
        skill_beliefs={}, expected_execution_costs={str(pick): 7.25, str(toss): 1.5}
    )
    assert GroundSkillText.of(ground_skill=pick) == str(pick)
    assert GroundSkillText.of(ground_skill=twin) == str(twin)
    for ground in (pick, toss, twin):
        estimated_action_cost(state=state, action=ground)

    def no_render(self: GroundSkill) -> str:  # noqa: PLR0917 -- replaces a dunder
        raise AssertionError("re-rendered a ground skill already keyed")

    monkeypatch.setattr(GroundSkill, "__str__", no_render)
    assert estimated_action_cost(state=state, action=pick) == 7.25
    assert estimated_action_cost(state=state, action=twin) == 7.25
    assert estimated_action_cost(state=state, action=toss) == 1.5


def test_an_action_with_no_forecast_and_no_cost_belief_is_refused() -> None:
    """No skill carries a price of its own: the practice-cost file prices every one,
    through the forecast, so a missing forecast is an error rather than a default."""
    toss = _ground_skill(model=_domain_model(), name=TOSS_SKILL)
    with pytest.raises(ValueError, match="no cost forecast"):
        estimated_action_cost(state=Tossing3DBeliefState(skill_beliefs={}), action=toss)


def test_bin_pouring_has_its_own_uncertain_transition_belief() -> None:
    model = _domain_model()
    state = make_default_tossing3d_belief(num_particles=32, seed=21)
    action = _ground_skill(model=model, name=POUR_BIN_SKILL)
    outcomes = _outcomes(model=model, state=state, name=POUR_BIN_SKILL)
    assert len(outcomes) == 2
    assert sum(probability for probability, _, _ in outcomes) == pytest.approx(1.0)
    assert all(0 < probability < 1 for probability, _, _ in outcomes)
    assert any(action.add_effects <= atoms for _, _, atoms in outcomes)
    assert all(
        next_state.skill_beliefs[TOSS_SKILL] == state.skill_beliefs[TOSS_SKILL]
        for _, next_state, _ in outcomes
    )
