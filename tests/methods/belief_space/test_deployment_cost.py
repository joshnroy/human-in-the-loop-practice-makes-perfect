"""Expected evaluation (deployment) cost in the stopping value, priced like practice."""

import numpy as np
import pytest

from hitl_pmp.methods.belief_space.competence_inference import InferenceConfig
from hitl_pmp.methods.belief_space.practice_domain import SWEEP_OFF_SHELF_DOMAIN, TOSSING3D_DOMAIN
from hitl_pmp.methods.belief_space.tossing3d_model import Tossing3DPracticeModel
from hitl_pmp.methods.belief_space.tossing3d_observation_model import (
    make_default_tossing3d_belief,
    refit_belief_state,
)

LAMBDA = 3e-4
PRICE = 0.01


def _belief(*, domain):
    return make_default_tossing3d_belief(
        domain=domain,
        model="local_trend",
        engine="grid",
        num_particles=32,
        inference_config=InferenceConfig(competence_bins=9, learning_rate_bins=4),
    )


@pytest.mark.parametrize("domain", [TOSSING3D_DOMAIN, SWEEP_OFF_SHELF_DOMAIN])
def test_the_default_is_zero_deployment_cost_and_changes_no_value(*, domain):
    assert domain.deployment_cost_lambda == 0.0
    assert domain.robot_step_price == 0.0
    belief = _belief(domain=domain)
    plain = Tossing3DPracticeModel(domain=domain, linear_cost_lambda=LAMBDA, stop_cost=PRICE)
    # No step price: the cost-weighted domain is never built.
    unpriced = Tossing3DPracticeModel(
        domain=domain, linear_cost_lambda=LAMBDA, stop_cost=PRICE, robot_step_price=0.0
    )
    for model in (plain, unpriced):
        assert model.J(belief_state=belief, summed_cost=1.0, num_samples=1) == plain.J(
            belief_state=belief, summed_cost=1.0, num_samples=1
        )
    assert domain.expected_deployment_cost(beliefs=belief.skill_beliefs) == 0.0


@pytest.mark.parametrize("domain", [TOSSING3D_DOMAIN, SWEEP_OFF_SHELF_DOMAIN])
def test_a_domain_that_does_not_model_deployment_cost_ignores_the_price(*, domain):
    belief = _belief(domain=domain)
    plain = Tossing3DPracticeModel(domain=domain, linear_cost_lambda=LAMBDA, stop_cost=PRICE)
    priced = plain.model_copy(update={"robot_step_price": PRICE})
    assert priced.J(belief_state=belief, summed_cost=2.0, num_samples=1) == plain.J(
        belief_state=belief, summed_cost=2.0, num_samples=1
    )
