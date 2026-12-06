"""Tossing3D method backed by situated belief-space expectimax."""

import logging
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import ConfigDict, Field, PrivateAttr

from hitl_pmp.core.log_timing import LogTiming
from hitl_pmp.core.method.types import (
    GroundSkill,
    ParameterSamplingDiagnostics,
    Policy,
    SamplerConsultation,
    Skill,
)
from hitl_pmp.core.practice_costs import PracticeAccounting
from hitl_pmp.core.problem.environment.types import State
from hitl_pmp.core.problem.tasks.types import GroundAtom, Task
from hitl_pmp.methods.practice_makes_perfect.ees_method import (
    STOP_SKILL,
    EesMethod,
)
from hitl_pmp.methods.practice_makes_perfect.wrapped_sampler import SamplerChoice
from hitl_pmp.planning.grounding import SkillGrounder
from hitl_pmp.results_writer.jsonl_log import JsonlLog

from .competence_inference import BayesianSkillBelief, InferenceConfig, smooth_history
from .decision_log_encoding import DecisionLogEncoding
from .determinized import DeterminizedAStarPlanner
from .expectimax import ExpectimaxPlanner
from .failure_effect_model import EmpiricalFailureEffects
from .planner import BeliefSpacePlanner
from .practice_domain import TOSSING3D_DOMAIN, PracticeDomain, PracticeDomainWithoutSkills
from .tossing3d_constants import (
    LEARNING_RATE_PROCESS_NOISE_STD,
    OPEN_GRIPPER_SKILL,
    PICK_SKILL,
    PICK_SKILLS,
    TOSS_SKILL,
)
from .tossing3d_model import Tossing3DPracticeModel
from .tossing3d_observation_model import (
    make_default_tossing3d_belief,
    mean_competence,
    mean_cost,
    mean_learning_rate,
    refit_belief_state,
)
from .tossing3d_transition_model import GroundSkillText, make_tossing3d_search_state
from .types.belief_state import Tossing3DBeliefState
from .types.competence_evidence import CompetenceEvidence
from .types.determinized import DeterminizedVariant, DrawScope
from .types.forced_start_reset import ForcedStartReset
from .types.histogram_cost_belief import HistogramCostBelief
from .types.particle_filter_belief import ParticleFilterBelief
from .types.protocol import BeliefSpaceModel
from .types.search_state import Tossing3DSearchState
from .types.search_trace import SearchTrace
from .types.stop_action import STOP_ACTION, StopAction
from .types.theta import Tossing3DTheta

logger = logging.getLogger(__name__)


def make_belief_space_planner(
    *,
    planner: (
        BeliefSpacePlanner[Tossing3DSearchState, Tossing3DBeliefState, Tossing3DTheta, GroundSkill]
        | None
    ),
    solver: Literal["expectimax", "determinized_astar"],
    max_iterations: int,
    seed: int,
    observation_probability_weight: float,
    log_full_search_tree: bool = False,
    value_bound_heuristic: bool = False,
    draw_scope: DrawScope = "node",
    variant: DeterminizedVariant = "algorithm3",
    num_rollouts: int | None = None,
) -> BeliefSpacePlanner[Tossing3DSearchState, Tossing3DBeliefState, Tossing3DTheta, GroundSkill]:
    """Return the injected planner or construct the configured planner once."""
    if planner is not None:
        return planner
    if (draw_scope != "node" or variant != "algorithm3") and solver != "determinized_astar":
        raise ValueError("draw scopes and variants are determinized_astar options")
    if solver == "expectimax":
        return ExpectimaxPlanner(
            use_model_j=True,
            observation_probability_weight=observation_probability_weight,
        )
    return DeterminizedAStarPlanner(
        max_iterations=max_iterations,
        seed=seed,
        observation_probability_weight=observation_probability_weight,
        log_full_search_tree=log_full_search_tree,
        value_bound_heuristic=value_bound_heuristic,
        draw_scope=draw_scope,
        variant=variant,
        num_rollouts=num_rollouts,
    )


class Tossing3DPomdpMethod(EesMethod):
    """EES learner/executor with situated belief-space practice decisions."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # None: the practice domain's `default_search_depth` (3 Tossing3D, 7 the shelf).
    pomdp_search_depth: int | None = Field(default=None, ge=0)
    pomdp_log_full_search_tree: bool = False
    pomdp_value_bound_heuristic: bool = False
    pomdp_solver: Literal["expectimax", "determinized_astar"] = "expectimax"
    pomdp_max_search_iterations: int = Field(default=100, ge=1)
    # determinized_astar only. A plan may run past the end of the practice session: it
    # is bounded by the practice budget that is left (steps, tries) and by
    # `pomdp_max_search_iterations`, not by the session's remaining actions. The search
    # models no session boundary, so a plan that crosses one is valued as if the
    # learning update at the boundary did not happen until the plan's end (J forecasts
    # one refit, from the plan's last belief), and its cost keeps accumulating where
    # the real session cost restarts at zero: exact under the linear cost objective,
    # which is additive, and not under the hard cost budget.
    pomdp_plan_beyond_session: bool = False
    # Off, the planner is never told the practice steps that are left, as before
    # 41ef31e6b: the Table I trees for Tossing and most of Pouring planned that way.
    pomdp_plan_within_step_budget: bool = True
    pomdp_observation_probability_weight: float = Field(default=0.1, ge=0.0, allow_inf_nan=False)
    pomdp_draw_scope: DrawScope = "node"
    pomdp_determinized_variant: DeterminizedVariant = "algorithm3"
    # Curtis variant only; None: every outcome (the many-rollout limit).
    pomdp_num_rollouts: int | None = Field(default=None, ge=1)
    pomdp_planner: (
        BeliefSpacePlanner[Tossing3DSearchState, Tossing3DBeliefState, Tossing3DTheta, GroundSkill]
        | None
    ) = Field(default=None, exclude=True, repr=False)
    pomdp_num_samples: int = Field(default=100, ge=1)
    pomdp_num_particles: int = Field(default=20000, ge=1)
    pomdp_competence_model: Literal["global_curve", "local_trend"] = "local_trend"
    pomdp_inference_engine: Literal["particle", "grid"] = "particle"
    pomdp_competence_evidence: CompetenceEvidence = CompetenceEvidence.NON_EPSILON
    # A try `pomdp_competence_evidence` keeps out of competence also leaves the
    # learning curve's training clock alone (Josh, 2026-11-25). Off: every try advances
    # the clock, as it always has.
    pomdp_clock_on_conditioned_only: bool = False
    pomdp_grid_competence_bins: int = Field(default=25, ge=3)
    pomdp_grid_learning_rate_bins: int = Field(default=16, ge=2)
    pomdp_competence_process_noise_std: float = Field(default=0.03, ge=0.0)
    pomdp_learning_rate_decay: float = Field(default=0.9, ge=0.0, le=1.0)
    pomdp_learning_rate_max: float = Field(default=0.15, gt=0.0, le=1.0)
    pomdp_learning_rate_process_noise_std: float = Field(
        default=LEARNING_RATE_PROCESS_NOISE_STD, ge=0.0
    )
    pomdp_learning_time_scale: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    pomdp_linear_cost_lambda: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    # The one prior cost of every skill not yet observed, human or robot, in robot
    # steps: the planner is never told what a human skill truly costs (Josh,
    # 2026-10-23). Priced at the current robot step price, so it stays "one step's
    # cost" if that price changes.
    skill_cost_prior_steps: float = Field(default=1, ge=0, allow_inf_nan=False)
    # How a skill's charged costs become its price: their running mean, from the
    # prior above until the first one, or the posterior mean of a flat-prior histogram
    # filter (HistogramCostBelief), 0 until the first one. The two agree once observed.
    pomdp_cost_estimator: Literal["running_mean", "histogram"] = "running_mean"
    # A fixed price per robot skill, in control steps, replacing the learned per-grounding
    # average and its prior (SkillStepCosts). Only the planner's price: the run is still
    # charged each execution's real steps.
    pomdp_skill_step_costs: dict[str, float] | None = None
    # Price every robot skill like the human's: the mean cost its executions were
    # actually charged, from the same prior until it has run -- for a domain whose
    # robot charge depends on the state, where steps times one price would charge every
    # skill alike (Two Routes' robot reset). Off: steps times the current step price.
    pomdp_learn_skill_costs: bool = False
    # Skill name -> its cost per execution, told rather than learned (a human skill's
    # too): the known-curves arm is given costs as well as competences.
    pomdp_known_skill_costs: tuple[tuple[str, float], ...] = ()
    goal_pursuit_horizon: int | None = 0
    # A `.jsonl.zst` path is written one zstd frame per record (see JsonlLog.append).
    decision_log: Path | None = None
    # What the belief-space model knows about this domain (see practice_domain.py).
    pomdp_domain: PracticeDomain = Field(default=TOSSING3D_DOMAIN, exclude=True)

    _pomdp_state: Tossing3DBeliefState = PrivateAttr()
    _pomdp_model: Tossing3DPracticeModel = PrivateAttr()
    _decision_index: int = PrivateAttr(default=0)
    _cycle_index: int = PrivateAttr(default=0)
    # Whether the last observed try conditioned competence (`observe_outcome`).
    _last_outcome_conditioned: bool = PrivateAttr(default=True)
    _practice_values: dict[str, float] = PrivateAttr(default_factory=dict)
    _belief_history: dict[str, list[BayesianSkillBelief]] = PrivateAttr(default_factory=dict)
    _execution_durations: dict[GroundSkill, list[int]] = PrivateAttr(default_factory=dict)
    _robot_execution_costs: dict[GroundSkill, list[float]] = PrivateAttr(default_factory=dict)
    # Observed charged cost of each human reset, by (skill, destination): the key it is
    # dispatched and charged by. A human charge is not steps times a step price, so its
    # cost itself is the observation.
    _human_execution_costs: dict[tuple[str, str | None], list[float]] = PrivateAttr(
        default_factory=dict
    )
    # One histogram filter per priced key, fed incrementally from the lists above.
    _cost_beliefs: dict[str, HistogramCostBelief] = PrivateAttr(default_factory=dict)
    _pending_reset: GroundSkill | None = PrivateAttr(default=None)
    # A full reset the always-ask wrapper forced, awaiting its completion.
    _pending_start_reset: bool = PrivateAttr(default=False)
    _pending_reset_before_atoms: frozenset[GroundAtom] = PrivateAttr(default=frozenset())
    _remaining_practice_actions: int | None = PrivateAttr(default=None)
    # The practice steps left in the whole run, and what one action is forecast to
    # take of them: the step count its planning price is made from.
    _remaining_practice_steps: int | None = PrivateAttr(default=None)
    _remaining_practice_episodes: int | None = PrivateAttr(default=None)
    _expected_execution_steps: dict[str, float] = PrivateAttr(default_factory=dict)
    _human_execution_steps: dict[tuple[str, str | None], list[int]] = PrivateAttr(
        default_factory=dict
    )
    _pending_consultation: tuple[str, SamplerConsultation] | None = PrivateAttr(default=None)

    def configure_practice_accounting(self, *, accounting: PracticeAccounting) -> None:
        super().configure_practice_accounting(accounting=accounting)
        self.pomdp_linear_cost_lambda = accounting.costs.objective_lambda
        self._pomdp_model = self._pomdp_model.model_copy(
            update={"linear_cost_lambda": self.pomdp_linear_cost_lambda}
        )
        self._refresh_execution_forecasts()

    def _human_resets(self) -> dict[tuple[str, str | None], GroundSkill]:
        """The provider's human resets by (skill, destination). The model grounds a
        human skill over every object tuple (SweepOffShelf3D's `reset_cubes` over all
        cube tuples, repeats included), but each is the same reset, dispatched and
        charged by its destination."""
        return {
            (
                human.skill.name,
                self.skill_provider.movables_reset_destination(ground_skill=human),
            ): (human)
            for human in self.skill_provider.human_cube_bin_reset_skills()
        }

    def _human_reset(
        self, *, ground: GroundSkill, resets: dict[tuple[str, str | None], GroundSkill]
    ) -> GroundSkill | None:
        """The provider's grounding of the human reset `ground` performs, or `None` for
        a robot skill."""
        if ground.skill.name not in {name for name, _ in resets}:
            return None
        destination = self.skill_provider.movables_reset_destination(ground_skill=ground)
        return resets.get((ground.skill.name, destination))

    def _human_reset_key(self, *, ground: GroundSkill) -> tuple[str, str | None]:
        return (
            ground.skill.name,
            self.skill_provider.movables_reset_destination(ground_skill=ground),
        )

    def _refresh_execution_forecasts(self) -> None:
        accounting = self._practice_accounting
        if accounting is None:
            return
        price = accounting.robot_charge().cost
        prior = self.skill_cost_prior_steps * price
        fixed = self.pomdp_skill_step_costs
        resets = self._human_resets()
        estimates = {}
        steps: dict[str, float] = {}
        missing = set()
        known = dict(self.pomdp_known_skill_costs)
        for ground in self._pomdp_model.ground_skills:
            if ground.skill.name in known:
                estimates[str(ground)] = known[ground.skill.name]
                taken = self._execution_durations.get(ground, [])
                steps[str(ground)] = (
                    sum(taken) / len(taken) if taken else self.skill_cost_prior_steps
                )
                continue
            if self._human_reset(ground=ground, resets=resets) is not None:
                key = self._human_reset_key(ground=ground)
                observed = self._human_execution_costs.get(key, [])
                estimates[str(ground)] = self._cost_estimate(
                    key=str(ground), costs=observed, prior=prior
                )
                taken = self._human_execution_steps.get(key, [])
                steps[str(ground)] = (
                    sum(taken) / len(taken) if taken else self.skill_cost_prior_steps
                )
                continue
            durations = self.observed_durations(
                ground=ground,
                durations=self._execution_durations,
                pooled=self.pomdp_domain.merge_interchangeable_outcomes,
            )
            if self.pomdp_learn_skill_costs:
                charged = self._robot_execution_costs.get(ground, [])
                estimates[str(ground)] = self._cost_estimate(
                    key=str(ground), costs=charged, prior=prior
                )
                steps[str(ground)] = (
                    sum(durations) / len(durations) if durations else self.skill_cost_prior_steps
                )
            elif fixed is not None:
                duration = fixed.get(ground.skill.name, math.nan)
                if math.isnan(duration):
                    missing.add(ground.skill.name)
                estimates[str(ground)] = duration * price
                steps[str(ground)] = duration
            elif self.pomdp_cost_estimator == "histogram":
                estimates[str(ground)] = self._cost_estimate(
                    key=str(ground), costs=[steps * price for steps in durations], prior=prior
                )
                steps[str(ground)] = (
                    sum(durations) / len(durations) if durations else self.skill_cost_prior_steps
                )
            elif durations:
                estimates[str(ground)] = sum(durations) / len(durations) * price
                steps[str(ground)] = sum(durations) / len(durations)
            else:
                estimates[str(ground)] = prior
                steps[str(ground)] = self.skill_cost_prior_steps
        self._expected_execution_steps = steps
        if missing:
            raise ValueError(f"pomdp_skill_step_costs prices no step count for {sorted(missing)}")
        self._pomdp_state = self._pomdp_state.model_copy(
            update={"expected_execution_costs": estimates}
        )
        if self._pomdp_model.stop_cost != price or self._pomdp_model.robot_step_price != price:
            self._pomdp_model = self._pomdp_model.model_copy(
                update={"stop_cost": price, "robot_step_price": price}
            )

    def _cost_estimate(self, *, key: str, costs: list[float], prior: float) -> float:
        if self.pomdp_cost_estimator == "running_mean":
            return sum(costs) / len(costs) if costs else prior
        belief = self._cost_beliefs.get(key)
        if belief is None or belief.observations > len(costs):
            belief = HistogramCostBelief.flat()
        for cost in costs[belief.observations :]:
            belief = belief.condition(observed_cost=cost)
        self._cost_beliefs[key] = belief
        return belief.price()

    @staticmethod
    def observed_durations(
        *, ground: GroundSkill, durations: dict[GroundSkill, list[int]], pooled: bool
    ) -> list[int]:
        """The step counts a grounding's forecast averages: its own, or, pooled, every
        grounding's of the same skill. Pooling makes interchangeable objects cost the
        same, so merging their outcomes is exact; over 12 kitchen runs the refill
        skills' steps did not differ by dumpling (Friedman p = 0.78 picking from the
        skillet, 0.47 dropping into the jug)."""
        if not pooled:
            return durations.get(ground, [])
        return [
            steps
            for other, observed in durations.items()
            if other.skill.name == ground.skill.name
            for steps in observed
        ]

    def observe_execution_cost(self, *, cost: float, steps: int, complete: bool) -> None:
        if self._practice_accounting is None:
            return
        ground = self._execution_ground_skill
        # A forced full reset's steps are the human's, not the last robot skill's; after
        # a STOP-only first session no robot skill has been dispatched at all.
        assert ground is not None or self._pending_start_reset, "execution without dispatch"
        if complete and not self._pending_start_reset and ground is not None:
            if self._human_reset(ground=ground, resets=self._human_resets()) is None:
                self._execution_durations.setdefault(ground, []).append(steps)
                self._robot_execution_costs.setdefault(ground, []).append(cost)
            else:
                self._human_execution_costs.setdefault(
                    self._human_reset_key(ground=ground), []
                ).append(cost)
                self._human_execution_steps.setdefault(
                    self._human_reset_key(ground=ground), []
                ).append(steps)
        # A forced reset is charged by the host but never enters the session cost the
        # planner scores, which would otherwise move its values with the reset's price.
        if not self._pending_start_reset:
            self._pomdp_state = self._pomdp_state.model_copy(
                update={"accumulated_cost": self._pomdp_state.accumulated_cost + cost}
            )
        self._refresh_execution_forecasts()
        self.record_diagnostic(
            event="execution_cost",
            skill=DecisionLogEncoding.text(value=ground),
            cost=cost,
            steps=steps,
            complete=complete,
            summed_cost=self._pomdp_state.accumulated_cost,
        )

    def practice_action_values(self) -> dict[str, float]:
        """Values from the last real decision, never an extra search for rendering."""
        return dict(self._practice_values)

    def practice_skill_competences(self) -> dict[str, float]:
        return {
            skill_name + " (belief mean)": mean_competence(belief=belief)
            for skill_name, belief in self._pomdp_state.skill_beliefs.items()
        }

    def practice_skill_learning_rates(self) -> dict[str, float]:
        return {
            skill_name + " (belief mean)": mean_learning_rate(belief=belief)
            for skill_name, belief in self._pomdp_state.skill_beliefs.items()
        }

    def practice_skill_costs(self) -> dict[str, float]:
        if self._practice_accounting is not None:
            return {
                name + " (execution forecast)": cost
                for name, cost in self._pomdp_state.expected_execution_costs.items()
            }
        return {
            skill_name + " (belief mean)": mean_cost(belief=belief)
            for skill_name, belief in self._pomdp_state.skill_beliefs.items()
            if isinstance(belief, (ParticleFilterBelief, BayesianSkillBelief))
        }

    def practice_skill_improvement_potentials(self) -> dict[str, float]:
        """Expected advantage of each applicable skill over stopping now."""
        stop_value = self._practice_values.get("STOP")
        if stop_value is None:
            return {}
        return {
            name: value - stop_value
            for name, value in self._practice_values.items()
            if name != "STOP"
        }

    def belief_diagnostics(self) -> dict[str, dict[str, object]]:
        return {
            skill_name: belief.diagnostics()
            for skill_name, belief in self._pomdp_state.skill_beliefs.items()
        }

    def record_diagnostic(self, *, event: str, **fields: Any) -> None:
        if self.decision_log is None:
            return
        self.decision_log.parent.mkdir(parents=True, exist_ok=True)
        # The forecasts are keyed by `str(ground_skill)`, which lists frozensets in hash
        # order; the log renders those keys the same way in every process.
        if isinstance(fields.get("estimated_costs"), dict):
            fields["estimated_costs"] = DecisionLogEncoding.ground_skill_keys(
                costs=fields["estimated_costs"], ground_skills=self._pomdp_model.ground_skills
            )
        belief = fields.get("belief")
        if isinstance(belief, dict) and isinstance(belief.get("expected_execution_costs"), dict):
            fields["belief"] = {
                **belief,
                "expected_execution_costs": DecisionLogEncoding.ground_skill_keys(
                    costs=belief["expected_execution_costs"],
                    ground_skills=self._pomdp_model.ground_skills,
                ),
            }
        record = {
            "event": event,
            "seed": self.seed,
            "cycle": self._cycle_index,
            "decision": self._decision_index,
            **fields,
        }
        JsonlLog.append(path=self.decision_log, line=LogTiming.encode(record=record))

    def human_skills(self) -> tuple[Skill, ...]:
        """Offer every provider-owned reset mechanism to belief-space planning.

        Empty when the provider offers none (`--no-human-reset`): the robot then has no
        way out of a stuck scene, which is what that baseline measures. Empty, too, under
        the always-ask wrapper, whose forced full reset is then the only human reset."""
        if self.always_ask_reset is not None:
            return ()
        resets = self.skill_provider.movables_reset_skills()
        return tuple(dict.fromkeys(reset.skill for reset in resets))

    def model_post_init(self, __context: object) -> None:
        super().model_post_init(__context)
        # Unavailable human and optional robot skills carry no practice belief.
        # Required skills remain declared so the completeness check can catch a
        # misconfigured provider. Preserve seed slots across these ablations.
        self.pomdp_domain = PracticeDomainWithoutSkills.keep_offered(
            domain=self.pomdp_domain,
            offered=frozenset(skill.name for skill in (*self.skills(), *self.human_skills())),
        )
        self._pomdp_state = make_default_tossing3d_belief(
            num_particles=self.pomdp_num_particles,
            seed=self.seed,
            model=self.pomdp_competence_model,
            engine=self.pomdp_inference_engine,
            inference_config=InferenceConfig(
                competence_bins=self.pomdp_grid_competence_bins,
                learning_rate_bins=self.pomdp_grid_learning_rate_bins,
                sigma_competence=self.pomdp_competence_process_noise_std,
                sigma_eta=self.pomdp_learning_rate_process_noise_std,
                learning_rate_decay=self.pomdp_learning_rate_decay,
                eta_max=self.pomdp_learning_rate_max,
            ).scaled_learning_time(
                model=self.pomdp_competence_model, time_scale=self.pomdp_learning_time_scale
            ),
            additional_skill_names=tuple(skill.name for skill in self.human_skills()),
            domain=self.pomdp_domain,
        )
        robot_skills = self.skills()
        human_skills = self.human_skills()
        practice_skills = (*robot_skills, *human_skills)
        ground_skills = SkillGrounder.applicable_ground_skills(
            skills=practice_skills,
            objects=self.objects(),
            true_atoms=SkillGrounder.all_possible_ground_atoms(
                objects=self.objects(), predicates=self.predicates()
            ),
        )
        self.pomdp_planner = make_belief_space_planner(
            planner=self.pomdp_planner,
            solver=self.pomdp_solver,
            max_iterations=self.pomdp_max_search_iterations,
            seed=self.seed,
            observation_probability_weight=self.pomdp_observation_probability_weight,
            log_full_search_tree=self.pomdp_log_full_search_tree,
            value_bound_heuristic=self.pomdp_value_bound_heuristic,
            draw_scope=self.pomdp_draw_scope,
            variant=self.pomdp_determinized_variant,
            num_rollouts=self.pomdp_num_rollouts,
        )
        # Exact reductions of the expectimax tree only: determinized A* samples paths
        # over the action list, so dropping equivalent actions would change what it
        # samples rather than only how fast it runs.
        reduce_search = self.pomdp_domain.reduce_expectimax_search and isinstance(
            self.pomdp_planner, ExpectimaxPlanner
        )
        self._pomdp_model = Tossing3DPracticeModel(
            seed=self.seed,
            domain=self.pomdp_domain,
            exploration_epsilon=self.exploration_epsilon,
            competence_evidence=self.pomdp_competence_evidence,
            clock_on_conditioned_only=self.pomdp_clock_on_conditioned_only,
            ground_skills=tuple(ground_skills),
            linear_cost_lambda=self.pomdp_linear_cost_lambda,
            object_symmetry=reduce_search,
            merge_beliefs_by_counts=reduce_search,
            merge_interchangeable_outcomes=self.pomdp_domain.merge_interchangeable_outcomes,
        )
        available = {ground_skill.skill.name for ground_skill in ground_skills}
        if self.pomdp_domain == TOSSING3D_DOMAIN:
            missing = {TOSS_SKILL, OPEN_GRIPPER_SKILL} - available
            if not (available & PICK_SKILLS):
                missing.add(PICK_SKILL)
        else:
            # A belief two operators share (ReturnCubeToShelf's FromBox and FromFloor)
            # is reached through either; compare beliefs, not skill names.
            reachable = {self.pomdp_domain.belief_name(skill_name=name) for name in available}
            missing = {name for name, _ in self.pomdp_domain.belief_sources} - reachable
        assert not missing, (
            "the configured practice domain's skills are missing: "
            f"{sorted(missing)} from {sorted(available)}"
        )

    @property
    def search_depth(self) -> int:
        if self.pomdp_search_depth is None:
            return self.pomdp_domain.default_search_depth
        return self.pomdp_search_depth

    @property
    def pomdp_state(self) -> Tossing3DBeliefState:
        return self._pomdp_state

    def get_practice_policy(self, *, task: Task) -> Policy:
        """Start a practice session without resetting the learned skill state."""
        self._remaining_practice_actions = None
        self._remaining_practice_steps = None
        self._remaining_practice_episodes = None
        # G scores the current session, so its accumulated cost starts at zero.
        previous_session_cost = self._pomdp_state.accumulated_cost
        self._pomdp_state = self._pomdp_state.model_copy(update={"accumulated_cost": 0.0})
        self._practice_values.clear()
        if self.always_ask_reset is not None and self._pomdp_model.forced_start_reset is None:
            self.model_forced_start_reset(start_atoms=self.abstract_state(state=task.initial_state))
        self.record_diagnostic(
            event="session_start",
            previous_session_cost=previous_session_cost,
            summed_cost=0.0,
            estimated_costs=self.practice_skill_costs(),
        )
        return super().get_practice_policy(task=task)

    def model_forced_start_reset(self, *, start_atoms: frozenset[GroundAtom]) -> None:
        """Make the planner reset-aware (Josh, 2026-10-19): under the always-ask
        wrapper the search model follows every skill with continuous parameters (only the
        wrapper's trigger skills, when it names some) by the forced reset to
        `start_atoms`, free in the plan cost (Josh, 2026-12-01). Read once, from the
        first practice session's scene: every sampled start abstracts to the same atoms,
        and a reset that lands elsewhere is reported, not adopted."""
        assert self.always_ask_reset is not None
        reset = ForcedStartReset(
            start_atoms=start_atoms,
            trigger_skills=self.always_ask_reset.trigger_skills,
            failure_trigger_skills=self.always_ask_reset.failure_trigger_skills,
        )
        self._pomdp_model = self._pomdp_model.model_copy(update={"forced_start_reset": reset})
        self.record_diagnostic(
            event="forced_reset_model",
            start_atoms=DecisionLogEncoding.atoms(atoms=start_atoms),
            cost=0.0,
        )

    def goal_failure_enters_random_mode(self) -> bool:
        """Never: a failed goal plan falls through to this planner's own practice
        choice, whatever --reproduce-predicators-random-when-stranded says."""
        return False

    def clear_starved_parameter_pools(self) -> None:
        """Mirror the base registry's clearing in the search model's action mask, so a
        new session or a movables reset leaves the planner unmasked too."""
        super().clear_starved_parameter_pools()
        self._pomdp_model = self._pomdp_model.model_copy(update={"starved_pools": ()})

    def record_starved_parameter_pool(
        self, *, ground_skill: GroundSkill, true_atoms: frozenset[GroundAtom]
    ) -> None:
        """Also mask the pair in the belief-space search model: the base registry
        filters *selected* candidates, but this planner deterministically re-derives
        its single choice, so deselection has to reach the search's own action
        enumeration for it to genuinely choose again."""
        super().record_starved_parameter_pool(ground_skill=ground_skill, true_atoms=true_atoms)
        pair = (true_atoms, ground_skill)
        if pair not in self._pomdp_model.starved_pools:
            self._pomdp_model = self._pomdp_model.model_copy(
                update={"starved_pools": (*self._pomdp_model.starved_pools, pair)}
            )

    def observe_practice_action_budget(
        self,
        *,
        remaining_actions: int,
        remaining_steps: int | None = None,
        remaining_episodes: int | None = None,
    ) -> None:
        assert remaining_actions >= 0, "remaining_actions must be non-negative"
        assert remaining_steps is None or remaining_steps >= 0, (
            "remaining_steps must be non-negative"
        )
        assert remaining_episodes is None or remaining_episodes >= 0, (
            "remaining_episodes must be non-negative"
        )
        self._remaining_practice_actions = remaining_actions
        self._remaining_practice_steps = (
            remaining_steps if self.pomdp_plan_within_step_budget else None
        )
        self._remaining_practice_episodes = remaining_episodes

    def action_episodes(self, *, ground_skill: GroundSkill) -> float:
        """What one planned action takes from an episode budget: 1 for a try
        (`EesMethod.counts_as_try`), 0 for anything else (setup skills, a person's
        reset). The practice loop counts by the same rule (`practice_episode_dispatched`)."""
        return (
            1.0
            if EesMethod.counts_as_try(
                ground_skill=ground_skill, try_skills=self.practice_try_skills
            )
            else 0.0
        )

    def forecast_action_steps(self, *, ground_skill: GroundSkill) -> float:
        """The control steps the planner expects one try of `ground_skill` to take: the
        count its planning price is made from (a fixed table, the mean of its observed
        runs, or the prior step count until it has run), and for a human skill the mean
        steps its observed asks were charged. The always-ask wrapper's forced reset is
        not counted."""
        key = GroundSkillText.of(ground_skill=ground_skill)
        if key not in self._expected_execution_steps:
            raise ValueError(
                f"no step forecast for {ground_skill.skill.name}: a practice step budget "
                "needs practice accounting configured before planning"
            )
        return self._expected_execution_steps[key]

    def record_practice_attempt(
        self, *, skill_name: str, success: bool, consultation: SamplerConsultation
    ) -> None:
        """Remember the consultation of the outcome `observe_outcome` receives next.

        `_EesEpisode.observe_pending` calls this immediately before
        `observe_outcome`, which deliberately does not carry the consultation."""
        super().record_practice_attempt(
            skill_name=skill_name, success=success, consultation=consultation
        )
        self._pending_consultation = (skill_name, consultation)

    def observe_outcome(
        self,
        *,
        ground_skill: GroundSkill,
        success: bool,
        was_random_exploration: bool = False,
        was_uninformative: bool = False,
    ) -> None:
        admitted = not self.excluded_before_first_success(
            ground_skill=ground_skill, success=success
        )
        super().observe_outcome(
            ground_skill=ground_skill,
            success=success,
            was_random_exploration=was_random_exploration,
            was_uninformative=was_uninformative,
        )
        pending, self._pending_consultation = self._pending_consultation, None
        consultation = None
        if pending is not None:
            skill_name, consultation = pending
            assert skill_name == ground_skill.skill.name, (skill_name, ground_skill.skill.name)
            assert (consultation is SamplerConsultation.EPSILON_RANDOM) == was_random_exploration
        sampler = self._samplers.get(ground_skill.skill.name)
        sampler_has_success = sampler is not None and sampler.fitted_with_success
        conditioned = (
            not was_random_exploration
            if consultation is None
            else admitted
            and self.pomdp_competence_evidence.admits(
                consultation=consultation, sampler_has_success=sampler_has_success
            )
        )
        # Read by `observe_sampler_outcome`, which the episode calls next for this try.
        self._last_outcome_conditioned = conditioned
        self._pomdp_state = self._pomdp_model.observe_outcome(
            state=self._pomdp_state,
            ground_skill=ground_skill,
            success=success,
            was_random_exploration=was_random_exploration,
            observed_cost=None,
            consultation=consultation,
            admitted=admitted,
            sampler_has_success=sampler_has_success,
        )
        self.record_diagnostic(
            event="outcome",
            skill=ground_skill.skill.name,
            success=success,
            random_exploration=was_random_exploration,
            consultation=None if consultation is None else consultation.value,
            competence_evidence=self.pomdp_competence_evidence.value,
            competence_conditioned=conditioned,
            belief=self._pomdp_state.model_dump(mode="json"),
            beliefs=self.belief_diagnostics(),
            estimated_costs=self.practice_skill_costs(),
        )

    def record_parameter_sampling(
        self,
        *,
        ground_skill: GroundSkill,
        explore: bool,
        diagnostics: ParameterSamplingDiagnostics,
        choice: SamplerChoice | None = None,
    ) -> None:
        super().record_parameter_sampling(
            ground_skill=ground_skill, explore=explore, diagnostics=diagnostics, choice=choice
        )
        self.record_diagnostic(
            event="parameter_sampling",
            skill=ground_skill.skill.name,
            explore=explore,
            **diagnostics.model_dump(mode="json"),
            was_random=None if choice is None else choice.was_random,
            was_informed=None if choice is None else choice.was_informed,
            chosen_score=None if choice is None else choice.score,
        )

    def record_action_cost(self, *, ground_skill: GroundSkill) -> None:
        """Charge each attempted action immediately, including a final-step reset."""
        super().record_action_cost(ground_skill=ground_skill)
        if self.skill_provider.is_movables_reset_skill(ground_skill=ground_skill):
            # Its success is inferred, so remember what it was asked to change.
            self._pending_reset = ground_skill
            self._pending_reset_before_atoms = self.abstract_state(
                state=self.env.get_current_state()
            )
        # No cost table: the decision event just before carries it, and repeating it
        # here doubled the decision log. Nothing is charged at dispatch: the host
        # charges the action once it has run (`observe_execution_cost`).
        self.record_diagnostic(
            event="dispatch",
            skill=ground_skill.skill.name,
            cost=0.0,
            summed_cost=self._pomdp_state.accumulated_cost,
        )

    def record_forced_reset(self, *, reason: str, cost: float, consecutive_stranded: int) -> None:
        """The always-ask wrapper overrode this step's decision with a full reset:
        remember to expect its completion and log it apart from the planner's own
        choices. The host charges it; the session cost the planner scores does not."""
        del cost
        self._pending_start_reset = True
        self.record_diagnostic(
            event="forced_reset",
            reason=reason,
            cost=0.0,
            consecutive_stranded=consecutive_stranded,
            summed_cost=self._pomdp_state.accumulated_cost,
        )

    def observe_symbolic_transition(
        self,
        *,
        ground_skill: GroundSkill,
        before_atoms: frozenset[GroundAtom],
        after_atoms: frozenset[GroundAtom],
        success: bool,
        was_random_exploration: bool,
    ) -> None:
        if success or ground_skill.skill.name not in self.pomdp_domain.failure_effect_skills:
            return
        counts = EmpiricalFailureEffects.observe(
            counts=self._pomdp_model.failure_effect_counts,
            ground_skill=ground_skill,
            before_atoms=before_atoms,
            after_atoms=after_atoms,
            was_random_exploration=was_random_exploration,
        )
        self._pomdp_model = self._pomdp_model.model_copy(update={"failure_effect_counts": counts})
        self.record_diagnostic(
            event="failure_transition",
            skill=ground_skill.skill.name,
            objects=[obj.name for obj in ground_skill.objects],
            before_atoms=DecisionLogEncoding.atoms(atoms=before_atoms),
            after_atoms=DecisionLogEncoding.atoms(atoms=after_atoms),
            was_random_exploration=was_random_exploration,
            add_effects=DecisionLogEncoding.atoms(atoms=after_atoms - before_atoms),
            delete_effects=DecisionLogEncoding.atoms(atoms=before_atoms - after_atoms),
            failure_effect_counts=EmpiricalFailureEffects.diagnostics(counts=counts),
        )

    def observe_help_granted(self, *, state: State) -> None:
        """Condition one completed reset on its joint success and cost observation.

        Every reset is judged like any robot skill -- did its promised effects come
        true -- including the ones the domain calls deterministic: that label is about
        how search forecasts them, and a human who does not deliver what the operator
        promises is exactly what the reset belief must be able to learn."""
        super().observe_help_granted(state=state)
        if self._pending_start_reset:
            # The wrapper's full reset is not a skill this planner models or chose, so
            # there is no belief to condition; the next decision reads the new scene.
            self._pending_start_reset = False
            self.record_diagnostic(event="forced_reset_complete")
            modelled = self._pomdp_model.forced_start_reset
            if modelled is not None:
                observed = self.abstract_state(state=state)
                if observed != modelled.start_atoms:
                    logger.warning(
                        "forced reset landed in a symbolic state the model does not expect"
                    )
                    self.record_diagnostic(
                        event="forced_reset_start_mismatch",
                        observed=DecisionLogEncoding.atoms(atoms=observed),
                        modelled=DecisionLogEncoding.atoms(atoms=modelled.start_atoms),
                    )
            return
        reset = self._pending_reset
        assert reset is not None, "human reset completion observed without a dispatched reset"
        before = self._pending_reset_before_atoms
        after = self.abstract_state(state=state)
        missing = reset.expected_add_effects(before_atoms=before) - after
        success = not missing
        self.observe_symbolic_transition(
            ground_skill=reset,
            before_atoms=before,
            after_atoms=after,
            success=success,
            was_random_exploration=False,
        )
        self._pomdp_state = self._pomdp_model.observe_outcome(
            state=self._pomdp_state,
            ground_skill=reset,
            success=success,
            was_random_exploration=False,
            observed_cost=None,
        )
        self._pending_reset = None
        self.record_diagnostic(
            event="outcome",
            skill=reset.skill.name,
            success=success,
            missing_effects=DecisionLogEncoding.atoms(atoms=missing),
            random_exploration=False,
            belief=self._pomdp_state.model_dump(mode="json"),
            beliefs=self.belief_diagnostics(),
            estimated_costs=self.practice_skill_costs(),
        )

    def observe_sampler_outcome(
        self, *, skill_name: str, param_dim: int, sampler_input: list[float], success: bool
    ) -> None:
        super().observe_sampler_outcome(
            skill_name=skill_name,
            param_dim=param_dim,
            sampler_input=sampler_input,
            success=success,
        )
        self._pomdp_state = self._pomdp_model.observe_training_example(
            state=self._pomdp_state,
            skill_name=skill_name,
            success=success,
            advance_clock=not self.pomdp_clock_on_conditioned_only
            or self._last_outcome_conditioned,
        )

    def end_cycle(self) -> None:
        """Advance inferred learning curves at the session boundary.

        Every attempt that entered the sampler's training data advances the
        training clock, one-class fits included. Fixed controllers have no
        training examples, so theirs is the zero-example step.
        """
        # Flush the in-flight EES action against the pre-reset state before refitting.
        self.observe_environment_reset(state=self.env.get_current_state())
        super().end_cycle()
        training_examples = dict(self._pomdp_state.pending_examples)
        for skill_name, belief in self._pomdp_state.skill_beliefs.items():
            if isinstance(belief, BayesianSkillBelief):
                self._belief_history.setdefault(skill_name, []).append(belief)
        if self.decision_log is not None:
            histories = {
                skill_name: [
                    cycle.model_dump(mode="json") for cycle in smooth_history(history=history)
                ]
                for skill_name, history in self._belief_history.items()
            }
            self.record_diagnostic(
                event="smoothing",
                competence_model=self.pomdp_competence_model,
                inference_engine=self.pomdp_inference_engine,
                history=histories,
                use="retrospective_diagnostics_only",
            )
        self._pomdp_state = refit_belief_state(
            state=self._pomdp_state,
            learning_rate_process_noise_std=self.pomdp_learning_rate_process_noise_std,
            advance_cycle=True,
        )
        self.record_diagnostic(
            event="refit",
            belief=self._pomdp_state.model_dump(mode="json"),
            beliefs=self.belief_diagnostics(),
            estimated_costs=self.practice_skill_costs(),
            training_examples=training_examples,
            learning_rate_evidence="success_failure_only",
            competence_model=self.pomdp_competence_model,
            inference_engine=self.pomdp_inference_engine,
        )
        self._cycle_index += 1

    def uncounted_skills(self) -> frozenset[str]:
        """Under `pomdp_clock_on_conditioned_only`, the skills with continuous
        parameters, and no sampler of the domain's own, whose next greedy pick
        `pomdp_competence_evidence` would keep out: taken as informed from a trained
        fit and uninformative otherwise, as `greedy_draw_admitted` takes it."""
        if not self.pomdp_clock_on_conditioned_only:
            return frozenset()
        uncounted = set()
        for ground_skill in self._pomdp_model.ground_skills:
            name = ground_skill.skill.name
            if ground_skill.skill.param_dim == 0 or name in self.pomdp_domain.sampler_skills:
                continue
            curve = self.curve_controlled_sampler
            if curve is not None and curve.controls(name=name):
                # The oracle's next pick is informed and counts, whatever the fit.
                continue
            if (
                self.pomdp_domain.belief_name(skill_name=name)
                not in self._pomdp_state.skill_beliefs
            ):
                continue
            sampler = self._samplers.get(name)
            if not self.pomdp_competence_evidence.admits(
                consultation=(
                    SamplerConsultation.INFORMED
                    if sampler is not None and sampler.fitted_mixed_classes
                    else SamplerConsultation.UNINFORMATIVE
                ),
                sampler_has_success=sampler is not None and sampler.fitted_with_success,
            ):
                uncounted.add(name)
        return frozenset(uncounted)

    def select_skill_to_practice(self, *, true_atoms: frozenset[GroundAtom]) -> list[GroundSkill]:
        self._refresh_execution_forecasts()
        if self.pomdp_clock_on_conditioned_only:
            # The forecast's start: which skills' next pick the robot would not count.
            self._pomdp_state = self._pomdp_state.model_copy(
                update={"uncounted_skills": self.uncounted_skills()}
            )
        self._decision_index += 1
        trace = SearchTrace()
        model: BeliefSpaceModel[
            Tossing3DSearchState,
            Tossing3DBeliefState,
            Tossing3DTheta,
            GroundSkill,
        ] = self._pomdp_model
        planner = self.pomdp_planner
        assert planner is not None
        horizon = None
        if not isinstance(planner, DeterminizedAStarPlanner):
            horizon = self.search_depth
            if self._remaining_practice_actions is not None and not self.pomdp_plan_beyond_session:
                horizon = min(horizon, self._remaining_practice_actions)
        search_started_at = time.perf_counter()
        try:
            search_state = make_tossing3d_search_state(
                state=self._pomdp_state, true_atoms=true_atoms
            )
            if isinstance(planner, DeterminizedAStarPlanner):
                # Bounded by iterations and the session's remaining actions, never a depth.
                value, action = planner.solve(
                    environment_state=search_state,
                    belief_state=self._pomdp_state,
                    summed_cost=self._pomdp_state.accumulated_cost,
                    model=model,
                    trace=trace,
                    num_samples=self.pomdp_num_samples,
                    remaining_actions=(
                        None if self.pomdp_plan_beyond_session else self._remaining_practice_actions
                    ),
                    remaining_steps=self._remaining_practice_steps,
                    action_steps=(
                        None
                        if self._remaining_practice_steps is None
                        else lambda action: self.forecast_action_steps(ground_skill=action)
                    ),
                    remaining_episodes=self._remaining_practice_episodes,
                    action_episodes=(
                        None
                        if self._remaining_practice_episodes is None
                        else lambda action: self.action_episodes(ground_skill=action)
                    ),
                )
            else:
                assert horizon is not None
                value, action = planner.solve(
                    environment_state=search_state,
                    belief_state=self._pomdp_state,
                    summed_cost=self._pomdp_state.accumulated_cost,
                    horizon=horizon,
                    model=model,
                    trace=trace,
                    num_samples=self.pomdp_num_samples,
                    **(
                        {}
                        if self._remaining_practice_episodes is None
                        or not isinstance(planner, ExpectimaxPlanner)
                        else {
                            "remaining_episodes": self._remaining_practice_episodes,
                            "action_episodes": lambda action: self.action_episodes(
                                ground_skill=action
                            ),
                        }
                    ),
                )
        finally:
            trace.close()
        search_duration_seconds = time.perf_counter() - search_started_at
        self._practice_values = {}
        action_value_events = [
            event
            for event in trace.events
            if event["node"] == 0 and event["event"] == "action_value"
        ]
        action_name_counts = Counter(
            event["action"]["skill"]["name"] for event in action_value_events
        )
        for event in trace.events:
            if event["node"] == 0 and event["event"] == "stop_value":
                self._practice_values["STOP"] = event["value"]
            elif event["node"] == 0 and event["event"] == "action_value":
                skill_name = event["action"]["skill"]["name"]
                key = skill_name
                if action_name_counts[skill_name] > 1:
                    objects = ", ".join(obj["name"] for obj in event["action"]["objects"])
                    key = f"{skill_name}({objects})"
                self._practice_values[key] = event["value"]
        self.record_diagnostic(
            event="decision",
            competences=self.practice_skill_competences(),
            learning_rates=self.practice_skill_learning_rates(),
            estimated_costs=self.practice_skill_costs(),
            improvement_potentials=self.practice_skill_improvement_potentials(),
            summed_cost=self._pomdp_state.accumulated_cost,
            search_duration_seconds=search_duration_seconds,
            num_samples=self.pomdp_num_samples,
            atoms=DecisionLogEncoding.atoms(atoms=true_atoms),
            action="STOP" if action == STOP_ACTION else DecisionLogEncoding.value(value=action),
            value=value,
            horizon=horizon,
            remaining_practice_actions=self._remaining_practice_actions,
            remaining_practice_steps=self._remaining_practice_steps,
            # Only a run with an episode budget says so: every other log is unchanged.
            **(
                {}
                if self._remaining_practice_episodes is None
                else {"remaining_practice_episodes": self._remaining_practice_episodes}
            ),
            **({"plan_beyond_session": True} if self.pomdp_plan_beyond_session else {}),
            solver=planner.name,
            max_search_iterations=(
                planner.max_iterations if isinstance(planner, DeterminizedAStarPlanner) else None
            ),
            observation_probability_weight=(
                planner.observation_probability_weight
                if isinstance(planner, (DeterminizedAStarPlanner, ExpectimaxPlanner))
                else None
            ),
            model=self._pomdp_model.model_dump(mode="json"),
            failure_effect_counts=EmpiricalFailureEffects.diagnostics(
                counts=self._pomdp_model.failure_effect_counts
            ),
            search=trace.events,
        )
        if isinstance(action, StopAction):
            assert action == STOP_ACTION
            return [STOP_SKILL]

        self.record_practice_target(name=action.skill.name, field="scored")
        return [action]
