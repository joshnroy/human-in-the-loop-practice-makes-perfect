"""Expectimax-facing composition of the Tossing3D practice model."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from types import MappingProxyType
from typing import Any, ClassVar

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from hitl_pmp.core.method.types import GroundSkill, SamplerConsultation
from hitl_pmp.core.problem.tasks.types import GroundAtom

from .belief_digest import BeliefDigest
from .bounded_memo import BoundedMemo
from .competence_inference import BayesianSkillBelief
from .object_symmetry import InterchangeableObjects
from .practice_domain import TOSSING3D_DOMAIN, PracticeDomain
from .tossing3d_constants import PRACTICE_BUDGET
from .tossing3d_observation_model import (
    SkillBeliefModel,
    make_skill_belief_models,
    refit_belief_state,
)
from .tossing3d_transition_model import (
    FrozenSkillEffects,
    SkillEffects,
    estimated_action_cost,
    make_tossing3d_search_state,
    render_atoms,
    transition_outcomes,
)
from .types.belief_state import Tossing3DBeliefState
from .types.competence_evidence import CompetenceEvidence
from .types.failure_effects import FailureEffectCount
from .types.forced_start_reset import ForcedStartReset
from .types.search_state import Tossing3DSearchState
from .types.skill_belief import SkillBelief, SkillHypothesis


class AtomMasks:
    """Each relevant atom's bit, and the bitmask of every symbolic state seen so far.

    A mask reads the state's atoms and this index only. The index is fixed at
    construction and owned here, so each table is keyed by the atoms alone: two models
    with different indexes never share a table. Only frozensets, being immutable and
    caching their own hash, are memoised.
    """

    MAX_ENTRIES: ClassVar[int] = 65536

    def __init__(self, *, indexes: dict[GroundAtom, int]) -> None:
        self._indexes = dict(indexes)
        self._masks: BoundedMemo[frozenset[GroundAtom], int] = BoundedMemo(
            max_entries=AtomMasks.MAX_ENTRIES
        )

    @property
    def indexes(self) -> Mapping[GroundAtom, int]:
        return MappingProxyType(self._indexes)

    def mask(self, *, atoms: Iterable[GroundAtom]) -> int:
        if type(atoms) is not frozenset:
            return self.compute(atoms=atoms)
        mask = self._masks.get(key=atoms)
        if mask is None:
            mask = self.compute(atoms=atoms)
            self._masks.put(key=atoms, value=mask)
        return mask

    def compute(self, *, atoms: Iterable[GroundAtom]) -> int:
        mask = 0
        for atom in atoms:
            index = self._indexes.get(atom)
            if index is not None:
                mask |= 1 << index
        return mask


class Tossing3DPracticeModel(BaseModel):
    """Connect Tossing3D dynamics and beliefs to the generic expectimax protocol."""

    model_config = ConfigDict(frozen=True)

    seed: int = 0
    domain: PracticeDomain = Field(default=TOSSING3D_DOMAIN, exclude=True)
    ground_skills: tuple[GroundSkill, ...] = Field(default=(), exclude=True)
    random_toss_competence: float = Field(default=0.25, ge=0.0, le=1.0)
    exploration_epsilon: float = Field(default=0.5, ge=0.0, le=1.0)
    competence_evidence: CompetenceEvidence = CompetenceEvidence.NON_EPSILON
    # `Tossing3DPomdpMethod.pomdp_clock_on_conditioned_only`: a try kept out of
    # competence leaves the training clock alone too. Dumped only when on, so every
    # other run's decision log is byte-identical.
    clock_on_conditioned_only: bool = Field(default=False, exclude_if=lambda on: not on)
    # None: the domain's own deployment horizon.
    deployment_horizon: int | None = Field(default=None, ge=0)
    linear_cost_lambda: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    # STOP is a skill with competence 1 and this price (one robot step under step
    # accounting, 0 otherwise): every stopping value is taken after paying it.
    stop_cost: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    # The run's price of one robot step. Under the linear objective a domain that models
    # deployment cost charges it at this price and the same lambda (practice_domain.py);
    # 0 charges none. Excluded from dumps so arms without it log exactly as before.
    robot_step_price: float = Field(default=0.0, ge=0.0, allow_inf_nan=False, exclude=True)
    failure_effect_counts: tuple[FailureEffectCount, ...] = Field(default=(), exclude=True)
    # (symbolic state, ground action) pairs whose parameter pool starved this
    # session (see EesMethod.record_starved_parameter_pool). Masked in
    # get_valid_actions so a re-run of the search *chooses again* rather than
    # deterministically re-picking an action that cannot be dispatched. Excluded
    # from dumps: session-scoped scratch, not part of the learned model.
    starved_pools: tuple[tuple[frozenset[GroundAtom], GroundSkill], ...] = Field(
        default=(), exclude=True
    )
    # Exact search reductions (see object_symmetry.py and search_cache_key); the
    # method turns both on for expectimax on a domain with `reduce_expectimax_search`.
    object_symmetry: bool = False
    merge_beliefs_by_counts: bool = False
    # Sum a transition's outcomes that are equal up to a relabelling of the objects
    # `object_symmetry_for` finds interchangeable, keeping the first as their
    # representative: the kitchen's pours, whose success alternatives differ only by
    # which dumpling leaves. Exact, because the relabelling is a symmetry of
    # everything the search reads. Excluded from dumps so other arms log as before.
    merge_interchangeable_outcomes: bool = Field(default=False, exclude=True)
    # The always-ask wrapper's reset, known to the planner (Josh, 2026-10-19): every
    # skill with continuous parameters is followed by it. None for every other arm,
    # whose model is then exactly the one without this field. Excluded from dumps so
    # those arms' decision logs are unchanged; the method logs it on its own.
    forced_start_reset: ForcedStartReset | None = Field(default=None, exclude=True)

    _rng: np.random.Generator = PrivateAttr()
    _dynamic_predicates: frozenset[str] = PrivateAttr(default=frozenset())
    # (costs, failure records, starved pools, forced reset, static atoms, symmetry) of
    # the last detection; the first four compared by identity, as they are fixed in a
    # search.
    _symmetry_cache: (
        tuple[object, object, object, object, frozenset[GroundAtom], InterchangeableObjects] | None
    ) = PrivateAttr(default=None)
    _atom_masks: AtomMasks = PrivateAttr(default_factory=lambda: AtomMasks(indexes={}))
    _precondition_masks: tuple[int, ...] = PrivateAttr(default=())
    # Read-only, so the transition can memoise effects by this table's identity.
    _effects: SkillEffects = PrivateAttr(default_factory=lambda: FrozenSkillEffects(table={}))
    _skill_belief_models: dict[GroundSkill, SkillBeliefModel] = PrivateAttr(default_factory=dict)
    _skill_belief_models_by_name: dict[str, SkillBeliefModel] = PrivateAttr(default_factory=dict)
    _domain: PracticeDomain = PrivateAttr()
    # The last belief state forecast and its forecast: the open-list bound and J value
    # the same node one after the other, and the forecast is a pure function of it.
    _last_projection: tuple[Tossing3DBeliefState, Tossing3DBeliefState] | None = PrivateAttr(
        default=None
    )
    # ((lambda, step price), the domain carrying them) of the last valuation.
    _priced_domain: tuple[tuple[float, float], PracticeDomain] | None = PrivateAttr(default=None)

    def model_post_init(self, __context: object) -> None:
        self._rng = np.random.default_rng(self.seed)
        if self.object_symmetry and any(
            skill.skill.success_alternatives for skill in self.ground_skills
        ):
            # `InterchangeableObjects.signature` compares skills without them.
            raise ValueError("object symmetry does not model success alternatives")
        relevant_atoms = sorted(
            {
                atom
                for skill in self.ground_skills
                for atom in (
                    *skill.preconditions,
                    *skill.add_effects,
                    *skill.delete_effects,
                    *(
                        atom
                        for effect in skill.conditional_add_effects
                        for atom in (*effect.conditions, *effect.add_effects)
                    ),
                    *(
                        atom
                        for effect in skill.conditional_ignore_effects
                        for atom in effect.conditions
                    ),
                    *(
                        atom
                        for alternative in skill.success_alternatives
                        for atom in (*alternative.add_effects, *alternative.delete_effects)
                    ),
                )
            },
            key=str,
        )
        self._atom_masks = AtomMasks(
            indexes={atom: index for index, atom in enumerate(relevant_atoms)}
        )
        self._dynamic_predicates = (
            frozenset(
                atom.predicate.name
                for skill in self.ground_skills
                for atom in (
                    *skill.add_effects,
                    *skill.delete_effects,
                    *(
                        atom
                        for effect in skill.conditional_add_effects
                        for atom in effect.add_effects
                    ),
                    *(
                        atom
                        for alternative in skill.success_alternatives
                        for atom in (*alternative.add_effects, *alternative.delete_effects)
                    ),
                )
            )
            | frozenset(
                predicate.name for skill in self.ground_skills for predicate in skill.ignore_effects
            )
            | frozenset(
                predicate.name
                for skill in self.ground_skills
                for effect in skill.conditional_ignore_effects
                for predicate in effect.ignore_effects
            )
        )
        self._precondition_masks = tuple(
            self._atoms_mask(atoms=skill.preconditions) for skill in self.ground_skills
        )
        self._effects = FrozenSkillEffects(
            table={
                skill: (skill.add_effects, skill.delete_effects, skill.ignore_effects)
                for skill in self.ground_skills
            }
        )
        self._skill_belief_models, self._skill_belief_models_by_name = make_skill_belief_models(
            ground_skills=self.ground_skills, domain=self.domain
        )
        self._domain = (
            self.domain
            if self.deployment_horizon is None
            else self.domain.model_copy(update={"deployment_horizon": self.deployment_horizon})
        )

    def projected_belief_state(self, *, belief_state: Tossing3DBeliefState) -> Tossing3DBeliefState:
        """`refit_belief_state(state=belief_state)`, reused while the state is the last."""
        last = self._last_projection
        if last is not None and last[0] is belief_state:
            return last[1]
        projected = refit_belief_state(state=belief_state)
        self._last_projection = (belief_state, projected)
        return projected

    def sample_theta_from_belief(self, *, belief_state: Tossing3DBeliefState) -> Any:
        return self.sample_thetas_from_belief(belief_state=belief_state, num_samples=1)[0]

    def sample_thetas_from_belief(
        self, *, belief_state: Tossing3DBeliefState, num_samples: int
    ) -> list[Any]:
        projected = self.projected_belief_state(belief_state=belief_state)
        return self._domain.sample_thetas(
            beliefs=projected.skill_beliefs,
            sample_skills=lambda belief, count: self.sample_skills(belief=belief, count=count),
            count=num_samples,
        )

    def sample_skill(self, *, belief: SkillBelief) -> SkillHypothesis:
        return self.sample_skills(belief=belief, count=1)[0]

    def sample_skills(self, *, belief: SkillBelief, count: int) -> list[SkillHypothesis]:
        parameters = belief.sample(rng=self._rng, count=count)
        return [
            SkillHypothesis.model_construct(
                competence=float(row[0]), learning_rate=float(row[1]), cost=float(row[2])
            )
            for row in parameters
        ]

    def valued_domain(self) -> PracticeDomain:
        """The domain that values deployment: with this model's lambda and robot-step
        price when both are set under the linear objective, else the plain domain."""
        weights = (self.linear_cost_lambda or 0.0, self.robot_step_price)
        if 0.0 in weights:
            return self._domain
        cached = self._priced_domain
        if cached is None or cached[0] != weights:
            cached = (
                weights,
                self._domain.model_copy(
                    update={"deployment_cost_lambda": weights[0], "robot_step_price": weights[1]}
                ),
            )
            self._priced_domain = cached
        return cached[1]

    def evaluate_policy(self, *, sampled_theta: Any) -> float:
        return self.valued_domain().evaluate_theta(theta=sampled_theta)

    def sample_policy_values_from_belief(
        self, *, belief_state: Tossing3DBeliefState, num_samples: int
    ) -> np.ndarray:
        projected = self.projected_belief_state(belief_state=belief_state)
        return self.valued_domain().sample_policy_values(
            beliefs=projected.skill_beliefs, rng=self._rng, count=num_samples
        )

    def G(self, *, policy_value: float, summed_cost: float) -> float:
        """Apply either the PDF's hard-budget or linear-cost objective."""
        summed_cost += self.stop_cost
        if self.linear_cost_lambda is not None:
            return policy_value - self.linear_cost_lambda * summed_cost
        return policy_value if summed_cost <= PRACTICE_BUDGET else -np.inf

    def optimistic_gain(
        self,
        *,
        belief_state: Tossing3DBeliefState,
        tries_left: float,
        consumes: Callable[[GroundSkill], float] | None = None,
    ) -> float:
        """How much more objective at most `tries_left` tries could add, for the search's
        open-list order; 0 for a domain that offers no bound.

        Under the linear objective with the actions that `consumes` the budget known, the
        bound is net of what those tries must cost: the best, over the routes and over
        n <= `tries_left`, of n tries of one route less the least n tries of it are
        charged (`route_try_charges`). Gross of that charge, every node with tries enough
        left to saturate the best route has the same bound, so a try of another route
        costs the open-list order only its price, exactly as a try of the best route
        does, and the search spreads over every mix of the two instead of going deep."""
        bound = getattr(self._domain, "optimistic_policy_value", None)
        if bound is None:
            return 0.0
        projected = self.projected_belief_state(belief_state=belief_state)
        beliefs = projected.skill_beliefs
        now = self._domain.expected_policy_value(beliefs=beliefs)
        charges = self.route_try_charges(belief_state=belief_state, consumes=consumes)
        if not charges:
            return max(0.0, bound(beliefs=beliefs, tries_left=tries_left) - now)
        best = now
        for route, (first, again) in charges.items():
            ceiling = bound(beliefs=beliefs, tries_left=tries_left, routes=(route,))
            for n in range(1, math.floor(tries_left) + 1):
                value = bound(beliefs=beliefs, tries_left=n, routes=(route,))
                best = max(best, value - first - (n - 1) * again)
                # The bound never falls with more tries, so past its ceiling another
                # try only adds a charge.
                if value >= ceiling:
                    break
        return max(0.0, best - now)

    def route_try_charges(
        self,
        *,
        belief_state: Tossing3DBeliefState,
        consumes: Callable[[GroundSkill], float] | None,
    ) -> dict[str, tuple[float, float]]:
        """Per route (a belief the budget's tries train): the least the objective charges
        its first try, and each try after that.

        A try is charged lambda times its forecast cost. A try after another must also
        put back whatever precondition every outcome of the earlier try removes -- its
        success effects, and the failure effects observed for it; a failure never
        observed is taken to change nothing -- so it is charged in addition the cheapest
        action that can add such an atom back. Empty without the linear objective or
        without `consumes`, the search's own forecast of what an action takes from the
        budget."""
        if consumes is None or not self.linear_cost_lambda:
            return {}
        price = self.linear_cost_lambda
        charges: dict[str, tuple[float, float]] = {}
        for ground_skill in self.ground_skills:
            if consumes(ground_skill) <= 0.0:
                continue
            name = ground_skill.skill.name
            route = self.domain.belief_name(skill_name=name) or name
            cost = price * estimated_action_cost(state=belief_state, action=ground_skill)
            again = cost + price * self.restore_cost(
                belief_state=belief_state, ground_skill=ground_skill
            )
            first, cheapest_again = charges.get(route, (math.inf, math.inf))
            charges[route] = (min(first, cost), min(cheapest_again, again))
        return charges

    def restore_cost(
        self, *, belief_state: Tossing3DBeliefState, ground_skill: GroundSkill
    ) -> float:
        """The cheapest forecast cost of an action that adds back a precondition of
        `ground_skill` that every outcome of it removes; 0 when none is removed, or when
        no action can add one back (then a second try is never possible, and charging
        nothing keeps the bound a bound)."""
        removed = ground_skill.preconditions & (
            ground_skill.delete_effects
            | {
                atom
                for atom in ground_skill.preconditions
                if atom.predicate in ground_skill.ignore_effects
            }
        )
        removed -= ground_skill.add_effects
        conditional = {
            effect_atom.predicate.name
            for effect in ground_skill.skill.conditional_add_effects
            for effect_atom in effect.add_effects
        }
        removed = frozenset(atom for atom in removed if atom.predicate.name not in conditional)
        failures = [
            count for count in self.failure_effect_counts if count.ground_skill == ground_skill
        ]
        if not failures:
            return 0.0
        for count in failures:
            removed &= count.delete_effects - count.add_effects
        if not removed:
            return 0.0
        names = {atom.predicate.name for atom in removed}
        costs = [
            estimated_action_cost(state=belief_state, action=other)
            for other in self.ground_skills
            if removed & other.add_effects
            or any(
                effect_atom.predicate.name in names
                for effect in other.skill.conditional_add_effects
                for effect_atom in effect.add_effects
            )
        ]
        return min(costs) if costs else 0.0

    def J(
        self, *, belief_state: Tossing3DBeliefState, summed_cost: float, num_samples: int
    ) -> float:
        """Integrate J(C, b) exactly over the represented competence distributions.

        G is affine in deployment value for either supported cost objective.
        No fresh Monte Carlo draw is needed to compare stopping values, which
        otherwise introduces noise much larger than one reset's cost penalty.
        Particle/grid approximation and the existing training forecasts remain.
        """
        assert num_samples >= 1
        projected = self.projected_belief_state(belief_state=belief_state)
        # Net of lambda * E[deployment cost] when the domain models it (practice_domain.py).
        policy_value = self.valued_domain().expected_policy_value(beliefs=projected.skill_beliefs)
        return self.G(policy_value=policy_value, summed_cost=summed_cost)

    def observe_outcome(
        self,
        *,
        state: Tossing3DBeliefState,
        ground_skill: GroundSkill,
        success: bool,
        was_random_exploration: bool,
        observed_cost: float | None = None,
        consultation: SamplerConsultation | None = None,
        admitted: bool = True,
        sampler_has_success: bool = False,
    ) -> Tossing3DBeliefState:
        """Apply any belief observation associated with a practiced skill.

        With a `consultation`, `competence_evidence` decides whether the outcome
        conditions competence; without one (a reset) the attempt is not
        epsilon-random and is admitted. `admitted=False` (the method's
        before-first-success rule) keeps a consulted outcome out as well.
        `sampler_has_success`: whether the fit that made the pick had seen a success
        (`CompetenceEvidence.SAMPLER_SUCCEEDED`)."""
        return self._skill_belief_models[ground_skill].observe_outcome(
            state=state,
            success=success,
            was_random_exploration=was_random_exploration,
            observed_cost=observed_cost,
            clock_on_conditioned_only=self.clock_on_conditioned_only,
            condition_competence=(
                False
                if not admitted
                else None
                if consultation is None
                else self.competence_evidence.admits(
                    consultation=consultation, sampler_has_success=sampler_has_success
                )
            ),
        )

    def observe_training_example(
        self,
        *,
        state: Tossing3DBeliefState,
        skill_name: str,
        success: bool,
        advance_clock: bool = True,
    ) -> Tossing3DBeliefState:
        """Apply any learning-curve update associated with a sampler example.
        `advance_clock=False` keeps the row as sampler data without counting it on the
        training clock (`clock_on_conditioned_only`, for a try kept out of competence)."""
        return self._skill_belief_models_by_name[skill_name].observe_training_example(
            state=state, success=success, advance_clock=advance_clock
        )

    def get_valid_actions(self, *, environment_state: Tossing3DSearchState) -> list[GroundSkill]:
        """Return every applicable action not masked by an observed starved pool.

        A reset whose symbolic effect changes no atom is still offered: it
        re-randomizes the geometry, which the abstract state does not represent,
        so whether that is worth its cost is the planner's choice.
        """
        state_mask = self._atoms_mask(atoms=environment_state.true_atoms)
        actions = [
            ground_skill
            for index, ground_skill in enumerate(self.ground_skills)
            if self._precondition_masks[index] & state_mask == self._precondition_masks[index]
            and (environment_state.true_atoms, ground_skill) not in self.starved_pools
        ]
        if not self.object_symmetry:
            return actions
        return self.object_symmetry_for(environment_state=environment_state).representatives(
            atoms=environment_state.true_atoms, actions=actions
        )

    def object_symmetry_for(
        self, *, environment_state: Tossing3DSearchState
    ) -> InterchangeableObjects:
        """The interchangeable objects under this model and the state's cost forecasts.

        Derived from the model's *current* failure records and starved pools on every
        call rather than at construction, because the method adds them with
        `model_copy`, which skips `model_post_init`. Within one search none of the
        inputs changes (beliefs are shallow-copied, so the forecast dict is the same
        object at every node), so one detection serves the whole search."""
        if not (self.object_symmetry or self.merge_interchangeable_outcomes):
            return InterchangeableObjects()
        belief = environment_state.state
        static = frozenset(
            atom
            for atom in environment_state.true_atoms
            if atom.predicate.name not in self._dynamic_predicates
        )
        cached = self._symmetry_cache
        if (
            cached is not None
            and cached[0] is belief.expected_execution_costs
            and cached[1] is self.failure_effect_counts
            and cached[2] is self.starved_pools
            and cached[3] is self.forced_start_reset
            and cached[4] == static
        ):
            return cached[5]
        symmetry = InterchangeableObjects.detect(
            ground_skills=self.ground_skills,
            dynamic_predicates=self._dynamic_predicates,
            static_atoms=static,
            cost_of=lambda ground_skill: estimated_action_cost(state=belief, action=ground_skill),
            failure_effect_counts=self.failure_effect_counts,
            starved_pools=self.starved_pools,
            # The reset's destination is one fixed state, so a swap is a symmetry of
            # the search only if it maps that state onto itself.
            invariant_atoms=(
                frozenset()
                if self.forced_start_reset is None
                else self.forced_start_reset.start_atoms
            ),
        )
        self._symmetry_cache = (
            belief.expected_execution_costs,
            self.failure_effect_counts,
            self.starved_pools,
            self.forced_start_reset,
            static,
            symmetry,
        )
        return symmetry

    def _atoms_mask(self, *, atoms: Iterable[GroundAtom]) -> int:
        return self._atom_masks.mask(atoms=atoms)

    @staticmethod
    def _belief_signature(*, belief: SkillBelief) -> bytes:
        return BeliefDigest.of(belief=belief)

    @staticmethod
    def cost_key(*, cost: float) -> float:
        """The accumulated cost as a merge key, independent of summation order.

        One multiset of actions sums to costs that differ in the last bit by order
        whenever a cost is inexact in binary (0.61 + 1.04 + ... at a 0.01 step price):
        an error near n * 2**-52 relative. Nine significant digits leave six orders of
        magnitude above that, so such sums share a key except in the rare case that
        straddles a rounding boundary, while genuinely different costs -- at least
        one control step's price apart, or a fraction of one in a mean of step counts
        -- stay apart up to costs of order 1e5 steps. Decimal digits make the key
        scale-free under the power-of-ten cost rescale (721 and 7.21 round alike)."""
        return float(f"{cost:.9g}")

    def search_cache_key(
        self,
        *,
        environment_state: Tossing3DSearchState,
        summed_cost: float,
        belief_state: Tossing3DBeliefState,
        horizon: int | None,
    ) -> object:
        assert summed_cost == belief_state.accumulated_cost
        atoms = environment_state.true_atoms
        if self.object_symmetry:
            atoms = self.object_symmetry_for(environment_state=environment_state).canonical_atoms(
                atoms=atoms
            )
        if not self.merge_beliefs_by_counts:
            return (
                self._atoms_mask(atoms=atoms),
                tuple(
                    (skill_name, self._belief_signature(belief=belief))
                    for skill_name, belief in sorted(belief_state.skill_beliefs.items())
                ),
                tuple(sorted(belief_state.pending_examples.items())),
                tuple(sorted(belief_state.sampler_training.items())),
                tuple(sorted(belief_state.uncounted_skills)),
                self.cost_key(cost=belief_state.accumulated_cost),
                horizon,
            )
        # Within one search every belief descends from the root's by likelihood
        # products alone -- no refit, no cycle advance, no cost observation -- so equal
        # S/F counts are the same posterior up to floating-point order, and the
        # accumulated cost of one multiset of actions is the same sum up to order.
        # Exact to rounding, not bitwise; valid only for a key that lives one search.
        return (
            self._atoms_mask(atoms=atoms),
            tuple(
                (skill_name, belief.cycle_successes, belief.cycle_failures)
                if isinstance(belief, BayesianSkillBelief)
                else (skill_name, self._belief_signature(belief=belief))
                for skill_name, belief in sorted(belief_state.skill_beliefs.items())
            ),
            tuple(sorted(belief_state.pending_examples.items())),
            tuple(sorted(belief_state.sampler_training.items())),
            tuple(sorted(belief_state.uncounted_skills)),
            self.cost_key(cost=belief_state.accumulated_cost),
            horizon,
        )

    def belief_cache_key(
        self,
        *,
        environment_state: Tossing3DSearchState,
        belief_state: Tossing3DBeliefState,
        horizon: int | None,
    ) -> object:
        """`search_cache_key` less the accumulated cost, which J reads only through G's
        separate cost term. Every other field moves J itself and stays: the training
        clocks and sampler state feed the refit J forecasts from, and the horizon bounds
        the continuation."""
        key = self.search_cache_key(
            environment_state=environment_state,
            summed_cost=belief_state.accumulated_cost,
            belief_state=belief_state,
            horizon=horizon,
        )
        assert isinstance(key, tuple)
        return (*key[:-2], key[-1])

    def outcome_draw_key(
        self,
        *,
        environment_state: Tossing3DSearchState,
        belief_state: Tossing3DBeliefState,
        action: GroundSkill,
        scope: str,
    ) -> object:
        """What `transition_outcomes`' probabilities read, and nothing else.

        The success probability reads only the acting skill's own belief and, for the
        sampler skill, its training state (whether epsilon applies); the failure branches
        also read the atoms (failure records match on them); failure records, costs and
        epsilon are fixed within a search. The accumulated cost, every training clock
        (`pending_examples`), the horizon and the other skills' beliefs are left out:
        they move J but not this outcome, and they are what a reset changes, so keying
        on them is what let a reset re-roll a pick.

        "state" keeps the atoms and the ground action, so a reset that changes the atoms
        still buys a fresh draw. "skill" drops them: the same belief is the same trial
        wherever it is attempted, so success and failure agree across states (a shared
        uniform falls on the same side of the same success probability) while the
        failure branch's own effects follow the state."""
        name = action.skill.name
        belief_name = self.domain.belief_name(skill_name=action.skill.name) or name
        belief = belief_state.skill_beliefs.get(belief_name)
        read = (
            belief_name,
            None if belief is None else self._belief_signature(belief=belief),
            belief_state.sampler_training.get(name) if name in self.domain.sampler_skills else None,
        )
        if scope == "skill":
            return read
        assert scope == "state", f"unknown draw scope {scope!r}"
        # The whole state, not `_atoms_mask`: failure records match on every atom.
        return (environment_state.true_atoms, action, *read)

    def outcomes(
        self,
        *,
        environment_state: Tossing3DSearchState,
        state: Tossing3DBeliefState,
        action: GroundSkill,
    ) -> tuple[tuple[float, Tossing3DBeliefState, frozenset[GroundAtom]], ...]:
        """The skill's own outcome branches; under the always-ask wrapper a skill with
        continuous parameters is then followed, in every branch, by the human's reset:
        the branch keeps its belief update and its cost and lands in the start state.
        A toss is then worth "learn, then be reset and practise again" rather than a
        dead end. A failure-trigger skill is followed by the reset in its failure
        branches only -- success judged as `_EesEpisode.observe_pending` judges it. The
        reset adds nothing to the plan cost, so the planner's choices do not depend on
        its price."""
        branches = transition_outcomes(
            environment_state=environment_state,
            state=state,
            action=action,
            ground_skills=self.ground_skills,
            effects=self._effects,
            exploration_epsilon=self.exploration_epsilon,
            random_toss_competence=self.random_toss_competence,
            failure_effect_counts=self.failure_effect_counts,
            competence_evidence=self.competence_evidence,
            domain=self._domain,
            clock_on_conditioned_only=self.clock_on_conditioned_only,
        )
        reset = self.forced_start_reset
        if reset is None:
            return branches
        if reset.follows(skill=action.skill):
            return tuple(
                (probability, next_state, reset.start_atoms)
                for probability, next_state, _atoms in branches
            )
        if not reset.follows_failure(skill=action.skill):
            return branches
        promised = action.expected_add_effects(before_atoms=environment_state.true_atoms)
        return tuple(
            (probability, next_state, atoms if promised <= atoms else reset.start_atoms)
            for probability, next_state, atoms in branches
        )

    def sample_next_states(
        self,
        *,
        environment_state: Tossing3DSearchState,
        practice_action: GroundSkill,
        belief_state: Tossing3DBeliefState,
    ) -> list[tuple[Tossing3DSearchState, float]]:
        successors: dict[object, tuple[Tossing3DSearchState, float]] = {}
        for _probability, next_state, next_true_atoms in self.outcomes(
            environment_state=environment_state,
            state=belief_state,
            action=practice_action,
        ):
            next_environment = make_tossing3d_search_state(
                state=next_state, true_atoms=next_true_atoms
            )
            cost = next_state.accumulated_cost - belief_state.accumulated_cost
            key = self.outcome_key(
                environment_state=environment_state, next_environment=next_environment, cost=cost
            )
            successors[key] = (next_environment, cost)
        return list(successors.values())

    def transition_outcomes(
        self,
        *,
        environment_state: Tossing3DSearchState,
        practice_action: GroundSkill,
        belief_state: Tossing3DBeliefState,
    ) -> list[tuple[Tossing3DSearchState, float, float]]:
        merged: dict[object, tuple[Tossing3DSearchState, float, float]] = {}
        for probability, next_state, next_true_atoms in self.outcomes(
            environment_state=environment_state,
            state=belief_state,
            action=practice_action,
        ):
            next_environment = make_tossing3d_search_state(
                state=next_state, true_atoms=next_true_atoms
            )
            cost = next_state.accumulated_cost - belief_state.accumulated_cost
            key = self.outcome_key(
                environment_state=environment_state, next_environment=next_environment, cost=cost
            )
            previous_probability = merged.get(key, (next_environment, cost, 0.0))[2]
            merged[key] = (next_environment, cost, previous_probability + probability)
        return list(merged.values())

    def outcome_key(
        self,
        *,
        environment_state: Tossing3DSearchState,
        next_environment: Tossing3DSearchState,
        cost: float,
    ) -> object:
        """`transition_key`, with the atoms relabelled to their orbit's representative
        under `merge_interchangeable_outcomes`."""
        key = self.transition_key(environment_state=next_environment, cost=cost)
        if not self.merge_interchangeable_outcomes:
            return key
        symmetry = self.object_symmetry_for(environment_state=environment_state)
        if not symmetry.classes:
            return key
        assert isinstance(key, tuple)
        atoms = symmetry.canonical_atoms(atoms=next_environment.true_atoms)
        return (render_atoms(true_atoms=atoms), *key[1:])

    @staticmethod
    def transition_key(*, environment_state: Tossing3DSearchState, cost: float) -> object:
        """Merges two outcomes exactly when their states are equal. Each belief enters
        as its content key -- equal exactly when the beliefs are -- rather than hashed
        and compared field by field through pydantic, which re-hashed every posterior
        buffer at every transition."""
        state = environment_state.state
        return (
            environment_state.atoms,
            tuple(
                (name, BeliefDigest.content_key(belief=belief))
                for name, belief in sorted(state.skill_beliefs.items())
            ),
            tuple(sorted(state.pending_examples.items())),
            tuple(sorted(state.sampler_training.items())),
            tuple(sorted(state.uncounted_skills)),
            state.accumulated_cost,
            cost,
        )

    def compute_next_belief_state(
        self,
        *,
        belief_state: Tossing3DBeliefState,
        environment_state: Tossing3DSearchState,
        potential_next_environment_state: Tossing3DSearchState,
        practice_action: GroundSkill,
    ) -> Tossing3DBeliefState:
        return potential_next_environment_state.state

    def transition_probability(
        self,
        *,
        potential_next_environment_state: Tossing3DSearchState,
        sampled_cost: float,
        environment_state: Tossing3DSearchState,
        practice_action: GroundSkill,
        belief_state: Tossing3DBeliefState,
    ) -> float:
        total_probability = 0.0
        symmetry = (
            self.object_symmetry_for(environment_state=environment_state)
            if self.merge_interchangeable_outcomes
            else InterchangeableObjects()
        )
        target_atoms = symmetry.canonical_atoms(atoms=potential_next_environment_state.true_atoms)
        for probability, next_state, next_true_atoms in self.outcomes(
            environment_state=environment_state,
            state=belief_state,
            action=practice_action,
        ):
            if (
                next_state == potential_next_environment_state.state
                and symmetry.canonical_atoms(atoms=next_true_atoms) == target_atoms
                and next_state.accumulated_cost - belief_state.accumulated_cost == sampled_cost
            ):
                total_probability += probability
        return total_probability
