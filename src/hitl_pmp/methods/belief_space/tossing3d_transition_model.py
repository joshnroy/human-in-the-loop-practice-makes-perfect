"""Symbolic practice transitions for Tossing3D."""

from collections.abc import Iterator, Mapping
from functools import cache
from typing import ClassVar

from hitl_pmp.core.method.types import GroundSkill, SamplerConsultation
from hitl_pmp.core.problem.tasks.types import GroundAtom
from hitl_pmp.methods.belief_space.bounded_memo import BoundedMemo
from hitl_pmp.methods.belief_space.competence_inference import BayesianSkillBelief
from hitl_pmp.methods.belief_space.failure_effect_model import EmpiricalFailureEffects
from hitl_pmp.methods.belief_space.practice_domain import TOSSING3D_DOMAIN, PracticeDomain
from hitl_pmp.methods.belief_space.tossing3d_constants import FUNCTIONAL_PREDICATE_GROUPS
from hitl_pmp.methods.belief_space.tossing3d_observation_model import (
    condition_skill_belief,
    mean_competence,
    refit_skill_belief,
    skill_belief_model,
)
from hitl_pmp.methods.belief_space.types.belief_state import (
    ConcreteSkillBelief,
    SamplerTrainingState,
    Tossing3DBeliefState,
)
from hitl_pmp.methods.belief_space.types.competence_evidence import CompetenceEvidence
from hitl_pmp.methods.belief_space.types.failure_effects import FailureEffectCount
from hitl_pmp.methods.belief_space.types.particle_filter_belief import ParticleFilterBelief
from hitl_pmp.methods.belief_space.types.search_state import Tossing3DSearchState

TransitionBranch = tuple[float, Tossing3DBeliefState, frozenset[GroundAtom]]
EffectTriple = tuple[frozenset[GroundAtom], frozenset[GroundAtom], frozenset[object]]
SkillEffects = Mapping[GroundSkill, EffectTriple]


class FrozenSkillEffects(Mapping[GroundSkill, EffectTriple]):
    """A ground skill's (add, delete, ignore) effects, fixed at construction.

    Nothing can change it afterwards, so its identity stands for its content and the
    success-effects memo can key on it. A plain class rather than `MappingProxyType`,
    because method checkpoints pickle the model that holds it.
    """

    __slots__ = ("_table",)

    def __init__(self, *, table: Mapping[GroundSkill, EffectTriple]) -> None:
        self._table = dict(table)

    def __getitem__(self, key: GroundSkill) -> EffectTriple:  # noqa: PLR0917 -- Mapping protocol
        return self._table[key]

    def __iter__(self) -> Iterator[GroundSkill]:
        return iter(self._table)

    def __len__(self) -> int:
        return len(self._table)


def estimated_action_cost(*, state: Tossing3DBeliefState, action: GroundSkill) -> float:
    """Use a certainty-equivalent posterior cost during tractable tree search.

    Real executions update the full cost posterior. Expanding cost-observation
    branches here would multiply the already exponential outcome tree by the
    particle count at every depth, so planning deliberately uses its posterior
    mean and holds that estimate fixed within one search.
    """
    key = GroundSkillText.of(ground_skill=action)
    if key in state.expected_execution_costs:
        return state.expected_execution_costs[key]
    belief = state.skill_beliefs.get(action.skill.name)
    if isinstance(belief, (ParticleFilterBelief, BayesianSkillBelief)):
        return belief.mean_cost()
    raise ValueError(
        f"no cost forecast for {action.skill.name}: the practice-cost file prices every "
        "skill, so configure practice accounting before planning"
    )


class GroundSkillText:
    """`str(ground_skill)`, the key `expected_execution_costs` is written under,
    rendered once per object: search prices an action at every transition, and the
    pydantic repr was a fifth of search time.

    Keyed by identity, not equality. A frozen ground skill's text never changes, but
    frozenset reprs follow hash order, so two equal ground skills built apart can
    render differently; each keeps exactly the text `str` gives it. Entries hold
    their ground skill, so an id is never reused while cached.
    """

    MAX_ENTRIES: ClassVar[int] = 4096
    _texts: ClassVar[dict[int, tuple[GroundSkill, str]]] = {}

    @staticmethod
    def of(*, ground_skill: GroundSkill) -> str:
        entry = GroundSkillText._texts.get(id(ground_skill))
        if entry is not None and entry[0] is ground_skill:
            return entry[1]
        text = str(ground_skill)
        if len(GroundSkillText._texts) >= GroundSkillText.MAX_ENTRIES:
            GroundSkillText._texts.clear()
        GroundSkillText._texts[id(ground_skill)] = (ground_skill, text)
        return text


@cache
def render_atoms(*, true_atoms: frozenset[GroundAtom]) -> tuple[str, ...]:
    """Render each immutable symbolic state once for diagnostics."""
    return tuple(sorted(str(atom) for atom in true_atoms))


def make_tossing3d_search_state(
    *, state: Tossing3DBeliefState, true_atoms: frozenset[GroundAtom]
) -> Tossing3DSearchState:
    """Built without validation, which only re-checked what the types below assert and
    copied `true_atoms` into a new frozenset: keeping the caller's object keeps its
    cached hash for every key and memo it enters."""
    assert type(state) is Tossing3DBeliefState
    assert type(true_atoms) is frozenset
    return Tossing3DSearchState.model_construct(
        state=state,
        true_atoms=true_atoms,
        atoms=render_atoms(true_atoms=true_atoms),
    )


def transition_belief_state(
    *,
    state: Tossing3DBeliefState,
    added_cost: float,
    toss_belief: ConcreteSkillBelief | None = None,
    added_training_examples: int = 0,
    sampler_skill: str = TOSSING3D_DOMAIN.sampler_skill,
) -> Tossing3DBeliefState:
    skill_beliefs = dict(state.skill_beliefs)
    pending_examples = dict(state.pending_examples)
    if toss_belief is not None:
        skill_beliefs[sampler_skill] = toss_belief
    if added_training_examples:
        pending_examples[sampler_skill] = (
            pending_examples.get(sampler_skill, 0) + added_training_examples
        )
    return state.model_copy(
        update={
            "skill_beliefs": skill_beliefs,
            "pending_examples": pending_examples,
            "accumulated_cost": state.accumulated_cost + added_cost,
        }
    )


class SuccessEffectsCache:
    """`compute_success_effects`, memoised for a read-only effects table.

    Search applies the same skill to the same symbolic state at many nodes. The result
    reads the atoms, the ground skill and the table's entry for it. Atoms are keyed by
    value; the ground skill (frozen) and the table (a `FrozenSkillEffects`) by identity,
    each entry holding both so neither id can be reused while it is cached. A hit
    returns the very frozenset computed on the miss, so its hash, cached on the object,
    is not recomputed by every key it enters. A mutable table is not cached.
    """

    MAX_ENTRIES: ClassVar[int] = 16384
    _memo: ClassVar[
        BoundedMemo[
            tuple[int, int, frozenset[GroundAtom]],
            tuple[SkillEffects, GroundSkill, frozenset[GroundAtom]],
        ]
    ] = BoundedMemo(max_entries=MAX_ENTRIES)

    @staticmethod
    def of(
        *,
        true_atoms: frozenset[GroundAtom],
        ground_skill: GroundSkill,
        effects: SkillEffects,
    ) -> frozenset[GroundAtom]:
        if not isinstance(effects, FrozenSkillEffects):
            return compute_success_effects(
                true_atoms=true_atoms, ground_skill=ground_skill, effects=effects
            )
        key = (id(effects), id(ground_skill), true_atoms)
        entry = SuccessEffectsCache._memo.get(key=key)
        if entry is not None and entry[0] is effects and entry[1] is ground_skill:
            return entry[2]
        result = compute_success_effects(
            true_atoms=true_atoms, ground_skill=ground_skill, effects=effects
        )
        SuccessEffectsCache._memo.put(key=key, value=(effects, ground_skill, result))
        return result

    @staticmethod
    def clear() -> None:
        SuccessEffectsCache._memo.clear()


def apply_success_effects(
    *,
    true_atoms: frozenset[GroundAtom],
    ground_skill: GroundSkill,
    effects: SkillEffects,
) -> frozenset[GroundAtom]:
    return SuccessEffectsCache.of(true_atoms=true_atoms, ground_skill=ground_skill, effects=effects)


def success_effect_outcomes(
    *,
    true_atoms: frozenset[GroundAtom],
    ground_skill: GroundSkill,
    effects: SkillEffects,
) -> tuple[tuple[float, frozenset[GroundAtom]], ...]:
    """What a success leaves, with its chance given that the skill succeeded: one
    state for most skills, one per declared alternative, equally likely, otherwise."""
    after = apply_success_effects(true_atoms=true_atoms, ground_skill=ground_skill, effects=effects)
    if not ground_skill.skill.success_alternatives:
        return ((1.0, after),)
    return SuccessAlternativesCache.of(ground_skill=ground_skill, after=after)


class SuccessAlternativesCache:
    """A success's alternatives applied to its plain success state, memoised like
    `SuccessEffectsCache`: the ground skill by identity, the atoms by value."""

    MAX_ENTRIES: ClassVar[int] = 16384
    _memo: ClassVar[
        BoundedMemo[
            tuple[int, frozenset[GroundAtom]],
            tuple[GroundSkill, tuple[tuple[float, frozenset[GroundAtom]], ...]],
        ]
    ] = BoundedMemo(max_entries=MAX_ENTRIES)

    @staticmethod
    def of(
        *, ground_skill: GroundSkill, after: frozenset[GroundAtom]
    ) -> tuple[tuple[float, frozenset[GroundAtom]], ...]:
        key = (id(ground_skill), after)
        entry = SuccessAlternativesCache._memo.get(key=key)
        if entry is not None and entry[0] is ground_skill:
            return entry[1]
        alternatives = ground_skill.success_alternatives
        result = tuple(
            (
                1.0 / len(alternatives),
                frozenset((after - alternative.delete_effects) | alternative.add_effects),
            )
            for alternative in alternatives
        )
        SuccessAlternativesCache._memo.put(key=key, value=(ground_skill, result))
        return result

    @staticmethod
    def clear() -> None:
        SuccessAlternativesCache._memo.clear()


def compute_success_effects(
    *,
    true_atoms: frozenset[GroundAtom],
    ground_skill: GroundSkill,
    effects: SkillEffects,
) -> frozenset[GroundAtom]:
    add_effects, delete_effects, ignore_effects = effects[ground_skill]
    # An ignored predicate the operator re-asserts is a functional update: its old
    # atoms are replaced by the added ones (the reset's sides, the toss's cube side).
    # One it does not re-assert is merely unknown -- the toss's GraspClear, which held
    # after 233/430 real successes -- and a deterministic forecast leaves it as it was
    # rather than claiming it false, which would make every imagined success end in a
    # reset.
    conditional_additions = {
        atom
        for effect in ground_skill.conditional_add_effects
        if effect.conditions <= true_atoms
        for atom in effect.add_effects
    }
    expected_additions = set(add_effects) | conditional_additions
    replaced = set(ignore_effects) & {atom.predicate for atom in expected_additions}
    reasserted = {atom.predicate.name for atom in expected_additions}
    replaced.update(
        predicate
        for predicate in ignore_effects
        for group in FUNCTIONAL_PREDICATE_GROUPS
        if group & reasserted and getattr(predicate, "name", None) in group
    )
    if ground_skill.skill.name == "OpenGripper":
        replaced.update(ignore_effects)
    replaced.update(
        predicate
        for effect in ground_skill.conditional_ignore_effects
        if effect.conditions <= true_atoms
        for predicate in effect.ignore_effects
    )
    kept = {
        atom for atom in true_atoms if atom.predicate not in replaced and atom not in delete_effects
    }
    return frozenset(kept | expected_additions)


def transition_outcomes(
    *,
    environment_state: Tossing3DSearchState,
    state: Tossing3DBeliefState,
    action: GroundSkill,
    ground_skills: tuple[GroundSkill, ...],
    effects: SkillEffects,
    exploration_epsilon: float,
    random_toss_competence: float,
    failure_effect_counts: tuple[FailureEffectCount, ...] = (),
    competence_evidence: CompetenceEvidence = CompetenceEvidence.NON_EPSILON,
    domain: PracticeDomain = TOSSING3D_DOMAIN,
    clock_on_conditioned_only: bool = False,
) -> tuple[TransitionBranch, ...]:
    assert action in ground_skills
    assert action.preconditions <= environment_state.true_atoms
    cost = estimated_action_cost(state=state, action=action)
    name = action.skill.name
    if name in domain.deterministic_skills:
        # The reset API either completes successfully or raises and aborts the
        # run. Its empirical performance telemetry is not uncertain dynamics.
        # Real completions still update S/F, costs and refits, but a forecast must
        # not invent evidence about a known mechanism or move its cost posterior.
        # It does advance the reset's training clock, exactly as the real
        # completion will, so search forecasts the same m it will observe.
        pending = dict(state.pending_examples)
        pending[action.skill.name] = pending.get(action.skill.name, 0) + 1
        next_state = transition_belief_state(state=state, added_cost=cost).model_copy(
            update={"pending_examples": pending}
        )
        return tuple(
            (probability, next_state, next_true_atoms)
            for probability, next_true_atoms in success_effect_outcomes(
                true_atoms=environment_state.true_atoms, ground_skill=action, effects=effects
            )
        )
    if name not in domain.sampler_skills:
        belief_name = domain.belief_name(skill_name=action.skill.name)
        assert belief_name is not None, f"{name} has no competence belief"
        return binary_outcomes(
            state=state,
            true_atoms=environment_state.true_atoms,
            ground_skill=action,
            probability=mean_competence(
                belief=(
                    refit_skill_belief(
                        belief=state.skill_beliefs[belief_name],
                        training_examples=state.pending_examples.get(belief_name, 0),
                    )
                    if domain.competence_advances_every_try
                    else state.skill_beliefs[belief_name]
                )
            ),
            cost=cost,
            effects=effects,
            failure_effect_counts=failure_effect_counts,
            domain=domain,
        )
    return toss_outcomes(
        state=state,
        true_atoms=environment_state.true_atoms,
        ground_skill=action,
        toss_cost=cost,
        exploration_epsilon=exploration_epsilon,
        random_toss_competence=random_toss_competence,
        effects=effects,
        failure_effect_counts=failure_effect_counts,
        competence_evidence=competence_evidence,
        domain=domain,
        clock_on_conditioned_only=clock_on_conditioned_only,
    )


BRANCH_PROBABILITY_FLOOR = 1e-12


def binary_outcomes(
    *,
    state: Tossing3DBeliefState,
    true_atoms: frozenset[GroundAtom],
    ground_skill: GroundSkill,
    probability: float,
    cost: float,
    effects: SkillEffects,
    failure_effect_counts: tuple[FailureEffectCount, ...] = (),
    domain: PracticeDomain = TOSSING3D_DOMAIN,
) -> tuple[TransitionBranch, ...]:
    outcomes: list[TransitionBranch] = []
    kept = dict(domain.failure_kept_predicates).get(ground_skill.skill.name)
    for success, branch_probability in ((True, probability), (False, 1.0 - probability)):
        # A belief certain of the outcome can still leave ~1e-16 on the other one from
        # rounding, and conditioning on an outcome it rules out is undefined.
        if branch_probability <= BRANCH_PROBABILITY_FLOOR:
            continue
        effect_outcomes = (
            success_effect_outcomes(
                true_atoms=true_atoms, ground_skill=ground_skill, effects=effects
            )
            if success
            else (
                (
                    1.0,
                    frozenset(
                        atom
                        for atom in apply_success_effects(
                            true_atoms=true_atoms, ground_skill=ground_skill, effects=effects
                        )
                        if atom in true_atoms or atom.predicate.name in kept
                    ),
                ),
            )
            if kept is not None
            else EmpiricalFailureEffects.outcomes(
                counts=failure_effect_counts,
                ground_skill=ground_skill,
                true_atoms=true_atoms,
                was_random_exploration=False,
            )
        )
        # A skill the robot would not yet count: neither belief nor clock moves, and
        # only its first success makes the next pick count.
        uncounted = ground_skill.skill.name in state.uncounted_skills
        next_state = skill_belief_model(ground_skill=ground_skill, domain=domain).observe_outcome(
            state=transition_belief_state(state=state, added_cost=cost),
            success=success,
            was_random_exploration=False,
            resample=False,
            condition_competence=False if uncounted else None,
            clock_on_conditioned_only=uncounted,
        )
        if uncounted and success:
            next_state = next_state.model_copy(
                update={"uncounted_skills": state.uncounted_skills - {ground_skill.skill.name}}
            )
        outcomes.extend(
            (branch_probability * effect_probability, next_state, next_true_atoms)
            for effect_probability, next_true_atoms in effect_outcomes
        )
    return tuple(outcomes)


def greedy_draw_admitted(
    *, evidence: CompetenceEvidence, training: SamplerTrainingState | None
) -> bool:
    """Whether `evidence` conditions competence on a greedy draw from the sampler fit
    `training` describes. The draw is taken as `INFORMED` from a mixed-class fit and
    `UNINFORMATIVE` from a one-class or unfitted one (the tie-fraction fallback of a
    mixed fit is not modelled); a fit that has seen a success is what
    `CompetenceEvidence.SAMPLER_SUCCEEDED` asks about."""
    uninformative = training is not None and not training.fitted_mixed_classes
    return evidence.admits(
        consultation=(
            SamplerConsultation.UNINFORMATIVE if uninformative else SamplerConsultation.INFORMED
        ),
        sampler_has_success=training is not None and training.fitted_successes > 0,
    )


def toss_outcomes(
    *,
    state: Tossing3DBeliefState,
    true_atoms: frozenset[GroundAtom],
    ground_skill: GroundSkill,
    toss_cost: float,
    exploration_epsilon: float,
    random_toss_competence: float,
    effects: SkillEffects,
    failure_effect_counts: tuple[FailureEffectCount, ...] = (),
    competence_evidence: CompetenceEvidence = CompetenceEvidence.NON_EPSILON,
    domain: PracticeDomain = TOSSING3D_DOMAIN,
    clock_on_conditioned_only: bool = False,
) -> tuple[TransitionBranch, ...]:
    """Branch on the greedy/epsilon draw, then on S/F.

    Each branch conditions competence exactly when `competence_evidence` would
    admit the real attempt it imagines, so search forecasts under the evidence
    rule the robot will actually apply. The greedy draw's consultation is taken
    as `INFORMED` from a mixed-class fit and `UNINFORMATIVE` from a one-class or
    unfitted one; the tie-fraction fallback of a mixed fit is not modelled.
    """
    belief_name = domain.belief_name(skill_name=ground_skill.skill.name)
    assert belief_name is not None
    branches: list[TransitionBranch] = []
    training = state.sampler_training.get(ground_skill.skill.name)
    if training is not None and not training.fitted_mixed_classes:
        exploration_epsilon = 0.0
    for is_random, choice_probability, success_probability in (
        (
            False,
            1.0 - exploration_epsilon,
            mean_competence(belief=state.skill_beliefs[belief_name]),
        ),
        (True, exploration_epsilon, random_toss_competence),
    ):
        for success, observation_probability in (
            (True, success_probability),
            (False, 1.0 - success_probability),
        ):
            probability = choice_probability * observation_probability
            if probability <= 0.0:
                continue
            belief = state.skill_beliefs[belief_name]
            admitted = (
                competence_evidence.admits(consultation=SamplerConsultation.EPSILON_RANDOM)
                if is_random
                else greedy_draw_admitted(evidence=competence_evidence, training=training)
            )
            if admitted:
                belief = condition_skill_belief(belief=belief, success=success)
            effect_outcomes = (
                success_effect_outcomes(
                    true_atoms=true_atoms, ground_skill=ground_skill, effects=effects
                )
                if success
                else EmpiricalFailureEffects.outcomes(
                    counts=failure_effect_counts,
                    ground_skill=ground_skill,
                    true_atoms=true_atoms,
                    was_random_exploration=is_random,
                )
            )
            next_state = transition_belief_state(
                state=state,
                added_cost=toss_cost,
                toss_belief=belief,
                sampler_skill=belief_name,
            )
            next_state = skill_belief_model(
                ground_skill=ground_skill, domain=domain
            ).observe_training_example(
                state=next_state,
                success=success,
                advance_clock=admitted or not clock_on_conditioned_only,
            )
            branches.extend(
                (probability * effect_probability, next_state, next_true_atoms)
                for effect_probability, next_true_atoms in effect_outcomes
            )
    return tuple(branches)
