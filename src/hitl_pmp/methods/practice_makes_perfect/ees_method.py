import itertools
import json
import logging
import math
from collections import deque
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from hitl_pmp.core.method.method import (
    HumanCubeBinResetRequested,
    HumanStartResetRequested,
    InteractionComplete,
    Method,
    NoFeasibleParametersError,
)
from hitl_pmp.core.method.skill_provider import SkillProvider
from hitl_pmp.core.method.types import (
    GroundSkill,
    LabeledAction,
    ParameterSamplingDiagnostics,
    Policy,
    PracticeTargetTally,
    Rollout,
    SamplerConsultation,
    SetupCommand,
    Skill,
    SkillPracticeTally,
)
from hitl_pmp.core.practice_costs import PracticeAccounting
from hitl_pmp.core.problem.environment.environment import Environment
from hitl_pmp.core.problem.environment.types import Object, State, Type
from hitl_pmp.core.problem.human.types import (
    SAMPLED_START_RESET_DESTINATION,
)
from hitl_pmp.core.problem.tasks.types import GroundAtom, Predicate, Task
from hitl_pmp.planning.fast_downward import FastDownwardPlanner, PlanningFailure
from hitl_pmp.planning.grounding import SkillGrounder
from hitl_pmp.planning.types import TranslationCache
from hitl_pmp.results_writer.jsonl_log import JsonlLog
from hitl_pmp.sampler_draws import SamplerDrawRecorder

from .always_ask_reset import STOP_ONLY_SESSION, STRANDED, AlwaysAskReset
from .competence_models import OptimisticSkillCompetenceModel
from .curve_controlled_sampler import CurveControlledSampler
from .wrapped_sampler import LearnedSkillSampler, SamplerChoice

logger = logging.getLogger(__name__)


# STOP ends the practice period without executing a controller. It is not a
# domain skill: selectors return it explicitly, while an empty candidate list
# still allows the runner to bootstrap with a random applicable skill.
STOP_SKILL = GroundSkill(
    skill=Skill(
        name="STOP",
        parameters=(),
        preconditions=frozenset(),
        add_effects=frozenset(),
        delete_effects=frozenset(),
        param_dim=0,
    ),
    objects=(),
)


class EesMethod(Method):
    """EES (Estimate / Extrapolate / Situate) -- the "Practice Makes Perfect"
    paper's own method, ported from predicators' `active_sampler_learning`
    approach + `active_sampler` explorer with
    `active_sampler_explore_task_strategy=planning_progress` (the combination the
    paper's own `scripts/configs/active_sampler_learning.yaml` runs).

    The three named steps, and where each lives here:

    - **Estimate** -- `competence_model()` keeps one
      `OptimisticSkillCompetenceModel` per *ground* skill ever executed (matching
      predicators' `_ground_op_hist` keying), updated by `observe_outcome()` with
      whether the skill's own `add_effects` actually held afterward.
    - **Extrapolate** -- `score_ground_skill()` asks that model
      `predict_competence(num_additional_data=competence_lookahead)`: "how
      competent would this skill be after a bit more practice?"
    - **Situate** -- the extrapolated competence is substituted into the cost
      dict and the *seen tasks'* plans are re-priced. The skill whose
      hypothetical improvement most reduces the total cost of the plans the robot
      actually needs is the one worth practicing, and EES then plans to that
      skill's preconditions in order to practice it where it's actually
      executable.

    The load-bearing identity is that plan cost is `sum(-log(competence))`, so
    minimizing it maximizes `prod(competence)` -- the paper's `J_task`, the
    probability a plan executes without replanning. That is exactly why the
    planner has to be cost-aware and optimal (`seq-opt-lmcut` via real Fast
    Downward, see `planning/fast_downward.py`), and why predicators' own built-in
    A* planner is not a substitute: it ignores per-operator costs entirely.

    Reference audit (vendor 5bd3f5bd and release 5c5307e):
    1. UCB reads all attempts by default, matching `_ground_op_hist`.
       `reproduce_predicators_practice_target_history=False` instead reads
       competence observations. `reproduce_predicators_skip_perfect` restores
       the reference's perfect-history gate; it remains off by default here.
    2. Outcomes are observed on the next policy call, or when the harness hands
       over the state a try produced: before a reset (`observe_environment_reset`)
       and, since 2026-11-13, when a practice session ends on a completed action
       (`observe_session_end`). Before that date a session's last try was never
       observed, so every session lost one observation; runs from before it are
       not reproducible on this code. A try cut part-way by the step budget is
       still not observed.
    3. The references disagree on competence observations. Vendor 5bd3f5bd
       observes non-exploration attempts once, random attempts never. The
       audited release observes every attempt once PLUS non-exploration attempts
       once again. `reproduce_predicators_double_observe=False` matches the
       vendor; True matches that release. Neither is universally "predicators".
    4. Both cache plans per task ID, refreshing with the scoring candidate's
       hypothetical costs, not baseline costs. Cache hits merely reprice the
       old plan. Both include up to five recent actual replanning tasks, keyed
       by deque position even after eviction. Scores are negative summed costs;
       only UCB mode divides by ALL distinct seen training tasks, not successful
       plans or the capped subset. The port uses retained Task object identity
       in lieu of dataset indices and clears explorer caches at end_cycle.
       The legacy recent-training subset remains the default; reference order
       requires `reproduce_predicators_seen_task_order=True`.

    **Asking for help is a real ground skill this Method's planner can select, not
    a harness-side wrapper.** The domain's own `SkillProvider` builds this mid-plan
    skill (see `plan_to`) and supplies its required cost, since both its effects and
    configuration belong to that domain. Providers that return `None` do not offer
    `ask_for_reset_cube_bin_only`.

    5. **Local extension, always on since 2026-11-08: human skills are scored.**
       Neither audited explorer defines human-reset skills or their outcome
       semantics. A human skill is first-class, judged like a robot skill -- did its
       promised effects hold afterwards -- and its competence is tracked by the same
       optimistic model, from the same prior, and planned the same way, at
       `-log(competence)` alone. It is never a practice target: the robot cannot
       practise the human. The port's earlier unscored, fixed-price human and its
       reset gate were removed (Josh, 2026-11-08): a reset's price is the
       environment's true cost, which EES does not know."""

    env: Environment
    skill_provider: SkillProvider
    seed: int = 0
    practice_groundings: Literal["observed", "all"] = "observed"
    max_practice_groundings: int = Field(default=10000, ge=1)
    ees_decision_log: Path | None = None

    # --- EES hyperparameters, defaulted to predicators'/the paper's own values ---
    # CFG.skill_competence_model_lookahead
    competence_lookahead: int = 1
    # CFG.active_sampler_explore_bonus / _use_ucb_bonus
    explore_bonus: float = 1e-1
    use_ucb_bonus: bool = True
    # CFG.active_sampler_explorer_planning_progress_max_tasks. The paper text says
    # "the 10 most recently seen tasks"; the reference code instead takes
    # `sorted(seen_idxs)[:10]` ("Don't randomize: would lead to noisy estimates").
    # By default this follows the text; `reproduce_predicators_seen_task_order`
    # follows the code. On Light Switch the two coincide in effect, since every task
    # differs only in the light's target value.
    planning_progress_max_tasks: int = 10
    # CFG.active_sampler_explorer_replan_frequency -- the paper: "cache last plan
    # per task, re-run planner once per 100 calls".
    replan_frequency: int = 100
    # CFG.active_sampler_learning_exploration_epsilon -- the paper: "epsilon-greedy
    # with epsilon = 0.5".
    exploration_epsilon: float = 0.5
    # A sampler-driven skill's outcomes condition its competence only from its first
    # success on (Josh, 2026-11-18): before any success the sampler is uniform search,
    # whose failure rate says nothing about the skill the robot will deploy.
    competence_after_first_success: bool = False
    # Refit a skill's sampler after each of its attempts, rather than only at the end
    # of a session (Josh, 2026-11-18), so practice inside one long session improves.
    refit_samplers_every_attempt: bool = False
    # CFG.active_sampler_learning_num_samples
    num_candidates: int = Field(default=100, gt=0)
    # Keep the original iid proposal distribution, conditioning only on the
    # domain's feasibility proofs. A finite limit also handles impossible states.
    max_proposals_per_candidate: int = Field(default=100, ge=1)
    # Beta(10, 1), the paper's stated initial-cycle prior.
    prior_alpha: float = 10.0
    prior_beta: float = 1.0
    # CFG.skill_competence_model_optimistic_{window,recency}_size. predicators'
    # settings.py default is 5 (Light Switch uses it); the paper's own
    # active_sampler_learning.yaml overrides both to 2 for the simulated Ball-Ring,
    # so a Ball-Ring run passes --competence-window-size 2 --competence-recency-size 2.
    competence_window_size: int = 5
    # Skill names that count as a practice try (episode). None: every skill with
    # learnable parameters, the default rule (`counts_as_try`).
    practice_try_skills: frozenset[str] | None = None
    # Skill name -> (competence mean, strength, rate mean, rate sd): deploy on each skill's
    # current competence, learning included (`--deploy-current-competence`).
    deploy_curve_priors: dict[str, tuple[float, float, float, float]] = Field(default_factory=dict)
    competence_recency_size: int = 5

    # False matches vendor 5bd3f5bd: one observation per non-exploration attempt.
    # True matches the audited release: every attempt once, non-exploration twice.
    # The references disagree; preserve the flag rather than silently choosing a
    # different observation algorithm based on a claim of universal fidelity.
    reproduce_predicators_double_observe: bool = False

    # A second, independent ablation switch (see deviation 1 above). predicators
    # computes the UCB `num_tries`/`total` from `_ground_op_hist`, appended on
    # *every* execution including epsilon-random ones
    # (`active_sampler_explorer.py:400`). This port instead reads the
    # competence model's history, which *excludes* random attempts -- correct for
    # competence (at epsilon=0.5 counting coin flips would make competence measure
    # how often a coin flip works), but that random-excluding history was then
    # reused for the UCB bookkeeping too, which predicators does not do.
    # Default TRUE (match predicators). ON, the UCB quantities read an
    # all-attempts history (greedy + random) matching `_ground_op_hist`, while
    # competence keeps reading its own clean random-excluding history unchanged. Two
    # separable decisions the port had accidentally coupled; turn OFF to ablate.
    reproduce_predicators_practice_target_history: bool = True
    # Kept default FALSE, and this is a *coupled* deviation, not an independent one.
    # ON, exploration (epsilon-greedy) fires only on the practice-target skill, greedy
    # for the prefix -- matching predicators (active_sampler_explorer.py fires its
    # exploration sampler only once next_practice_nsrt's preconditions hold). But
    # predicators pairs that with a HORIZON CAP on goal-pursuit (audit D7), which this
    # port lacks: our goal-pursuit is greedy and runs until the goal is achieved or
    # planning fails. Turning this ON alone deadlocks a goal-directed domain like Light
    # Switch -- a bad initial sampler can never achieve the goal greedily, so practice
    # (where the target would be explored) never begins. Our explore-EVERYTHING default
    # is what compensates for the missing horizon cap. So ON only faithfully matches
    # predicators together with a goal-pursuit horizon cap; on its own it is an ablation
    # that HELPS long multi-skill plans (Ball-Ring) but STARVES short goal-directed ones.
    reproduce_predicators_explore_target_only: bool = False
    # Default FALSE (the original behaviour, so earlier runs are unchanged). ON,
    # planning-progress scoring situates against the FIRST `planning_progress_max_tasks`
    # seen tasks instead of the most recent ones -- predicators'
    # `sorted(self._seen_train_task_idxs)[:max_num_tasks]`. This loop draws a
    # never-repeating train stream, so the lowest indices are the earliest seen.
    reproduce_predicators_seen_task_order: bool = False
    # Default FALSE (the original behaviour). ON restores predicators'
    # `active_sampler_explorer_skip_perfect` (default True there): a candidate whose
    # `measured_success_rate` is exactly 1.0 scores `-inf`. Like predicators, it stays
    # in the ranked candidate list, last, so it is still practiced when every finite
    # candidate is unreachable. The rate reads the all-attempts history when
    # `reproduce_predicators_practice_target_history` is on (predicators'
    # `_ground_op_hist`), else the random-excluding competence history.
    reproduce_predicators_skip_perfect: bool = False
    # Default FALSE (the original behaviour: when no practice candidate is reachable,
    # execute one random applicable skill and go back to scoring next step). ON matches
    # predicators' `_option_policy` for...else ("No reachable goal found. Switching to
    # random exploration."): the episode switches to random mode for the rest of the
    # period. Each random step is a uniformly chosen *initiable* ground skill (its
    # symbolic preconditions hold) with parameters from one accepted draw of the
    # domain's proposal, and is NOT flagged as exploration -- predicators returns the
    # random option with indicator False -- so its outcome updates competence and
    # becomes sampler training data. Nothing initiable ends the session, as before.
    # A failed goal-phase plan triggers it too, as in predicators, whose for...else
    # covers the assigned-task goal as well -- see `goal_failure_enters_random_mode`,
    # which a subclass can decline.
    reproduce_predicators_random_when_stranded: bool = False
    # The always-ask reset wrapper (`--always-ask-reset`): when set, a human full reset
    # to a freshly sampled start state is forced after every skill with continuous
    # parameters, and whenever the goal is unreachable without a human. The planner --
    # EES's, or a subclass's -- still chooses every robot action; see
    # `always_ask_reset.py`.
    always_ask_reset: AlwaysAskReset | None = None
    # `--curve-controlled-sampler` (Josh, 2026-11-25): an oracle control. For every
    # skill it has measured regions for, it draws the parameters in place of the
    # learned sampler and its epsilon exploration, at practice and at test. None (off)
    # leaves every draw, and the deployment snapshot, as they were.
    curve_controlled_sampler: CurveControlledSampler | None = None
    # Local extension, off by default (`--ees-preview-test-goals`): the test-task
    # distribution's goals, told to EES before practice. At the first practice period
    # each becomes a seen task from that period's initial abstract state, pinned so the
    # recency window never evicts it, and every robot ground skill on its plan gets a
    # competence model -- so under `practice_groundings="observed"` it is a practice
    # candidate from the start, with the same prior any first execution would give it.
    # Exists because a domain whose training tasks all share one goal (the kitchen's
    # practice always delivers `requested_count`) otherwise never plans, and so never
    # scores, the skills only the other test goals use. With it on, planning progress
    # scores against these pinned goals and the replanning tasks only, never the seen
    # training tasks (an approved deviation from predicators, 2026-11-04): a training
    # stream that always delivers one would otherwise outweigh the three test goals,
    # which Curtis's and Expectimax's fixed deployment plans already weigh equally. The
    # UCB denominator is then the number of tasks scored. Each goal is held by name,
    # `(predicate, object names)` per atom (see `named_goal`), because every field is
    # pickled into the deployment snapshot and a domain's predicates need not pickle.
    preview_test_goals: tuple[tuple[tuple[str, tuple[str, ...]], ...], ...] = ()

    # predicators' `CFG.horizon`, read by active_sampler_explorer as
    # `assigned_task_horizon`: how many skills it will spend pursuing the assigned
    # train task's goal before giving up and practicing for the rest of the period
    # (explorer lines 191-198 -- decrement per skill, and at <= 0 mark the assigned
    # task finished and force a replan). This port originally had no such cap: its
    # goal phase ran until the goal was achieved or planning failed.
    #
    # This is the OTHER HALF of reproduce_predicators_explore_target_only's coupling
    # (see that field). Target-only exploration is only sensible once goal-pursuit is
    # bounded -- uncapped, a greedy goal phase can eat the whole period, so practice,
    # the only place exploration would then fire, never starts. Measured: scope alone
    # did not close the gap to predicators on Ball-Ring, and deadlocks Light Switch.
    #
    # No single faithful default exists because predicators sets this PER ENVIRONMENT
    # rather than globally (`ball_and_cup_sticky_table: horizon: 8`, `grid_row:
    # grid_row_num_cells + 2`, defaulting to 100). So None keeps this port's original
    # uncapped behavior, and a Ball-Ring run passes --goal-pursuit-horizon 8 to match
    # the paper's own config for that domain.
    goal_pursuit_horizon: int | None = Field(default=None, ge=0)
    # WHICH practice periods run that goal phase at all -- predicators'
    # `ActiveSamplerLearningApproach._create_explorer`:
    #
    #     pursue_task_goal_first = (cycle < init_cycles_to_pursue_goal) or (cycle % n == 0)
    #
    # with `CFG.active_sampler_learning_init_cycles_to_pursue_goal` (default 1) and
    # `CFG.active_sampler_learning_explore_pursue_goal_interval` (default 5; the paper's
    # yaml overrides it to 1 for both grid_row and ball_and_cup_sticky_table). A
    # non-pursuing period starts in practice, spending none of the horizon. Interval 1
    # pursues every period, which is this port's original behaviour and so the default.
    # Periods are counted by `get_practice_policy` calls, 0-based, matching
    # `_online_learning_cycle`. Ported from 46379575, which counted in `end_cycle`
    # instead; the practice loop calls the two once each per cycle.
    goal_pursuit_init_cycles: int = Field(default=1, ge=0)
    goal_pursuit_interval: int = Field(default=1, ge=1)
    planning_timeout: float = 10.0
    # --record-sampler-draws' recorder, or None (the default, and what keeps every
    # unrecorded run byte-identical). A pure observer: it is written to and never read
    # from, so no branch, no RNG draw and no planner call depends on it. See
    # hitl_pmp/sampler_draws.py.
    draw_recorder: SamplerDrawRecorder | None = None
    # Two reasons for 10000 over the old default of 1000, neither of which is a score
    # comparison:
    #
    # 1. STRUCTURAL. 1000 sits below `n_iter_no_change = 5000`, so the early-stopping
    #    branch in MlpBinaryClassifier._fit provably never fired -- not rarely, never.
    #    Every refit ran exactly 1000 full-batch steps whether or not the loss had
    #    stopped moving, making a mechanism ported from predicators dead code.
    # 2. IT IS PREDICATORS' OWN DEFAULT. `predicators/settings.py` L572 sets
    #    `sampler_mlp_classifier_max_itr = 10000`. The paper's launch configs override
    #    it to 100000 (`scripts/configs/active_sampler_learning.yaml` L112), which is
    #    why 100000 is the number this codebase used to contrast against -- but the
    #    library default a caller gets without a config is 10000, so matching the
    #    reference argues for exactly this value.
    #
    # The Ball-Ring sweep is consistent with 10000 but does NOT establish it as an
    # optimum, and is deliberately not the justification. Endpoints, 10 seeds/arm
    # (docs/experiment-logs/2026-08-03-ballring-iters.md): 1000 -> 83.0% +- 22.1,
    # 3000 -> 90.0 +- 28.3, 10000 -> 99.0 +- 3.2, 30000 -> 91.0 +- 12.0,
    # 100000 -> 89.0 +- 16.0. The point estimates trace an inverted U, but NO pairwise
    # difference is significant at n=10 (paired, vs 10000: 1000 p=0.057, 30000 p=0.070,
    # 100000 p=0.085, 3000 p=0.350). Resolving any of those pairs needs ~19-23 seeds.
    # Do not cite this sweep as having established an optimum.
    #
    # Running at the paper config's 100000 reproduces predicators' own score
    # (89.0 +- 16.0 against its 91.0 +- 12.0) -- a positive control on the port.
    sampler_max_train_iters: int = 10000
    # Opt-in (Josh, 2026-11-15): learn competence only from the sampler's informed picks.
    # An uninformative pick made before the sampler's first success (no success yet to
    # learn from, so a uniform draw; `picked_before_sampler_success`) is skipped rather
    # than observed, but still counts as a try. One from an all-success fit counts
    # (coordinator for Josh, 2026-11-24). Off reproduces every earlier run.
    competence_from_informed_only: bool = False

    _practice_accounting: PracticeAccounting | None = PrivateAttr(default=None)
    _execution_ground_skill: GroundSkill | None = PrivateAttr(default=None)
    _rng: np.random.Generator = PrivateAttr()
    _competence_models: dict[GroundSkill, OptimisticSkillCompetenceModel] = PrivateAttr()
    _possible_practice_groundings: tuple[GroundSkill, ...] | None = PrivateAttr(default=None)
    # Per ground skill, one bool per execution regardless of the epsilon-greedy
    # random branch -- predicators' `_ground_op_hist`. Only consulted when
    # `reproduce_predicators_practice_target_history` is on; competence always reads
    # its own random-excluding history in `_competence_models` instead.
    _all_attempt_outcomes: dict[GroundSkill, list[bool]] = PrivateAttr()
    # Names of the skills that have succeeded at least once in practice.
    _succeeded_skills: set[str] = PrivateAttr(default_factory=set)
    _samplers: dict[str, LearnedSkillSampler] = PrivateAttr()
    # (init_atoms, goal) for each task EES has been handed, newest last.
    _seen_tasks: list[tuple[frozenset[GroundAtom], frozenset[GroundAtom]]] = PrivateAttr()
    # `preview_test_goals` as seen tasks, once registered; never windowed.
    _preview_tasks: list[tuple[frozenset[GroundAtom], frozenset[GroundAtom]]] = PrivateAttr(
        default_factory=list
    )
    _seen_training_tasks: dict[int, Task] = PrivateAttr(default_factory=dict)
    _replanning_tasks: deque[tuple[frozenset[GroundAtom], frozenset[GroundAtom]]] = PrivateAttr(
        default_factory=lambda: deque(maxlen=5)
    )
    _task_plan_cache: dict[tuple[str, int], list[GroundSkill] | None] = PrivateAttr(
        default_factory=dict
    )
    _task_plan_calls_since_replan: dict[tuple[str, int], int] = PrivateAttr(default_factory=dict)
    _last_cache_refreshes: int = PrivateAttr(default=0)
    _cached_plans: list[list[GroundSkill]] = PrivateAttr()
    _score_calls: int = PrivateAttr()
    # Cumulative over the run. The failure counter is incremented in plan_to's own
    # except-clause, so no catch site can be the one that forgets; the attempt counter
    # is its mandatory denominator. Surfaced as a pair through
    # Method.planning_outcomes into stats.json.
    _planning_failures: int = PrivateAttr()
    _planning_attempts: int = PrivateAttr()
    # Cumulative per LIFTED skill name -- the unit one sampler is fitted per. Surfaced
    # through Method.practice_outcomes into stats.json, which is what makes "the sampler
    # was starved" and "the sampler cannot fit what it has" separable from a run's own
    # output rather than only from a bespoke per-domain collector script.
    _practice_tallies: dict[str, SkillPracticeTally] = PrivateAttr()
    # The same, for practice-target *decisions* rather than executions. A second dict
    # rather than more fields on the first, because the two are counted at different
    # places and one skill can have a large entry here and none there (a candidate that
    # is always outranked is never executed) or the reverse (a prefix step is executed
    # constantly and never chosen). See PracticeTargetTally.
    _practice_target_tallies: dict[str, PracticeTargetTally] = PrivateAttr()
    # Scoped to this Method instance, so it lives exactly as long as one run and is
    # never shared between runs, processes, or tests. See `plan_to`.
    _translation_cache: TranslationCache = PrivateAttr()
    # The practice episode currently in flight, so observe_environment_reset can
    # settle its unobserved skill before the harness discards the state that would
    # have judged it. None until the first practice period, and never an
    # *evaluation* episode: those observe nothing at all.
    _practice_episode: "_EesEpisode | None" = PrivateAttr()
    # Ground actions whose parameter pool starved (0 accepted proposals) at a
    # symbolic state, keyed by that state. Scoped to one practice session: cleared
    # in get_practice_policy, never during evaluation. Exists so an exhausted
    # sampler *deselects* the action and the planner chooses again, instead of
    # ending the session -- the 2026-09-22 robot-side validation run lost nine of
    # ten practice cycles at 0 actions to exactly that (a fixed 2.5 m standoff made
    # every robot-side toss proposal infeasible, and each starvation raised
    # InteractionComplete).
    _starved_pools: dict[frozenset[GroundAtom], set[GroundSkill]] = PrivateAttr()
    # Control steps the host measured for the robot skill dispatched last, or None when
    # none was reported since that dispatch (any harness but the step protocol).
    _dispatched_skill_steps: int | None = PrivateAttr(default=None)
    # Practice periods started so far; the cycle index the goal-pursuit schedule reads.
    _practice_periods: int = PrivateAttr()
    # One competence model per human ground skill, kept
    # apart from `_competence_models` so a human skill is never a practice candidate
    # and never enters the UCB totals; and the dispatched human skill awaiting its
    # outcome, with the atoms it started from.
    _human_competence_models: dict[GroundSkill, OptimisticSkillCompetenceModel] = PrivateAttr()
    _pending_human_skill: GroundSkill | None = PrivateAttr()
    _pending_human_before_atoms: frozenset[GroundAtom] = PrivateAttr()

    def model_post_init(self, __context: object) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._competence_models = {}
        self._all_attempt_outcomes = {}
        self._samplers = {}
        self._seen_tasks = []
        self._cached_plans = []
        self._score_calls = 0
        self._planning_failures = 0
        self._planning_attempts = 0
        self._practice_tallies = {}
        self._practice_target_tallies = {}
        self._translation_cache = TranslationCache()
        self._practice_episode = None
        self._starved_pools = {}
        self._practice_periods = 0
        self._human_competence_models = {}
        self._pending_human_skill = None
        self._pending_human_before_atoms = frozenset()

    # ------------------------------------------------------------------ domain

    def skills(self) -> tuple[Skill, ...]:
        """This domain's lifted skills (e.g. Light Switch's four, including the
        deliberately impossible JumpToLight -- EES is supposed to *discover* it never
        works). Delegated to the injected SkillProvider so EES is domain-agnostic."""
        return self.skill_provider.skills()

    def predicates(self) -> tuple[Predicate, ...]:
        return self.skill_provider.predicates()

    def types(self) -> tuple[Type, ...]:
        return self.skill_provider.types()

    def objects(self) -> tuple[Object, ...]:
        return self.skill_provider.objects()

    def abstract_state(self, *, state: State) -> frozenset[GroundAtom]:
        return SkillGrounder.abstract_state(
            state=state, objects=self.objects(), predicates=self.predicates()
        )

    # ------------------------------------------------------- estimate (competence)

    def _new_competence_model(self) -> OptimisticSkillCompetenceModel:
        return OptimisticSkillCompetenceModel(
            alpha=self.prior_alpha,
            beta=self.prior_beta,
            window_size=self.competence_window_size,
            recency_size=self.competence_recency_size,
        )

    def human_competence_model(
        self, *, ground_skill: GroundSkill
    ) -> OptimisticSkillCompetenceModel:
        """The human skill's competence: the same model
        and prior as a robot skill's, held apart from the practice candidates."""
        if ground_skill not in self._human_competence_models:
            self._human_competence_models[ground_skill] = self._new_competence_model()
        return self._human_competence_models[ground_skill]

    def human_skill_competence(self, *, ground_skill: GroundSkill) -> float:
        return self.human_competence_model(ground_skill=ground_skill).get_current_competence()

    def human_skill_cost(self, *, ground_skill: GroundSkill) -> float:
        """The plan cost of a human skill: `-log(competence)` alone, exactly as a robot
        skill is priced. A plan's cost is its chance of failing; what a skill costs to
        execute is not something EES estimates (Josh, 2026-11-08)."""
        return -math.log(max(self.human_skill_competence(ground_skill=ground_skill), 1e-12))

    def learns_from_human_outcome(self, *, ground_skill: GroundSkill) -> bool:
        """Whether a human skill's outcome updates its competence estimate: always, here."""
        del ground_skill
        return True

    def record_human_skill_dispatch(
        self, *, ground_skill: GroundSkill, before_atoms: frozenset[GroundAtom]
    ) -> None:
        """Remember a dispatched human skill so `observe_help_granted` can score it."""
        self._pending_human_skill = ground_skill
        self._pending_human_before_atoms = before_atoms

    def competence_model(self, *, ground_skill: GroundSkill) -> OptimisticSkillCompetenceModel:
        """Lazily created per ground skill, so the candidate set is exactly "every
        ground skill ever executed" -- predicators keys `_ground_op_hist` the same
        way, which matters because the number of *possible* groundings is
        quadratic in grid_size while the number ever tried stays small."""
        if ground_skill not in self._competence_models:
            self._competence_models[ground_skill] = self._new_competence_model()
        return self._competence_models[ground_skill]

    def forecast_competence_gain(self, *, ground_skill: GroundSkill) -> float:
        """The optimistic improvement one lookahead of practice predicts. Scoring adds it
        back to the current competence rather than reading the prediction directly; the
        two agree up to floating-point rounding, and the sum is the form every run since
        practice-grounding scope was introduced has used."""
        model = self.competence_model(ground_skill=ground_skill)
        return (
            model.predict_competence(num_additional_data=self.competence_lookahead)
            - model.get_current_competence()
        )

    def all_practice_groundings(self) -> tuple[GroundSkill, ...]:
        if self._possible_practice_groundings is None:
            grounds: list[GroundSkill] = []
            for skill in self.skills():
                slots = [
                    [obj for obj in self.objects() if obj.type == variable.type]
                    for variable in skill.parameters
                ]
                for objects in itertools.product(*slots):
                    if len(grounds) >= self.max_practice_groundings:
                        raise ValueError("practice grounding enumeration exceeds configured limit")
                    grounds.append(GroundSkill(skill=skill, objects=tuple(objects)))
            self._possible_practice_groundings = tuple(grounds)
        return self._possible_practice_groundings

    def practice_candidates(self) -> list[GroundSkill]:
        if self.practice_groundings == "all":
            return list(self.all_practice_groundings())
        return list(self._competence_models)

    def _uses_ees_selector(self) -> bool:
        """Scope EES-only behavior to the existing EES selection implementation.

        DP overrides select_skill_to_practice and retains its own training-task
        bookkeeping and end-cycle refresh. This
        boundary avoids changing DP or adding a shared configuration switch.
        """
        return type(self).select_skill_to_practice is EesMethod.select_skill_to_practice

    def observe_outcome(
        self,
        *,
        ground_skill: GroundSkill,
        success: bool,
        was_random_exploration: bool = False,
        was_uninformative: bool = False,
    ) -> None:
        """Records one practice outcome against a skill's competence model.

        An epsilon-greedy *random* attempt is not recorded: at the paper's
        epsilon = 0.5 half of all attempts are coin flips by construction, so
        counting them would make competence measure how often a coin flip works
        rather than how good the skill is when the robot actually tries. The
        sampler's own training data keeps those attempts regardless -- a
        deliberately random parameter that failed is exactly the negative example
        the classifier needs.

        That is vendor 5bd3f5bd's control flow. The audited release additionally
        observes every attempt once, reproduced by `reproduce_predicators_double_observe`.

        Independently of competence, every execution is recorded (greedy *and*
        random) into `_all_attempt_outcomes` -- predicators' `_ground_op_hist`.
        UCB reads it only when `reproduce_predicators_practice_target_history`
        is on.
        """
        self._all_attempt_outcomes.setdefault(ground_skill, []).append(success)
        if self.before_first_success(ground_skill=ground_skill, success=success):
            return
        self.record_competence_outcome(
            model=self.competence_model(ground_skill=ground_skill),
            success=success,
            was_random_exploration=was_random_exploration,
            was_uninformative=was_uninformative,
        )

    def picked_before_sampler_success(
        self, *, skill_name: str, consultation: SamplerConsultation
    ) -> bool:
        """Whether a pick was a uniform draw made while its sampler had no success to
        learn from (unfitted, or fitted on failures alone): what
        `competence_from_informed_only` keeps out of competence. An UNINFORMATIVE pick
        from a fit that has seen a success -- a skill that has never failed, whose
        one-class fit ties every candidate at 1.0 -- is evidence and counts."""
        if consultation is not SamplerConsultation.UNINFORMATIVE:
            return False
        sampler = self._samplers.get(skill_name)
        return sampler is None or not sampler.fitted_with_success

    def record_competence_outcome(
        self,
        *,
        model: OptimisticSkillCompetenceModel,
        success: bool,
        was_random_exploration: bool,
        was_uninformative: bool,
    ) -> None:
        """What one outcome does to the competence model (see `observe_outcome`)."""
        if self.competence_from_informed_only and was_uninformative and not was_random_exploration:
            model.skip_try()
            return
        if self.reproduce_predicators_double_observe:
            model.observe(success=success)
            if not was_random_exploration:
                model.observe(success=success)
            return
        if not was_random_exploration:
            model.observe(success=success)

    def before_first_success(self, *, ground_skill: GroundSkill, success: bool) -> bool:
        """Note this outcome, and whether `competence_after_first_success` keeps it out
        of competence: a failure of a skill with parameters that has never succeeded.
        The first success itself is evidence."""
        excluded = self.excluded_before_first_success(ground_skill=ground_skill, success=success)
        if success:
            self._succeeded_skills.add(ground_skill.skill.name)
        return excluded

    def excluded_before_first_success(self, *, ground_skill: GroundSkill, success: bool) -> bool:
        """`before_first_success`'s answer, without noting the outcome."""
        return (
            self.competence_after_first_success
            and ground_skill.skill.param_dim > 0
            and not success
            and ground_skill.skill.name not in self._succeeded_skills
        )

    def total_observations(self) -> int:
        return sum(model.num_observations for model in self._competence_models.values())

    def configure_practice_accounting(self, *, accounting: PracticeAccounting) -> None:
        self._practice_accounting = accounting

    def practice_action_cost(self, *, ground_skill: GroundSkill) -> float:
        """A human skill's price: the practice-cost file's charge for its name."""
        accounting = self._practice_accounting
        if accounting is None:
            raise RuntimeError(
                f"{ground_skill.skill.name} is priced only by a practice-cost file; run "
                "under the step protocol with --practice-cost-config"
            )
        name = self.skill_provider.human_skill_name(ground_skill=ground_skill)
        assert name is not None, f"{ground_skill} is a human skill without a name"
        return accounting.costs.human_weight * accounting.human_charge(skill=name).cost

    def record_action_cost(self, *, ground_skill: GroundSkill) -> None:
        self._execution_ground_skill = ground_skill
        self._dispatched_skill_steps = None

    def practice_episode_dispatched(self) -> bool:
        # Every practice action is recorded by `record_action_cost` as it is dispatched.
        dispatched = self._execution_ground_skill
        return dispatched is not None and EesMethod.counts_as_try(
            ground_skill=dispatched, try_skills=self.practice_try_skills
        )

    @staticmethod
    def counts_as_try(*, ground_skill: Any, try_skills: frozenset[str] | None) -> bool:
        """A try of a skill named in `try_skills`, or, when none are named, of any skill
        with learnable parameters."""
        if try_skills is not None:
            return ground_skill.skill.name in try_skills
        return ground_skill.skill.param_dim > 0

    def observe_execution_cost(self, *, cost: float, steps: int, complete: bool) -> None:
        """Receive host-measured execution cost independently of outcome learning. The
        step count is kept only to recognize a refusal (see `observe_refusal`)."""
        del cost, complete
        self._dispatched_skill_steps = steps

    def observe_refusal(
        self,
        *,
        ground_skill: GroundSkill,
        before_atoms: frozenset[GroundAtom],
        after_atoms: frozenset[GroundAtom],
    ) -> None:
        """A robot skill that ran 0 control steps and left the state unchanged refused:
        it is not applicable from `before_atoms`, so deselect it there for the rest of
        the session, exactly like a starved parameter pool. Without this, EES scored the
        refusal as an ordinary failure whose forecast gain stayed the top practice score,
        and redispatched it from the same stuck state for whole sessions (Della, EES
        p=0.5 seed 0, 2026-11-06). Its competence observation is left unchanged.

        EES's own selector only: DP and the belief-space planners choose differently."""
        if (
            self._uses_ees_selector()
            and self._dispatched_skill_steps == 0
            and after_atoms == before_atoms
        ):
            self.record_starved_parameter_pool(ground_skill=ground_skill, true_atoms=before_atoms)

    def current_competences(self) -> dict[GroundSkill, float]:
        """Every already-instantiated ground skill's `get_current_competence()` --
        the same posterior mean `skill_costs()` derives `-log(...)` from, and so
        exactly what this Method's own planning currently believes. Read by
        method_runner.py's --record-skill-competence sidecar at every evaluation
        checkpoint; see Method.current_competences for why this is a live read
        rather than a cumulative counter.

        Only ground skills already in `self._competence_models` -- a ground skill
        never executed has no model to report, mirroring `skill_costs()`'s own
        iteration and `competence_model()`'s lazy creation (it makes one only when a
        ground skill is actually consulted, never speculatively for every possible
        grounding)."""
        return {
            ground_skill: model.get_current_competence()
            for ground_skill, model in (
                *self._competence_models.items(),
                *self._human_competence_models.items(),
            )
        }

    def practice_target_num_tries(self, *, ground_skill: GroundSkill) -> int:
        """The per-skill trial count the UCB bonus reasons about. Reads the
        all-attempts (`_ground_op_hist`) history when
        `reproduce_predicators_practice_target_history` is on, else the competence
        history (which excludes epsilon-random attempts)."""
        if self.reproduce_predicators_practice_target_history:
            return len(self._all_attempt_outcomes.get(ground_skill, []))
        return self.competence_model(ground_skill=ground_skill).num_observations

    def practice_target_total_tries(self) -> int:
        """The UCB `total` across all skills, matching whichever per-skill history
        `practice_target_num_tries` reads."""
        if self.reproduce_predicators_practice_target_history:
            return sum(len(outcomes) for outcomes in self._all_attempt_outcomes.values())
        return self.total_observations()

    def measured_success_rate(self, *, ground_skill: GroundSkill) -> float:
        """Raw (prior-free) success fraction -- deliberately not the posterior
        mean, which can never reach exactly 1.0 under a Beta prior. Consulted by
        `score_ground_skill` only under `reproduce_predicators_skip_perfect`
        (predicators' `skip_perfect` gate); otherwise a diagnostic other code reads
        directly. Reads the all-attempts
        (`_ground_op_hist`) history when
        `reproduce_predicators_practice_target_history` is on, else the competence
        history (which excludes epsilon-random attempts)."""
        if self.reproduce_predicators_practice_target_history:
            outcomes: list[bool] = self._all_attempt_outcomes.get(ground_skill, [])
        else:
            model = self.competence_model(ground_skill=ground_skill)
            outcomes = [outcome for cycle in model.cycle_observations for outcome in cycle]
        if not outcomes:
            return 0.0
        return sum(outcomes) / len(outcomes)

    # ------------------------------------------------------------------- costs

    def default_cost(self) -> float:
        """`-log` of the Beta(alpha, beta) prior mean: the cost assigned to a
        ground skill that has never been executed, so it is neither optimistically
        free nor pessimistically impossible."""
        return -math.log(self.prior_alpha / (self.prior_alpha + self.prior_beta))

    def skill_costs(self) -> dict[GroundSkill, float]:
        """`-log(competence)` per ground skill: summing these over a plan and
        minimizing is exactly maximizing the product of competences."""
        grounds = (
            self.all_practice_groundings()
            if self.practice_groundings == "all"
            else tuple(self._competence_models)
        )
        return {
            ground: -math.log(
                max(self.competence_model(ground_skill=ground).get_current_competence(), 1e-12)
            )
            for ground in grounds
        }

    # ---------------------------------------------------------------- planning

    def plan_to(
        self,
        *,
        init_atoms: frozenset[GroundAtom],
        goal: frozenset[GroundAtom],
        costs: dict[GroundSkill, float],
        practicing: bool = False,
    ) -> list[GroundSkill]:
        """`costs` changes nearly every call; `init_atoms`/`goal` repeat heavily, so
        this uses a per-run `TranslationCache` (costs are patched post-translation,
        so caching can't change the plan).

        During practice, each provider-supplied human reset is added to
        `skills`/`ground_skill_costs` at `-log(competence)`, like a robot skill.
        `practicing` defaults to False, so a robot being scored must
        never get to ask a human for help, so `get_task_policy`'s evaluation
        episodes (`practicing=False`, unlike `get_practice_policy`'s) and
        `refresh_planning_progress_plans`' speculative scoring pass (never a real
        dispatch -- see that method) both withhold it, regardless of how affordable
        the reset is. Unlike the deleted `ask_for_reset_task_initial`/
        `ask_for_reset_random_task`, this skill's effects don't depend on
        per-episode state, so `practicing` -- not a per-episode `task_initial_atoms`
        -- is the only thing this needs.

        Fast Downward's cost minimisation alone chooses between a reset and a
        reset-free route, so a robot with no reset-free plan resets rather than staying
        stuck."""
        skills = self.skills()
        ground_skill_costs = costs
        resets = self.offered_partial_resets() if practicing else ()
        if resets:
            # One lifted skill per kind of human reset the domain offers.
            skills = (*skills, *dict.fromkeys(g.skill for g in resets))
            ground_skill_costs = {
                **ground_skill_costs,
                **{ground: self.human_skill_cost(ground_skill=ground) for ground in resets},
            }
        return self._plan_or_raise(
            skills=skills, init_atoms=init_atoms, goal=goal, ground_skill_costs=ground_skill_costs
        )

    def _plan_or_raise(
        self,
        *,
        skills: tuple[Skill, ...],
        init_atoms: frozenset[GroundAtom],
        goal: frozenset[GroundAtom],
        ground_skill_costs: dict[GroundSkill, float],
    ) -> list[GroundSkill]:
        """The sole place `plan_to` asks the planner for something; each call counts as
        a real ask (`planning_outcomes` cares about FastDownward invocations)."""
        self._planning_attempts += 1
        try:
            return FastDownwardPlanner.plan(
                skills=skills,
                predicates=self.predicates(),
                types=self.types(),
                objects=self.objects(),
                init_atoms=init_atoms,
                goal=goal,
                ground_skill_costs=ground_skill_costs,
                default_cost=self.default_cost(),
                timeout=self.planning_timeout,
                translation_cache=self._translation_cache,
            )
        except PlanningFailure:
            # Counted HERE rather than at each of `plan_to`'s own callers, so that no
            # catch site -- present or future -- can be the one that forgets. This
            # makes the counted quantity exactly "asked the planner for a plan and got
            # none", with no judgement about which asks matter.
            #
            # That deliberately includes refresh_planning_progress_plans' scoring
            # pass and _practice_plan's per-candidate loop, where a failure is routine
            # and simply drops that task or candidate. Including them keeps the
            # definition one sentence long, and the failure mode this exists to catch
            # inflates every caller at once anyway: when the PDDL itself is malformed,
            # nothing plans. It is also exactly why the attempt count above is
            # mandatory -- against a speculative workload, a bare failure count says
            # nothing.
            self._planning_failures += 1
            raise

    def planning_outcomes(self) -> tuple[int, int]:
        """(failures, attempts), cumulative over the run; method_runner.py differences
        them per window. See Method.planning_outcomes and plan_to for what is counted."""
        return (self._planning_failures, self._planning_attempts)

    # ------------------------------------------------------- practice bookkeeping

    def record_practice_attempt(
        self, *, skill_name: str, success: bool, consultation: SamplerConsultation
    ) -> None:
        """Tally one observed practice execution against its lifted skill.

        Called from `_EesEpisode.observe_pending`, the single point at which an outcome
        becomes known, right beside the `observe_outcome` call that feeds the competence
        model and the `observe_sampler_outcome` call that feeds the classifier -- so
        every attempt those two see is an attempt this counts, exactly once.

        Kept off `observe_outcome`'s own signature deliberately. That method is a
        documented extension point (a skill-trace script overrides it), and a
        subclass's override would silently drop a new keyword,
        leaving every traced run misreported. The classification also is not
        `observe_outcome`'s business: competence keys on `was_random` alone.

        `consultation` is `SamplerChoice.consultation` carried through
        `_SkillAttempt.consultation`, or `NO_SAMPLER` for a skill with no continuous
        parameters. It replaces the `was_random`/`was_informed` pair, which could not
        express the difference between "no sampler was ever consultable" and "consulted
        and could not discriminate" -- both were `(False, False)`. See
        `SamplerConsultation` for why those two needed telling apart."""
        self._practice_tallies[skill_name] = self._practice_tallies.get(
            skill_name, SkillPracticeTally()
        ).with_attempt(success=success, consultation=consultation)
        curve = self.curve_controlled_sampler
        if (
            curve is not None
            and consultation is not SamplerConsultation.NO_SAMPLER
            and curve.controls(name=skill_name)
            and self.execution_counts_as_curve_try()
        ):
            curve.record_try(name=skill_name)

    def execution_counts_as_curve_try(self) -> bool:
        """Whether the execution just observed advances `--curve-controlled-sampler`'s n.
        Exactly the executions that train their skill, unless a subclass says otherwise."""
        return self.execution_trains_skill()

    def execution_trains_skill(self) -> bool:
        """Whether the execution just observed is a try of its own skill, as the toy's
        `execution_trains` has it. Every practice execution is, unless a subclass runs
        some skills only as setup (DP)."""
        return True

    def practice_outcomes(self) -> dict[str, SkillPracticeTally]:
        """Per lifted skill, cumulative over the run; method_runner.py differences them
        per window. See Method.practice_outcomes and record_practice_attempt.

        A copy, so a caller holding last cycle's reading to difference against cannot
        have it mutated underneath by the next practice step."""
        return dict(self._practice_tallies)

    def record_practice_target(self, *, name: str, field: str) -> None:
        """Tally one practice-target decision against its lifted skill.

        Pure observation: every call site sits beside a decision the surrounding code
        has already made and reads a value it has already computed, so no branch, no
        RNG draw and no planner call depends on this. That is the whole contract --
        this landed as an audit of EES, not a change to it.

        Dispatched on a field name rather than four call-site-specific methods because
        the four `with_*` builders differ only in which counter they bump, and a
        four-way switch at each site would be the same dispatch written out longer."""
        tally = self._practice_target_tallies.get(name, PracticeTargetTally())
        builder = {
            "scored": tally.with_scored,
            "declined_perfect": tally.with_declined_perfect,
            "selected": tally.with_selected,
            "unreachable": tally.with_unreachable,
        }[field]
        self._practice_target_tallies[name] = builder()

    def record_starved_parameter_pool(
        self, *, ground_skill: GroundSkill, true_atoms: frozenset[GroundAtom]
    ) -> None:
        """Deselect `ground_skill` at `true_atoms` for the rest of this practice
        session: its candidate pool just starved (0 accepted proposals), so
        dispatching it again from the same symbolic state would only starve again.
        Keyed by the pair, not the action alone -- a pool's feasibility depends on
        the geometry the symbolic state stands for, and a reset that changes the
        state may make the same action feasible."""
        self._starved_pools.setdefault(true_atoms, set()).add(ground_skill)

    def clear_starved_parameter_pools(self) -> None:
        """Forget every starvation: the geometry they were evidence about has moved."""
        self._starved_pools.clear()

    def observe_help_granted(self, *, state: State) -> None:
        """A movables reset re-placed the cube and bin, so the starved pools recorded
        at the old placement no longer describe the scene. The human skill is also
        scored here, like a robot skill:
        a success exactly when its promised effects hold in `state`."""
        self.clear_starved_parameter_pools()
        human = self._pending_human_skill
        if human is None:
            return
        before = self._pending_human_before_atoms
        self._pending_human_skill = None
        self._pending_human_before_atoms = frozenset()
        after = self.abstract_state(state=state)
        success = human.expected_add_effects(before_atoms=before) <= after
        self.record_practice_attempt(
            skill_name=human.skill.name,
            success=success,
            consultation=SamplerConsultation.NO_SAMPLER,
        )
        if self.learns_from_human_outcome(ground_skill=human):
            self.human_competence_model(ground_skill=human).observe(success=success)
        self.observe_symbolic_transition(
            ground_skill=human,
            before_atoms=before,
            after_atoms=after,
            success=success,
            was_random_exploration=False,
        )

    def starved_ground_skills(self, *, true_atoms: frozenset[GroundAtom]) -> frozenset[GroundSkill]:
        return frozenset(self._starved_pools.get(true_atoms, set()))

    def practice_target_outcomes(self) -> dict[str, PracticeTargetTally]:
        """Per lifted skill, cumulative over the run; method_runner.py differences them
        per window. See Method.practice_target_outcomes and PracticeTargetTally.

        A copy, for the same reason `practice_outcomes` returns one."""
        return dict(self._practice_target_tallies)

    def record_seen_task(
        self, *, init_atoms: frozenset[GroundAtom], goal: frozenset[GroundAtom]
    ) -> None:
        """The empirical task distribution EES situates against -- the paper's
        `J_tasks` expectation is taken over the tasks actually seen, not over some
        assumed prior."""
        self._seen_tasks.append((init_atoms, goal))

    def _record_training_task(self, *, task: Task) -> None:
        """Retain identity, not abstract-state equality, as the local train index.

        The task API supplies no reference-style dataset index. Keeping the Task
        alive prevents object-id reuse and counts repeated policies for that same
        Task only once, without merging distinct geometries or equal task draws.
        """
        if id(task) not in self._seen_training_tasks:
            self._seen_training_tasks[id(task)] = task
            self.record_seen_task(
                init_atoms=self.abstract_state(state=task.initial_state), goal=task.goal.atoms
            )

    @staticmethod
    def named_goal(*, goal: frozenset[GroundAtom]) -> tuple[tuple[str, tuple[str, ...]], ...]:
        return tuple(
            sorted((atom.predicate.name, tuple(obj.name for obj in atom.objects)) for atom in goal)
        )

    def _register_preview_tasks(self, *, init_atoms: frozenset[GroundAtom]) -> None:
        """Pin each `preview_test_goals` goal as a seen task from `init_atoms`, and give
        every robot ground skill on its current plan a competence model (the prior's,
        exactly what `competence_model` creates lazily on a first execution). Human
        skills keep their own models and never become candidates."""
        humans = set(self.skill_provider.human_cube_bin_reset_skills())
        predicates = {predicate.name: predicate for predicate in self.predicates()}
        objects = {obj.name: obj for obj in self.objects()}
        for named in self.preview_test_goals:
            goal = frozenset(
                GroundAtom(
                    predicate=predicates[name], objects=tuple(objects[o] for o in object_names)
                )
                for name, object_names in named
            )
            self._preview_tasks.append((init_atoms, goal))
            try:
                plan = self.plan_to(init_atoms=init_atoms, goal=goal, costs=self.skill_costs())
            except PlanningFailure:
                plan = []
            for step in plan:
                if step not in humans:
                    self.competence_model(ground_skill=step)
            self._write_ees_decision(
                record={
                    "event": "preview_task",
                    "goal": sorted(
                        (atom.predicate.name, tuple(obj.name for obj in atom.objects))
                        for atom in goal
                    ),
                    "plan": [self._ees_target_description(ground_skill=s) for s in plan],
                }
            )

    def _record_replanning_task(
        self, *, init_atoms: frozenset[GroundAtom], goal: frozenset[GroundAtom]
    ) -> None:
        """Record actual nonempty setup/goal planning, including failed attempts.

        Both audited references append before planning, even when a nonempty
        goal already holds, but skip empty goals. Cache keys are deque positions:
        deliberately do not invalidate them when an old task is evicted.
        """
        if goal and self._uses_ees_selector():
            self._replanning_tasks.append((init_atoms, goal))
            self._write_ees_decision(
                record={
                    "event": "setup_task",
                    "goal": sorted(
                        (atom.predicate.name, tuple(obj.name for obj in atom.objects))
                        for atom in goal
                    ),
                    "replanning_tasks": len(self._replanning_tasks),
                }
            )

    def planning_progress_plans(
        self, *, costs: dict[GroundSkill, float] | None = None
    ) -> list[list[GroundSkill]]:
        """Reprice shared cached plans; refresh each task with THIS hypothesis.

        Matches _get_task_plan_for_task in vendor 5bd3f5bd and the audited release,
        including caching failed plans and position-based replanning-task IDs.
        Candidate order therefore matters: this is not per-candidate replanning.
        """
        if costs is None:
            costs = self.skill_costs()
        train_indices = [] if self.preview_test_goals else list(range(len(self._seen_tasks)))
        if self.reproduce_predicators_seen_task_order:
            train_indices = train_indices[: self.planning_progress_max_tasks]
        else:
            train_indices = train_indices[-self.planning_progress_max_tasks :]
        tasks = [(("preview", index), task) for index, task in enumerate(self._preview_tasks)]
        tasks.extend((("train", index), self._seen_tasks[index]) for index in train_indices)
        tasks.extend((("replan", index), task) for index, task in enumerate(self._replanning_tasks))
        plans = []
        self._last_cache_refreshes = 0
        for task_id, (init_atoms, goal) in tasks:
            if (
                task_id not in self._task_plan_calls_since_replan
                or self._task_plan_calls_since_replan[task_id] >= self.replan_frequency
            ):
                self._task_plan_calls_since_replan[task_id] = 0
                self._last_cache_refreshes += 1
                try:
                    self._task_plan_cache[task_id] = self.plan_to(
                        init_atoms=init_atoms, goal=goal, costs=costs
                    )
                except PlanningFailure:
                    self._task_plan_cache[task_id] = None
            self._task_plan_calls_since_replan[task_id] += 1
            plan = self._task_plan_cache[task_id]
            if plan is not None:
                plans.append(plan)
        self._score_calls += 1
        return plans

    def refresh_planning_progress_plans(self) -> None:
        """Legacy explicit baseline refresh, retained for non-EES subclasses.

        EES scoring never calls this: its per-task refresh needs the candidate's
        hypothetical costs, not baseline costs from skill_costs().
        """
        costs = self.skill_costs()
        plans: list[list[GroundSkill]] = []
        for init_atoms, goal in self.planning_progress_tasks():
            try:
                # practicing=False (the default): this scoring pass never results in
                # a real dispatch -- see plan_to's own docstring -- so it must never
                # be the thing that makes the cube-bin reset look cheaper than it is.
                plans.append(self.plan_to(init_atoms=init_atoms, goal=goal, costs=costs))
            except PlanningFailure:
                continue
        self._cached_plans = plans

    def planning_progress_tasks(
        self,
    ) -> list[tuple[frozenset[GroundAtom], frozenset[GroundAtom]]]:
        """The seen tasks scoring situates against: the most recent
        `planning_progress_max_tasks` by default, the first that many under
        `reproduce_predicators_seen_task_order`."""
        if self.reproduce_predicators_seen_task_order:
            return [*self._preview_tasks, *self._seen_tasks[: self.planning_progress_max_tasks]]
        return [*self._preview_tasks, *self._seen_tasks[-self.planning_progress_max_tasks :]]

    # ------------------------------------------------- extrapolate + situate (score)

    def score_ground_skill(self, *, ground_skill: GroundSkill) -> float:
        """Planning progress: how much cheaper do the seen tasks' plans get if
        *this* skill improves by one cycle's worth of practice? Ported from
        predicators' `_score_ground_op_planning_progress`. Returns `-inf` only under
        `reproduce_predicators_skip_perfect`, for a skill whose measured success rate
        is exactly 1.0 -- before any planning, as predicators returns before
        `_get_task_plan_for_task`."""
        if (
            self.reproduce_predicators_skip_perfect
            and self.measured_success_rate(ground_skill=ground_skill) == 1.0
        ):
            return -math.inf
        gain = self.forecast_competence_gain(ground_skill=ground_skill)
        costs = self.skill_costs()
        current = self.competence_model(ground_skill=ground_skill).get_current_competence()
        costs[ground_skill] = -math.log(max(min(1.0, current + gain), 1e-12))

        plans = self.planning_progress_plans(costs=costs)
        base_score = -sum(
            sum(costs.get(step, self.default_cost()) for step in plan) for plan in plans
        )
        if self.preview_test_goals:
            # Approved deviation: the tasks actually scored (see `preview_test_goals`).
            seen = len(self._preview_tasks) + len(self._replanning_tasks)
        else:
            seen = len(self._preview_tasks) + len(self._seen_tasks)
        denominator = max(seen, 1) if self.use_ucb_bonus else 1
        score = base_score / denominator
        bonus = 0.0
        if self.use_ucb_bonus:
            # predicators' exact form: c * sqrt(log(total_trials) / num_tries). The
            # max(..., 1) guards only divide-by-zero / log(0) for a skill or a run
            # with no attempts yet; with one attempt log(1) = 0, i.e. no bonus,
            # which is predicators' behavior too.
            num_tries = max(self.practice_target_num_tries(ground_skill=ground_skill), 1)
            total_trials = max(self.practice_target_total_tries(), 1)
            bonus = self.explore_bonus * math.sqrt(math.log(total_trials) / num_tries)
            score += bonus
        self._write_ees_decision(
            record={
                "event": "score",
                "target": self._ees_target_description(ground_skill=ground_skill),
                "base_score": base_score,
                "normalization_denominator": denominator,
                "ucb_bonus": bonus,
                "score": score,
                "seen_training_tasks": len(self._seen_tasks),
                "preview_tasks": len(self._preview_tasks),
                "replanning_tasks": len(self._replanning_tasks),
                "successful_plans": len(plans),
                "cache_refreshes": self._last_cache_refreshes,
                "forecast_gain": gain,
            }
        )
        return score

    def choose_practice_target(self) -> list[GroundSkill]:
        """Candidates in descending score order -- the explorer tries them in turn
        until one's preconditions are actually reachable. Every scored candidate
        stays a candidate, including one `reproduce_predicators_skip_perfect` scored
        `-inf`: predicators' `generate_goals` yields every op in score order, so a
        perfect op is ranked last rather than removed."""
        scored: list[tuple[float, float, GroundSkill]] = []
        # list(...) because scoring can lazily create competence models, which
        # would otherwise mutate the dict mid-iteration.
        for candidate in self.practice_candidates():
            score = self.score_ground_skill(ground_skill=candidate)
            self.record_practice_target(
                name=candidate.skill.name,
                field="declined_perfect" if score == -math.inf else "scored",
            )
            # Ties broken randomly, matching predicators' own rng.uniform tiebreak.
            scored.append((score, float(self._rng.uniform()), candidate))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        if self.ees_decision_log is not None:
            self._write_ees_decision(
                record={
                    "event": "ranking",
                    "candidates": [
                        {
                            "target": self._ees_target_description(ground_skill=candidate),
                            "score": score if math.isfinite(score) else None,
                            "declined_perfect": score == -math.inf,
                            "tiebreak": tiebreak,
                        }
                        for score, tiebreak, candidate in scored
                    ],
                }
            )
        return [candidate for _score, _tiebreak, candidate in scored]

    def begin_practice_attempt(self, *, ground_skill: GroundSkill) -> None:
        """Optional notification before executing a selected target's setup prefix."""
        self._write_ees_decision(
            record={
                "event": "selected",
                "target": self._ees_target_description(ground_skill=ground_skill),
            }
        )

    @staticmethod
    def _ees_target_description(*, ground_skill: GroundSkill) -> dict[str, Any]:
        return {
            "skill": ground_skill.skill.name,
            "objects": [obj.name for obj in ground_skill.objects],
        }

    def _write_ees_decision(self, *, record: dict[str, Any]) -> None:
        """Write only values already computed by selection, never rescore or draw."""
        if self.ees_decision_log is not None and self._uses_ees_selector():
            self.ees_decision_log.parent.mkdir(parents=True, exist_ok=True)
            JsonlLog.append(
                path=self.ees_decision_log,
                line=json.dumps({"period": self._practice_periods, **record}, allow_nan=False)
                + "\n",
            )

    def select_skill_to_practice(self, *, true_atoms: frozenset[GroundAtom]) -> list[GroundSkill]:
        """Return practice candidates in preference order, optionally including STOP.

        The runner tries candidates in order, planning any setup needed to reach
        their preconditions. Reaching STOP ends the period; an empty list permits
        random bootstrap. This hook selects skills but does not execute them.

        EES ranks candidates from its history and leaves reachability to the runner.
        Other methods can use true_atoms to choose based on the current state.
        """
        del true_atoms
        return self.choose_practice_target()

    def observe_symbolic_transition(
        self,
        *,
        ground_skill: GroundSkill,
        before_atoms: frozenset[GroundAtom],
        after_atoms: frozenset[GroundAtom],
        success: bool,
        was_random_exploration: bool,
    ) -> None:
        """Optional dynamics observation from one real practice execution.

        Both abstractions belong to this attempt: the prestate was captured at
        dispatch and the poststate is the explicit state passed to observe_pending,
        including when the harness flushes an attempt before resetting the world.
        """

    def random_choice(self, *, ground_skills: list[GroundSkill]) -> GroundSkill:
        """Uniform pick from this Method's own RNG stream, so a seeded EesMethod
        is fully reproducible."""
        return ground_skills[int(self._rng.integers(len(ground_skills)))]

    # ---------------------------------------------------------------- sampling

    def record_parameter_sampling(
        self,
        *,
        ground_skill: GroundSkill,
        explore: bool,
        diagnostics: ParameterSamplingDiagnostics,
        choice: SamplerChoice | None = None,
    ) -> None:
        """Observe proposal rejection separately from real execution outcomes.

        `choice` is how the learned sampler picked from this batch, or `None` when no
        learned sampler picked: an empty batch, a random-mode draw, or a caller that
        only wanted the candidates."""
        del choice
        if self.draw_recorder is not None:
            self.draw_recorder.record_proposals(
                skill_name=ground_skill.skill.name, explore=explore, diagnostics=diagnostics
            )

    def sample_parameter_candidates(
        self, *, ground_skill: GroundSkill, state: State, explore: bool
    ) -> list[np.ndarray]:
        """Retain accepted iid draws in order, with a bounded rejection loop.

        Rejected proposals never reach the classifier or the training dataset.
        Reaching the limit with a nonempty batch still permits selection; an
        empty batch is an explicit inability to construct an action, not a
        failed skill execution or a claim that practice has no value.
        """
        candidates, diagnostics = self._draw_parameter_candidates(
            ground_skill=ground_skill, state=state
        )
        self.record_parameter_sampling(
            ground_skill=ground_skill, explore=explore, diagnostics=diagnostics
        )
        if not candidates:
            raise NoFeasibleParametersError(
                skill_name=ground_skill.skill.name, diagnostics=diagnostics
            )
        return candidates

    def _draw_parameter_candidates(
        self, *, ground_skill: GroundSkill, state: State
    ) -> tuple[list[np.ndarray], ParameterSamplingDiagnostics]:
        """`sample_parameter_candidates` without recording or raising, so a caller
        that goes on to choose can record the batch together with the choice."""
        candidates: list[np.ndarray] = []
        rejected: dict[str, int] = {}
        max_proposals = self.num_candidates * self.max_proposals_per_candidate
        sampled = 0
        while len(candidates) < self.num_candidates and sampled < max_proposals:
            candidate = self.skill_provider.sample_params_at_state(
                ground_skill=ground_skill, rng=self._rng, state=state
            )
            sampled += 1
            reason = self.skill_provider.parameter_rejection_reason(
                ground_skill=ground_skill, params=candidate, state=state
            )
            if reason is None:
                candidates.append(candidate)
            else:
                rejected[reason] = rejected.get(reason, 0) + 1
        diagnostics = ParameterSamplingDiagnostics(
            requested_candidates=self.num_candidates,
            sampled_proposals=sampled,
            accepted_candidates=len(candidates),
            max_proposals=max_proposals,
            rejection_reasons=rejected,
        )
        return candidates, diagnostics

    def sampler(self, *, skill_name: str, param_dim: int) -> LearnedSkillSampler:
        if skill_name not in self._samplers:
            self._samplers[skill_name] = LearnedSkillSampler(
                skill_name=skill_name,
                param_dim=param_dim,
                num_candidates=self.num_candidates,
                exploration_epsilon=self.exploration_epsilon,
                seed=self.seed,
                max_train_iters=self.sampler_max_train_iters,
            )
        return self._samplers[skill_name]

    def state_features(self, *, ground_skill: GroundSkill, state: State) -> list[float]:
        """`concat(state[obj] for obj in ground_skill.objects)` -- predicators'
        `construct_active_sampler_input` under `feature_selection="all"`. The
        leading 1.0 bias term is added by `build_sampler_input`."""
        features: list[float] = []
        for obj in ground_skill.objects:
            features.extend(float(value) for value in state[obj])
        return features

    def sampler_input_row(
        self, *, ground_skill: GroundSkill, state: State, params: np.ndarray
    ) -> list[float]:
        """The full classifier input row for one (ground skill, state, params) --
        predicators' `construct_active_sampler_input`, which is domain-aware. Asks the
        domain's `SkillProvider` for a hand-selected row first;
        if it declines (returns `None`), falls back to the default `"all"` layout
        `[1.0] + concat(state[obj]) + params`. A pure function of its arguments, so the
        row built to *score* a candidate and the row later *observed* for the chosen
        candidate are identical as long as they are built at the same state -- which is
        why the caller snapshots this at decision time rather than rebuilding it once
        the state has moved on."""
        hand_selected_features = self.skill_provider.hand_selected_feature_transform(
            ground_skill=ground_skill, state=state, params=params
        )
        if hand_selected_features is not None:
            return hand_selected_features
        return LearnedSkillSampler.build_sampler_input(
            state_features=self.state_features(ground_skill=ground_skill, state=state),
            params=params,
        )

    def observe_sampler_outcome(
        self, *, skill_name: str, param_dim: int, sampler_input: list[float], success: bool
    ) -> None:
        sampler = self.sampler(skill_name=skill_name, param_dim=param_dim)
        sampler.observe(sampler_input=sampler_input, success=success)
        if self.refit_samplers_every_attempt:
            sampler.fit()

    # ---------------------------------------------------------------- lifecycle

    def advance_competence_cycle(self) -> None:
        for model in (
            *self._competence_models.values(),
            *self._human_competence_models.values(),
        ):
            model.advance_cycle()

    def fit_samplers(self) -> None:
        for sampler in self._samplers.values():
            sampler.fit()

    def end_cycle(self) -> None:
        """Retrain, then start a new competence cycle -- predicators' per-cycle
        order (`_update_sampler_data` -> `_learn_wrapped_samplers` ->
        `advance_cycle`). Called by practice_loop.py before the evaluation sweep
        that measures this cycle."""
        self.fit_samplers()
        self.advance_competence_cycle()
        if self._uses_ees_selector():
            self._task_plan_cache.clear()
            self._task_plan_calls_since_replan.clear()
            self._replanning_tasks.clear()
        else:
            self.refresh_planning_progress_plans()
        # Last, and purely a stamp: every draw recorded from here on belongs to the
        # next cycle. Nothing above depends on it -- see the field's own comment.
        if self.draw_recorder is not None:
            self.draw_recorder.end_cycle()

    # ------------------------------------------------------------------ policy

    def goal_unreachable(
        self, *, true_atoms: frozenset[GroundAtom], goal: frozenset[GroundAtom]
    ) -> bool:
        """Whether no plan reaches `goal` with the robot's own skills (no human reset
        offered) -- the goal-attempt wrapper's stranded trigger."""
        if goal <= true_atoms:
            return False
        try:
            self.plan_to(init_atoms=true_atoms, goal=goal, costs=self.skill_costs())
        except PlanningFailure:
            return True
        return False

    def offered_partial_resets(self) -> tuple[GroundSkill, ...]:
        """The domain's partial human resets this planner may choose: none under the
        always-ask wrapper (Josh, 2026-10-16), whose forced full reset is then the only
        human reset; otherwise every one the provider offers."""
        if self.always_ask_reset is not None:
            return ()
        return self.skill_provider.human_cube_bin_reset_skills()

    def start_reset_cost(self) -> float:
        """What one forced full reset is charged: by its own name under step accounting,
        as every human skill is, else the wrapper's explicit price."""
        assert self.always_ask_reset is not None
        if self._practice_accounting is not None:
            return (
                self._practice_accounting.costs.human_weight
                * self._practice_accounting.human_charge(skill=self.always_ask_reset.skill).cost
            )
        if self.always_ask_reset.cost is None:
            raise ValueError(
                "--always-ask-reset needs a price: a --practice-cost-config that prices "
                f"{self.always_ask_reset.skill!r}, or --always-ask-reset-cost"
            )
        return self.always_ask_reset.cost

    def stop_only_session_reset(self) -> float | None:
        """The always-ask wrapper's reset after a practice session that was only a STOP:
        its price, for the harness to execute at that session's end, or `None` without
        the wrapper. Recorded like the wrapper's other forced resets."""
        rule = self.always_ask_reset
        if rule is None or not rule.after_stop_only_session:
            return None
        consecutive = rule.record_forced(reason=STOP_ONLY_SESSION)
        cost = self.start_reset_cost()
        self.record_forced_reset(
            reason=STOP_ONLY_SESSION, cost=cost, consecutive_stranded=consecutive
        )
        return cost

    def record_forced_reset(self, *, reason: str, cost: float, consecutive_stranded: int) -> None:
        """A hook for a subclass that tracks session cost or keeps a decision log; the
        counts live on the wrapper."""
        del reason, cost, consecutive_stranded

    def may_request_human_help(self) -> bool:
        """Whether this domain supplies a human-reset skill, or the always-ask wrapper
        will force a full one."""
        return self.always_ask_reset is not None or bool(
            self.skill_provider.human_cube_bin_reset_skills()
        )

    def get_task_policy(self, *, task: Task) -> Policy:
        """Evaluation: plan to the goal with current competences and execute
        greedily. Records nothing -- these are held-out test tasks."""
        episode = _EesEpisode(method=self, goal=task.goal.atoms, practicing=False)
        return lambda state: episode.step(state=state)

    def get_practice_policy(self, *, task: Task) -> Policy:
        """Practice: pursue the assigned goal first (predicators'
        `pursue_task_goal_first`), then spend the rest of the period practicing
        whichever skill scores best.

        No wrapper: unlike the deleted harness-side help-seeking policy, asking for
        help is now decided from *inside* `_EesEpisode.step` itself, as the ground
        skill the plan popped (`ask_for_reset_cube_bin_only`, which raises
        `HumanCubeBinResetRequested` at dispatch time). So this returns the episode's
        own policy completely unwrapped, structurally identical to `get_task_policy`
        above -- `practicing=True` is the only difference, and it is what both of
        those checks key on."""
        if not self._uses_ees_selector():
            init_atoms = self.abstract_state(state=task.initial_state)
            self.record_seen_task(init_atoms=init_atoms, goal=task.goal.atoms)
        elif self.preview_test_goals and not self._preview_tasks:
            self._register_preview_tasks(init_atoms=self.abstract_state(state=task.initial_state))
        # Starvation is per session: a new period re-randomizes movable geometry,
        # so last session's infeasible pools are no longer evidence.
        self.clear_starved_parameter_pools()
        episode = _EesEpisode(
            method=self,
            goal=task.goal.atoms,
            practicing=True,
            pursue_goal=self.pursues_goal_in_period(period=self._practice_periods),
        )
        self._practice_periods += 1
        self._practice_episode = episode

        def policy(*, state: State) -> LabeledAction:
            if self._uses_ees_selector():
                self._record_training_task(task=task)
            return episode.step(state=state)

        return lambda state: policy(state=state)

    def pursues_goal_in_period(self, *, period: int) -> bool:
        """Whether practice period `period` (0-based) opens with the goal phase; see
        `goal_pursuit_init_cycles`."""
        return period < self.goal_pursuit_init_cycles or period % self.goal_pursuit_interval == 0

    def goal_failure_enters_random_mode(self) -> bool:
        """Whether a goal-phase plan that fails switches the episode to random mode
        (predicators) rather than falling through to practice selection."""
        return self.reproduce_predicators_random_when_stranded

    def observe_environment_reset(self, *, state: State) -> None:
        """Score the in-flight skill against the state the harness is about to
        discard, instead of against the initial state it is about to be reset to.

        Called before a mid-period reset (`practice_reset_interval`) and before
        every human reset the step protocol grants. An outcome is normally read on
        the *next* step, so a reset in between would check add_effects against a
        freshly reset environment -- where InBin/RobotInRoom-style effects
        essentially never hold -- and record a spurious failure into both the
        competence model and the sampler's training data, once per reset. That
        mislabelling would scale exactly with reset frequency.

        The period's own boundary is `observe_session_end`'s (this class's
        deviation 2), so a period's observations number its completed actions
        however often the harness resets inside it."""
        if self._practice_episode is None:
            return
        self._practice_episode.observe_pending(
            true_atoms=self.abstract_state(state=state), state=state
        )

    def observe_session_end(self, *, state: State) -> None:
        """Score the session's last try against the state it produced, before the
        refit and the competence cycle that `end_cycle` runs. Nothing in flight (the
        session ended on a STOP or a human reset, which already settled it) is a
        no-op."""
        if self._practice_episode is None:
            return
        self._practice_episode.observe_pending(
            true_atoms=self.abstract_state(state=state), state=state
        )

    def execute_ground_skill(
        self, *, ground_skill: GroundSkill, state: State, explore: bool
    ) -> tuple[LabeledAction, "_SkillAttempt | None"]:
        """Returns the action plus, when this skill has continuous parameters, the
        record to label with the outcome once it's observed.

        A record is built whenever a sampler was consulted -- i.e. exactly when
        `param_dim > 0` -- and *not* only when practicing. `_SkillAttempt.
        records_training_row` carries the practicing/exploring distinction instead, so
        `record is None` means precisely "no sampler exists for this skill" and nothing
        else. That equivalence is the whole point: it is what lets `observe_pending`
        tell a parameter-free skill from a sampler that could not discriminate, which
        `record is None` previously conflated (see `SamplerConsultation`). The extra
        work in the non-exploring case is one `sampler_input_row` call, which is a pure
        function of its arguments and draws no randomness, so nothing a run does
        changes."""
        skill = ground_skill.skill
        curve = self.curve_controlled_sampler
        if skill.param_dim == 0:
            params: np.ndarray = np.zeros(0)
            record = None
        elif curve is not None and curve.controls(name=skill.name):
            params, record = self._curve_controlled_choice(
                ground_skill=ground_skill, state=state, explore=explore, curve=curve
            )
        else:
            candidates, diagnostics = self._draw_parameter_candidates(
                ground_skill=ground_skill, state=state
            )
            if not candidates:
                self.record_parameter_sampling(
                    ground_skill=ground_skill, explore=explore, diagnostics=diagnostics
                )
                raise NoFeasibleParametersError(skill_name=skill.name, diagnostics=diagnostics)
            sampler_inputs = [
                self.sampler_input_row(ground_skill=ground_skill, state=state, params=candidate)
                for candidate in candidates
            ]
            sampler = self.sampler(skill_name=skill.name, param_dim=skill.param_dim)
            choice = sampler.sample(
                sampler_inputs=sampler_inputs, candidates=candidates, explore=explore
            )
            self.record_parameter_sampling(
                ground_skill=ground_skill, explore=explore, diagnostics=diagnostics, choice=choice
            )
            params = choice.params
            record = _SkillAttempt(
                skill_name=skill.name,
                param_dim=skill.param_dim,
                # Snapshot the chosen candidate's row at *this* state -- observing
                # it later, after the state has changed, would build a different
                # (desynced) row. Same-state, same-params rebuild is deterministic.
                sampler_input=self.sampler_input_row(
                    ground_skill=ground_skill, state=state, params=params
                ),
                params=[float(p) for p in params],
                was_random_exploration=choice.was_random,
                was_informed_choice=choice.was_informed,
                consultation=choice.consultation,
                records_training_row=explore,
            )

        return self._labeled_action(
            ground_skill=ground_skill, params=params, state=state, record=record
        ), record

    def _curve_controlled_choice(
        self,
        *,
        ground_skill: GroundSkill,
        state: State,
        explore: bool,
        curve: CurveControlledSampler,
    ) -> tuple[np.ndarray, "_SkillAttempt"]:
        """`--curve-controlled-sampler`'s draw, filed as an ordinary informed pick: the
        competence models count it as evidence, and the classifier still records the
        outcome (it scores nothing while the oracle draws)."""
        skill = ground_skill.skill
        params = curve.draw(name=skill.name, rng=self._rng)
        choice = SamplerChoice(params=params, was_random=False, was_informed=True)
        self.record_parameter_sampling(
            ground_skill=ground_skill,
            explore=explore,
            diagnostics=ParameterSamplingDiagnostics(
                requested_candidates=1,
                sampled_proposals=1,
                accepted_candidates=1,
                max_proposals=1,
                rejection_reasons={},
            ),
            choice=choice,
        )
        return params, _SkillAttempt(
            skill_name=skill.name,
            param_dim=skill.param_dim,
            sampler_input=self.sampler_input_row(
                ground_skill=ground_skill, state=state, params=params
            ),
            params=[float(p) for p in params],
            was_random_exploration=False,
            was_informed_choice=True,
            consultation=choice.consultation,
            records_training_row=explore,
        )

    def execute_random_ground_skill(
        self, *, ground_skill: GroundSkill, state: State
    ) -> tuple[LabeledAction, "_SkillAttempt | None"]:
        """A random-mode step under `reproduce_predicators_random_when_stranded`:
        predicators' `sample_applicable_option`, which grounds the option with one
        parameter sample and no learned sampler. Here that sample is the first draw
        of the domain's proposal the feasibility check accepts, within the same
        proposal budget `sample_parameter_candidates` uses. The record is marked
        non-exploratory (predicators' indicator False) so the outcome reaches
        competence, and it is training data. Filed as UNINFORMATIVE -- a draw the
        sampler did not rank -- not EPSILON_RANDOM, which is what competence skips."""
        skill = ground_skill.skill
        if skill.param_dim == 0:
            return self._labeled_action(
                ground_skill=ground_skill,
                params=np.zeros(0),
                state=state,
                record=None,
                prefix="random: ",
            ), None
        max_proposals = self.num_candidates * self.max_proposals_per_candidate
        rejected: dict[str, int] = {}
        params: np.ndarray | None = None
        sampled = 0
        while params is None and sampled < max_proposals:
            candidate = self.skill_provider.sample_params_at_state(
                ground_skill=ground_skill, rng=self._rng, state=state
            )
            sampled += 1
            reason = self.skill_provider.parameter_rejection_reason(
                ground_skill=ground_skill, params=candidate, state=state
            )
            if reason is None:
                params = candidate
            else:
                rejected[reason] = rejected.get(reason, 0) + 1
        diagnostics = ParameterSamplingDiagnostics(
            requested_candidates=1,
            sampled_proposals=sampled,
            accepted_candidates=int(params is not None),
            max_proposals=max_proposals,
            rejection_reasons=rejected,
        )
        self.record_parameter_sampling(
            ground_skill=ground_skill, explore=False, diagnostics=diagnostics
        )
        if params is None:
            raise NoFeasibleParametersError(skill_name=skill.name, diagnostics=diagnostics)
        record = _SkillAttempt(
            skill_name=skill.name,
            param_dim=skill.param_dim,
            sampler_input=self.sampler_input_row(
                ground_skill=ground_skill, state=state, params=params
            ),
            params=[float(p) for p in params],
            was_random_exploration=False,
            was_informed_choice=False,
            consultation=SamplerConsultation.UNINFORMATIVE,
            records_training_row=True,
        )
        return self._labeled_action(
            ground_skill=ground_skill,
            params=params,
            state=state,
            record=record,
            prefix="random: ",
        ), record

    def _labeled_action(
        self,
        *,
        ground_skill: GroundSkill,
        params: np.ndarray,
        state: State,
        record: "_SkillAttempt | None",
        prefix: str = "",
    ) -> LabeledAction:
        skill = ground_skill.skill
        action = self.skill_provider.compute_action(
            ground_skill=ground_skill, params=params, state=state
        )
        annotations = self.skill_provider.action_annotations(
            ground_skill=ground_skill, action=action
        )
        if record is not None:
            record.controller_choices = dict(annotations)
        objects_desc = ", ".join(obj.name for obj in ground_skill.objects)
        label = f"{prefix}{skill.name}({objects_desc})"
        if params.size > 0:
            label += f", params={[round(float(p), 2) for p in params]}"
        for name, value in annotations.items():
            label += f", {name}={round(float(value), 2)}"
        return LabeledAction(action=action, label=label)

    # ------------------------------------------- unreachable Method surface area

    def reset_environment(self, *, start_state: State) -> bool:
        """Always False: EES has no self-navigation to offer, so it declines rather than
        reporting a success it did not achieve (matches SkillOracleMethod's reasoning).

        This used to `self.env.set_state(state=start_state); return True` -- a
        privileged external state write dressed up as the agent recovering under its
        own power. Nothing calls this method today, so the lie cost nothing; the moment
        a reset-free loop branches on the return value it would silently treat every
        stranded robot as rescued."""
        del start_state  # nothing to navigate towards -- see above
        return False

    def generate_train_task(self, *, tbd_inputs: Any) -> Task:
        raise NotImplementedError(
            "EesMethod.generate_train_task is unreachable: PracticeLoop hands it "
            "sampled train tasks rather than asking it to invent them."
        )

    def execute_setup_command(self, *, setup_command: SetupCommand) -> None:
        raise NotImplementedError(
            "EesMethod.execute_setup_command is unreachable: no HumanOracle is "
            "ever used in this reproduction."
        )

    def execute_skill(self, *, skill: GroundSkill) -> Rollout:
        raise NotImplementedError(
            "EesMethod.execute_skill is unreachable: skill execution happens "
            "inside the policy returned by get_practice_policy."
        )

    def improve_skill_parameters(self, *, skill: GroundSkill, rollout: Rollout) -> None:
        raise NotImplementedError(
            "EesMethod.improve_skill_parameters is unreachable: sampler retraining "
            "is per-cycle (end_cycle), not per-execution."
        )


class _SkillAttempt(BaseModel):
    """One executed skill whose outcome isn't known yet: what the sampler was
    asked, what it chose, and whether that choice came from the epsilon-greedy
    *random* branch rather than the learned argmax.

    That last flag matters: predicators suppresses the *competence* update for
    randomly-explored attempts (`ActiveSamplerExplorer._update_ground_op_hist`,
    `if not exploration_indicator`) while still keeping them as sampler training
    data. Without it,
    competence measures "how often does a coin flip work" rather than "how good
    is this skill when the robot actually tries" -- at the paper's epsilon=0.5
    that roughly halves the apparent competence of a skill the robot has in fact
    mastered, which then corrupts both the plan costs and the practice-selection
    scores computed from it."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    skill_name: str
    param_dim: int
    # The classifier input row built at decision time (bias + features + params, or a
    # domain's oracle row). Stored rather than rederived so the observed training row
    # is exactly the row that was scored -- see EesMethod.sampler_input_row.
    sampler_input: list[float]
    # The chosen parameters themselves, kept alongside `sampler_input` rather than
    # sliced back out of its tail. Those two are NOT interchangeable: a domain doing
    # oracle feature selection supplies a curated row whose layout this class does not
    # know, so the tail of `sampler_input` is only the parameters under the default
    # layout. Only --record-sampler-draws reads this.
    params: list[float]
    was_random_exploration: bool
    # `SamplerChoice.was_informed`: the classifier's scores actually ranked the
    # candidates, so these parameters reflect something it learned. Orthogonal to
    # the flag above, and recorded for a different reader: `was_random_exploration`
    # is what the competence models key on, while this one exists so an analysis can
    # tell a trained classifier's greedy draw from the uniform fallback `sample`
    # takes on a degenerate score vector. Pooling those two is what made the
    # greedy-versus-random split in
    # docs/experiment-logs/2026-08-05-tossingroomsplit-throw-rates.md provisional.
    was_informed_choice: bool
    # The two flags above as the single pool the practice tally files this attempt
    # into, taken from `SamplerChoice.consultation` so the mapping has one home. Never
    # `NO_SAMPLER`: a skill with no sampler has no `_SkillAttempt` at all, which is
    # exactly how `observe_pending` recognizes that case.
    consultation: SamplerConsultation
    # Whether this execution's row becomes sampler *training* data. False for a
    # non-exploring step under `reproduce_predicators_explore_target_only`, which is
    # the only reason a record now exists that did not before -- the diagnostic tally
    # wants those attempts classified honestly, while the learning path must keep
    # ignoring them exactly as it did.
    records_training_row: bool
    # `SkillProvider.action_annotations` for the executed action: values the domain's
    # `compute_action` chose itself (Tossing3D's stand direction), logged beside
    # `params` rather than inside it.
    controller_choices: dict[str, float] = Field(default_factory=dict)


class _EesEpisode:
    """Per-episode mutable scratch for one EES rollout: the remaining plan, and the
    skill whose outcome hasn't been observed yet.

    A plain class rather than a pydantic model: this is short-lived per-episode
    bookkeeping owned by exactly one policy closure, not configuration or
    persisted state, and it holds a back-reference to its EesMethod (which
    pydantic would try to validate/copy)."""

    def __init__(
        self,
        *,
        method: EesMethod,
        goal: frozenset[GroundAtom],
        practicing: bool,
        pursue_goal: bool = True,
    ) -> None:
        self._method = method
        self._goal = goal
        self._practicing = practicing
        self._plan: list[GroundSkill] = []
        self._pending: GroundSkill | None = None
        self._pending_before_atoms: frozenset[GroundAtom] = frozenset()
        self._pending_sampler_record: _SkillAttempt | None = None
        # A practice period the goal-pursuit schedule skips starts in practice.
        self._goal_phase_done = practicing and not pursue_goal
        # The last skill of the current practice plan -- the one actually being
        # practiced (the prefix just navigates to its preconditions). Only consulted
        # under reproduce_predicators_explore_target_only, to explore that skill alone.
        self._practice_target: GroundSkill | None = None
        # predicators' `using_random`: set once no practice goal is reachable, under
        # reproduce_predicators_random_when_stranded, and never cleared this episode.
        self._random_mode = False
        # Remaining goal-pursuit budget (predicators' `assigned_task_horizon`); None
        # means uncapped. Counts down one per skill while the goal phase runs.
        self._goal_pursuit_remaining: int | None = method.goal_pursuit_horizon
        # Debug-only tick counter, purely for logging -- see step()'s own debug line.
        self._debug_step_count: int = 0

    def _noop_action(self) -> np.ndarray:
        """Ask the environment what inaction means, rather than assuming zeros.

        This used to be `np.zeros(env.action_space.shape)`, which is a *real* action
        on two of the six domains here: `pick_shelf` at distance 0.0 on Tossing3D
        (`pick_id == 0`) and "navigate to (0, 0)" on Ball-Ring. There, a method that
        failed to plan quietly acted anyway and the run reported whatever that action
        caused. Light Switch and the Tossing Rooms happened to be unaffected -- see
        `Environment.noop_action` for why that was luck rather than design."""
        return self._method.env.noop_action()

    def step(self, *, state: State) -> LabeledAction:
        method = self._method
        self._debug_step_count += 1
        logger.debug(
            "_EesEpisode.step: #%d practicing=%s", self._debug_step_count, self._practicing
        )
        true_atoms = method.abstract_state(state=state)
        self.observe_pending(true_atoms=true_atoms, state=state)
        if self._practicing and method.always_ask_reset is not None:
            self._force_always_ask_reset(true_atoms=true_atoms)
        self._tick_goal_pursuit_horizon()

        # The `while` exists for one event only: a starved parameter pool (see the
        # except branch below) deselects its ground action and retries planning in
        # the same step, so a session never ends *because* one pool was empty.
        # Termination: every iteration returns, raises, records a strictly new
        # starved (state, action) pair, or flips `_goal_phase_done` once.
        while True:
            # Closed-loop execution: if the next queued skill's preconditions no
            # longer hold, the plan has diverged (a stochastic outcome -- e.g. a
            # bare ball placed on a table falling to the floor -- broke a downstream
            # skill's preconditions) and executing it anyway would drive an
            # inapplicable action into the env. Discard the stale plan and replan
            # instead. This mirrors predicators, whose option policy raises
            # OptionExecutionFailure when a step is not initiable and re-plans
            # (active_sampler_explorer.py:340-343) rather than ever feeding
            # simulate() an inapplicable option. The earlier open-loop execution is
            # what tripped Ball-Ring's pick/place obj_type_id asserts.
            if self._plan and not (self._plan[0].preconditions <= true_atoms):
                self._plan = []

            if not self._plan:
                self._plan = self._next_plan(true_atoms=true_atoms)
                # The practice target is the last skill of a practice plan (a
                # goal-pursuit plan has none); the prefix just reaches its
                # preconditions.
                self._practice_target = (
                    self._plan[-1]
                    if (self._practicing and self._goal_phase_done and self._plan)
                    else None
                )
            if not self._plan:
                if self._practicing:
                    # The selector returned STOP, or no candidate/setup/bootstrap
                    # action was available. End the period without a no-op or a
                    # paid reset.
                    logger.debug(
                        "_EesEpisode._next_plan: STOP or no available practice action "
                        "-- raising InteractionComplete at step #%d "
                        "true_atoms=%s",
                        self._debug_step_count,
                        sorted(
                            f"{a.predicate.name}({','.join(o.name for o in a.objects)})"
                            for a in true_atoms
                        ),
                    )
                    raise InteractionComplete
                # Evaluation: run_task_episode owns termination (goal check +
                # horizon), so degrade to a no-op rather than ending its episode
                # from in here. The environment supplies the action, since only it
                # knows what inaction means in its own action space -- see
                # Environment.noop_action.
                return LabeledAction(action=self._noop_action(), label="no-op (no plan)")

            ground_skill = self._plan.pop(0)
            if self._practicing and ground_skill in method.starved_ground_skills(
                true_atoms=true_atoms
            ):
                # Replanning re-chose an action whose pool already starved in this
                # very state -- planning is deterministic, so executing would only
                # starve again. Try once more with the goal phase closed (a goal
                # plan cannot deselect, but the practice selector can); if practice
                # planning itself reproduced it, end the period as before.
                self._plan = []
                self._practice_target = None
                if not self._goal_phase_done:
                    self._goal_phase_done = True
                    continue
                raise InteractionComplete(planner_stop=False)
            if method.skill_provider.is_movables_reset_skill(ground_skill=ground_skill):
                self._dispatch_human_reset(ground_skill=ground_skill, true_atoms=true_atoms)
            # By default every skill executed during practice explores
            # (epsilon-greedy). Under reproduce_predicators_explore_target_only,
            # only the practice target does -- the prefix that navigates to it uses
            # the greedy learned sampler, matching predicators
            # (active_sampler_explorer.py fires its exploration sampler only once
            # next_practice_nsrt's preconditions hold). On this domain's long
            # multi-skill plans, exploring every step spends ~half of all actions
            # on off-target random params; this flag measures that cost.
            explore = self._practicing and (
                not method.reproduce_predicators_explore_target_only
                or ground_skill is self._practice_target
            )
            try:
                if self._practicing and self._random_mode:
                    labeled, record = method.execute_random_ground_skill(
                        ground_skill=ground_skill, state=state
                    )
                else:
                    labeled, record = method.execute_ground_skill(
                        ground_skill=ground_skill, state=state, explore=explore
                    )
            except NoFeasibleParametersError:
                self._plan = []
                self._practice_target = None
                if not self._practicing:
                    return LabeledAction(
                        action=self._noop_action(), label="no-op (no feasible parameters)"
                    )
                # No controller was dispatched, so nothing to score and nothing to
                # charge. Deselect this (state, action) pair for the session and
                # let the planner choose again in this same step, instead of ending
                # the period -- an empty pool is a geometric fact about one action,
                # not a reason to stop practicing everything else.
                method.record_starved_parameter_pool(
                    ground_skill=ground_skill, true_atoms=true_atoms
                )
                continue
            if self._practicing:
                # Charge only once action construction has succeeded, even if no
                # later policy call observes this actual attempt.
                method.record_action_cost(ground_skill=ground_skill)
                if method.always_ask_reset is not None:
                    method.always_ask_reset.observe_dispatch(ground_skill=ground_skill)
                self._record_dispatch(ground_skill=ground_skill, true_atoms=true_atoms, human=False)
            self._pending = ground_skill
            self._pending_before_atoms = true_atoms
            self._pending_sampler_record = record
            return labeled

    def _dispatch_human_reset(
        self, *, ground_skill: GroundSkill, true_atoms: frozenset[GroundAtom]
    ) -> None:
        """Hand a human reset to the harness: always raises."""
        method = self._method
        if self._practicing:
            method.record_action_cost(ground_skill=ground_skill)
            method.record_human_skill_dispatch(ground_skill=ground_skill, before_atoms=true_atoms)
            self._record_dispatch(ground_skill=ground_skill, true_atoms=true_atoms, human=True)
        # Dispatch to the human, not execute_ground_skill -- the robot has no
        # controller for it. self._pending stays untouched: the human's outcome is
        # scored by observe_help_granted once the harness hands back its result.
        raise HumanCubeBinResetRequested(
            cost=method.practice_action_cost(ground_skill=ground_skill),
            destination=method.skill_provider.movables_reset_destination(ground_skill=ground_skill),
        )

    def _record_dispatch(
        self, *, ground_skill: GroundSkill, true_atoms: frozenset[GroundAtom], human: bool
    ) -> None:
        """Practice-only observation after action construction, before dispatch.

        Captures the actual grounding and setup state without rescoring targets,
        consulting a sampler, or recording held-out evaluation states.
        """
        method = self._method
        if not self._practicing or method.ees_decision_log is None:
            return
        phase = "practice_setup"
        if not self._goal_phase_done:
            phase = "goal"
        elif self._random_mode:
            phase = "random"
        elif ground_skill is self._practice_target:
            phase = "practice_target"
        method._write_ees_decision(
            record={
                "event": "dispatch",
                "step": self._debug_step_count,
                "phase": phase,
                "goal_pursuit_remaining": self._goal_pursuit_remaining,
                "ground_skill": method._ees_target_description(ground_skill=ground_skill),
                "target": (
                    method._ees_target_description(ground_skill=self._practice_target)
                    if self._practice_target is not None
                    else None
                ),
                "human": human,
                "true_atoms": sorted(
                    (atom.predicate.name, tuple(obj.name for obj in atom.objects))
                    for atom in true_atoms
                ),
            }
        )

    def _force_always_ask_reset(self, *, true_atoms: frozenset[GroundAtom]) -> None:
        """The always-ask wrapper: after a parameterized skill or a failed
        failure-trigger skill (its outcome was observed just above), or when the goal is
        unreachable without a human, ask for a full reset to a freshly sampled start
        state."""
        method = self._method
        rule = method.always_ask_reset
        assert rule is not None
        owed = rule.take_owed()
        if owed is not None:
            reason = owed
        elif method.goal_unreachable(true_atoms=true_atoms, goal=self._goal):
            reason = STRANDED
        else:
            return
        consecutive = rule.record_forced(reason=reason)
        cost = method.start_reset_cost()
        method.record_forced_reset(reason=reason, cost=cost, consecutive_stranded=consecutive)
        # The reset rebuilds the scene, so nothing queued survives it.
        self._plan = []
        self._practice_target = None
        if rule.destination() == SAMPLED_START_RESET_DESTINATION:
            raise HumanStartResetRequested(cost=cost)
        raise HumanCubeBinResetRequested(cost=cost, destination=rule.destination())

    def _tick_goal_pursuit_horizon(self) -> None:
        """Spend one step of the goal-pursuit budget, and end the goal phase once it
        runs out -- predicators' `assigned_task_horizon` countdown
        (active_sampler_explorer.py:191-198). Only meaningful while practicing: an
        evaluation episode has no practice phase to fall back to, and its termination
        is run_task_episode's job. Exhausting the budget also drops any in-flight
        goal plan, matching predicators clearing `current_policy` so it replans -- the
        queued skills were chosen to reach a goal we've just stopped pursuing."""
        if not self._practicing or self._goal_phase_done:
            return
        if self._goal_pursuit_remaining is None:
            return
        if self._goal_pursuit_remaining <= 0:
            self._goal_phase_done = True
            self._plan = []
        else:
            self._goal_pursuit_remaining -= 1

    def observe_pending(self, *, true_atoms: frozenset[GroundAtom], state: State) -> None:
        """`state` is the state the pending skill produced -- the same state
        `true_atoms` was abstracted from. Taken as well as the atoms because
        --record-sampler-draws reports raw post-action features, which the abstraction
        has by definition thrown away."""
        if self._pending is None:
            return
        if self._practicing:
            success = (
                self._pending.expected_add_effects(before_atoms=self._pending_before_atoms)
                <= true_atoms
            )
            attempt = self._pending_sampler_record
            # Tallied here, beside the two consumers below, because this is the one
            # place an outcome becomes known -- so the diagnostic record and the data
            # the method actually learns from can never disagree about what happened.
            # Practice only: an evaluation episode observes nothing, and a counter that
            # ticked there would be counting the held-out test set.
            # `attempt is None` is exactly "this skill declares param_dim == 0", so no
            # sampler exists for it -- see execute_ground_skill on why that equivalence
            # now holds unconditionally.
            rule = self._method.always_ask_reset
            if rule is not None:
                rule.observe_outcome(ground_skill=self._pending, success=success)
            self._method.record_practice_attempt(
                skill_name=self._pending.skill.name,
                success=success,
                consultation=(
                    SamplerConsultation.NO_SAMPLER if attempt is None else attempt.consultation
                ),
            )
            # observe_outcome() owns what an epsilon-greedy random attempt does to
            # competence; sampler data below is kept either way.
            self._method.observe_outcome(
                ground_skill=self._pending,
                success=success,
                was_random_exploration=attempt is not None and attempt.was_random_exploration,
                was_uninformative=(
                    attempt is not None
                    and self._method.picked_before_sampler_success(
                        skill_name=self._pending.skill.name, consultation=attempt.consultation
                    )
                ),
            )
            self._method.observe_symbolic_transition(
                ground_skill=self._pending,
                before_atoms=self._pending_before_atoms,
                after_atoms=true_atoms,
                success=success,
                was_random_exploration=attempt is not None and attempt.was_random_exploration,
            )
            self._method.observe_refusal(
                ground_skill=self._pending,
                before_atoms=self._pending_before_atoms,
                after_atoms=true_atoms,
            )
            # `records_training_row`, not `attempt is not None`: a record now exists for
            # every sampler-backed execution, but only an exploring one is training
            # data. This gate is what keeps the learning path byte-identical.
            if attempt is not None and attempt.records_training_row:
                self._method.observe_sampler_outcome(
                    skill_name=attempt.skill_name,
                    param_dim=attempt.param_dim,
                    sampler_input=attempt.sampler_input,
                    success=success,
                )
            # Last of the four, and the only one that changes nothing: the record is
            # written after every consumer above has already seen this outcome, so an
            # exception from the file system cannot leave the learning path
            # half-updated. `attempt is not None` is exactly "a sampler was consulted",
            # which is the population this file is defined over.
            recorder = self._method.draw_recorder
            if recorder is not None and attempt is not None:
                recorder.record(
                    skill_name=attempt.skill_name,
                    consultation=attempt.consultation,
                    success=success,
                    params=attempt.params,
                    controller_choices=attempt.controller_choices,
                    state=state,
                    objects=self._pending.objects,
                )
        self._pending = None
        self._pending_before_atoms = frozenset()
        self._pending_sampler_record = None

    def _next_plan(self, *, true_atoms: frozenset[GroundAtom]) -> list[GroundSkill]:
        method = self._method
        if not self._goal_phase_done:
            if self._goal <= true_atoms:
                self._goal_phase_done = True
            else:
                if self._practicing:
                    method._record_replanning_task(init_atoms=true_atoms, goal=self._goal)
                try:
                    plan = method.plan_to(
                        init_atoms=true_atoms,
                        goal=self._goal,
                        costs=method.skill_costs(),
                        # get_task_policy builds practicing=False episodes -- this is
                        # the one call site both share, so it is the gate that keeps
                        # an evaluation episode from ever being offered the reset.
                        practicing=self._practicing,
                    )
                except PlanningFailure:
                    plan = []
                if plan:
                    return plan
                self._goal_phase_done = True
                if self._practicing and method.goal_failure_enters_random_mode():
                    logger.debug("_EesEpisode: no plan to the task goal -- random mode")
                    self._random_mode = True
        if not self._practicing:
            return []
        return self._practice_plan(true_atoms=true_atoms)

    def _practice_plan(self, *, true_atoms: frozenset[GroundAtom]) -> list[GroundSkill]:
        """Situate: plan to the preconditions of the best-scoring candidate, then
        execute that candidate there. STOP ends the period without planning or
        execution. If candidates are exhausted, bootstrap with a uniformly random
        applicable skill."""
        method = self._method
        starved = method.starved_ground_skills(true_atoms=true_atoms)
        if self._random_mode:
            return self._random_initiable_plan(true_atoms=true_atoms, starved=starved)
        for candidate in method.select_skill_to_practice(true_atoms=true_atoms):
            if candidate == STOP_SKILL:
                raise InteractionComplete(planner_stop=True)
            if candidate in starved:
                # Its parameter pool starved at this symbolic state earlier in the
                # session (see record_starved_parameter_pool); selecting it again
                # would only starve again. Not tallied: record_practice_target's
                # contract is pure observation of decisions already made, and this
                # skip *is* the decision.
                continue
            method._record_replanning_task(init_atoms=true_atoms, goal=candidate.preconditions)
            if candidate.preconditions <= true_atoms:
                method.record_practice_target(name=candidate.skill.name, field="selected")
                method.begin_practice_attempt(ground_skill=candidate)
                return [candidate]
            try:
                prefix = method.plan_to(
                    init_atoms=true_atoms,
                    goal=candidate.preconditions,
                    costs=method.skill_costs(),
                    # Only ever reached while practicing -- _next_plan only calls
                    # _practice_plan when self._practicing (see that method) -- so
                    # this is always True here; passed explicitly rather than
                    # hardcoded so the two plan_to calls in this class stay
                    # structurally identical.
                    practicing=self._practicing,
                )
            except PlanningFailure:
                # Outscored the eventual winner and lost on reachability alone, which
                # is a different reason for going unpracticed than scoring `-inf` --
                # and unlike that one, more practice elsewhere can fix it.
                method.record_practice_target(name=candidate.skill.name, field="unreachable")
                continue
            method.record_practice_target(name=candidate.skill.name, field="selected")
            method.begin_practice_attempt(ground_skill=candidate)
            return [*prefix, candidate]

        if method.reproduce_predicators_random_when_stranded:
            logger.debug("_EesEpisode: no reachable practice goal -- random mode")
            self._random_mode = True
        return self._random_initiable_plan(true_atoms=true_atoms, starved=starved)

    def _random_initiable_plan(
        self, *, true_atoms: frozenset[GroundAtom], starved: frozenset[GroundSkill]
    ) -> list[GroundSkill]:
        """One uniformly chosen ground skill whose preconditions hold, or none."""
        method = self._method
        applicable = [
            ground_skill
            for ground_skill in SkillGrounder.applicable_ground_skills(
                skills=method.skills(), objects=method.objects(), true_atoms=true_atoms
            )
            # Same deselection as the candidate loop above: a bootstrap draw of a
            # starved action would starve again, not bootstrap anything.
            if ground_skill not in starved
        ]
        if not applicable:
            return []
        return [method.random_choice(ground_skills=applicable)]
