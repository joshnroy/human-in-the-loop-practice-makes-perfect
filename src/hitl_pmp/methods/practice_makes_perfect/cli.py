import argparse
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, get_args

from hitl_pmp.cli_protocols import EnvironmentCli
from hitl_pmp.core.method.skill_provider import SkillProvider
from hitl_pmp.core.practice_costs import SkillStepCosts
from hitl_pmp.core.problem.human.types import SAMPLED_START_RESET_SKILL_NAME
from hitl_pmp.methods.belief_space.practice_domain import (
    SWEEP_OFF_SHELF_DOMAIN,
    TOSSING3D_DOMAIN,
    PracticeDomain,
)
from hitl_pmp.methods.belief_space.rewarded_routes_domain import RewardedRoutesPracticeDomain
from hitl_pmp.methods.belief_space.skill_plans_domain import (
    POURING_KITCHEN_SKILL_STEPS,
    SkillPlansPracticeDomain,
)
from hitl_pmp.methods.belief_space.tossing3d_method import Tossing3DPomdpMethod
from hitl_pmp.methods.belief_space.types.competence_evidence import CompetenceEvidence
from hitl_pmp.methods.belief_space.types.determinized import DeterminizedVariant, DrawScope
from hitl_pmp.methods.belief_space.types.practice_example_source import PracticeExampleSource
from hitl_pmp.sampler_draws import SamplerDrawRecorder

from .always_ask_reset import AlwaysAskReset
from .curve_controlled_sampler import CurveControlledSampler
from .dp_method import DpMethod
from .dp_priors import DpPriorCalibration
from .ees_method import EesMethod
from .random_skills_method import RandomSkillsMethod


class PracticeCycleCli:
    """The two flags every online-learning method-CLI in this subpackage needs, in
    one place so `--method ees` and `--method random-skills` describe the same
    protocol knobs identically (they have to be directly comparable: the paper
    plots every approach against the same online-transitions x-axis, which is
    num_cycles * max_steps_per_interaction). A static-method container, never
    instantiated, same as every other business-logic class in this project."""

    @staticmethod
    def add_arguments(
        *, parser: argparse.ArgumentParser, default_num_cycles: int, default_max_steps: int
    ) -> None:
        parser.add_argument(
            "--num-cycles",
            type=int,
            default=default_num_cycles,
            help="Number of online-learning cycles (the paper's 'free periods'). "
            "Each is one interaction period followed by one evaluation sweep.",
        )
        parser.add_argument(
            "--max-steps-per-interaction",
            type=int,
            default=default_max_steps,
            help="Environment steps per interaction period. The paper uses 150 for Light Switch.",
        )


class EesCli:
    """Plugs EesMethod (the paper's own method) into the global CLI under
    --method ees. A static-method container, never instantiated, same as every
    other business-logic class in this project."""

    class RemovedMode(argparse.Action):
        """A two-spelling flag whose other spelling named a removed mode: the surviving
        spelling still parses, so every launch's recorded argv replays, and the removed
        one is refused rather than silently running something else under its name."""

        def __init__(self, *, removed: str, value: bool, **kwargs: Any) -> None:
            super().__init__(nargs=0, **kwargs)
            self.removed = removed
            self.value = value

        def __call__(  # noqa: PLR0917
            self,
            parser: argparse.ArgumentParser,
            namespace: argparse.Namespace,
            values: str | Sequence[Any] | None,
            option_string: str | None = None,
        ) -> None:
            if option_string == self.removed:
                parser.error(f"{option_string} was removed (2026-11-08). {self.help}")
            setattr(namespace, self.dest, self.value)

    @staticmethod
    def positive_float(*, value: str) -> float:
        parsed = float(value)
        if not parsed > 0:
            raise argparse.ArgumentTypeError(f"must be > 0, got {value}")
        return parsed

    @staticmethod
    def non_negative_float(*, value: str) -> float:
        parsed = float(value)
        if not parsed >= 0:
            raise argparse.ArgumentTypeError(f"must be >= 0, got {value}")
        return parsed

    @staticmethod
    def open_unit_float(*, value: str) -> float:
        parsed = float(value)
        if not 0 < parsed < 1:
            raise argparse.ArgumentTypeError(f"must lie strictly in (0, 1), got {value}")
        return parsed

    @staticmethod
    def competence_prior(*, args: argparse.Namespace) -> tuple[float, float] | None:
        """--competence-prior-mean/-strength as Beta(alpha, beta), or None if unset."""
        mean = getattr(args, "competence_prior_mean", None)
        strength = getattr(args, "competence_prior_strength", None)
        if mean is None and strength is None:
            return None
        if mean is None or strength is None:
            raise ValueError("--competence-prior-mean and --competence-prior-strength go together")
        # strength - alpha, not (1 - mean) * strength: 0.2 * 5 is 0.9999999999999998,
        # and a beta below one puts infinite density on the grid's competence-1 bin.
        alpha = mean * strength
        return alpha, strength - alpha

    @staticmethod
    def curve_controlled_sampler(
        *, args: argparse.Namespace, provider: SkillProvider
    ) -> CurveControlledSampler | None:
        if not getattr(args, "curve_controlled_sampler", False):
            return None
        regions = provider.known_outcome_regions()
        if not regions:
            raise ValueError(
                "--curve-controlled-sampler: this environment has no measured success and "
                "failure regions for its skills"
            )
        return CurveControlledSampler(regions=regions)

    @staticmethod
    def always_ask_reset(*, args: argparse.Namespace) -> AlwaysAskReset | None:
        if not args.always_ask_reset:
            return None
        skills = getattr(args, "always_ask_reset_skills", None)
        failure_skills = getattr(args, "always_ask_reset_failure_skills", None)
        return AlwaysAskReset(
            cost=args.always_ask_reset_cost,
            trigger_skills=None if skills is None else frozenset(skills),
            failure_trigger_skills=None if failure_skills is None else frozenset(failure_skills),
            after_stop_only_session=getattr(args, "always_ask_stop_only_reset", True),
            skill=getattr(args, "always_ask_reset_skill", SAMPLED_START_RESET_SKILL_NAME),
        )

    @staticmethod
    def known_curves(*, args: argparse.Namespace) -> dict[str, tuple[float, float]]:
        """--known-competence-start/-rate as one curve per skill named by both. A start
        needs a rate; a rate alone is `known_rates`."""
        starts = getattr(args, "known_competence_start", None) or {}
        rates = getattr(args, "known_competence_rate", None) or {}
        if unpaired := sorted(set(starts) - set(rates)):
            raise ValueError(f"--known-competence-start without a rate for {unpaired}")
        return {name: (starts[name], rates[name]) for name in starts}

    @staticmethod
    def skill_priors(*, args: argparse.Namespace) -> dict[str, tuple[float, float, float, float]]:
        """--skill-prior SKILL=C_MEAN,C_STRENGTH,RATE_MEAN,RATE_SD, one per skill."""
        out: dict[str, tuple[float, float, float, float]] = {}
        for spec in getattr(args, "skill_prior", None) or []:
            name, _, raw = spec.partition("=")
            values = tuple(float(v) for v in raw.split(","))
            if not name or len(values) != 4 or name in out:
                raise ValueError(
                    "--skill-prior expects SKILL=c_mean,c_strength,rate_mean,rate_sd "
                    f"once per skill, got {spec!r}"
                )
            c_mean, c_strength, rate_mean, rate_sd = values
            if not (0 < c_mean < 1 and c_strength > 0 and rate_mean >= 0 and rate_sd >= 0):
                raise ValueError(
                    f"--skill-prior {spec!r}: need 0<c_mean<1, c_strength>0, rates >= 0"
                )
            out[name] = (c_mean, c_strength, rate_mean, rate_sd)
        return out

    @staticmethod
    def deploy_curve_priors(
        *, args: argparse.Namespace
    ) -> dict[str, tuple[float, float, float, float]]:
        """The --skill-prior of every skill, when --deploy-current-competence is set."""
        if not getattr(args, "deploy_current_competence", False):
            return {}
        priors = EesCli.skill_priors(args=args)
        if not priors:
            raise ValueError("--deploy-current-competence needs --skill-prior for its skills")
        return priors

    @staticmethod
    def known_rates(*, args: argparse.Namespace) -> dict[str, float]:
        """Skills given --known-competence-rate alone: the learning rate is known, the
        competence is still estimated from outcomes."""
        starts = getattr(args, "known_competence_start", None) or {}
        rates = getattr(args, "known_competence_rate", None) or {}
        return {name: rate for name, rate in rates.items() if name not in starts}

    @staticmethod
    def add_arguments(*, parser: argparse.ArgumentParser) -> None:
        for flag, text in (
            ("--known-competence-start", "SKILL=S: perfect information, competence untrained"),
            ("--known-competence-rate", "SKILL=R: perfect information, gain per practice try"),
        ):
            parser.add_argument(
                flag,
                action=DpCli.SkillValues,
                default={},
                metavar="SKILL=VALUE",
                help=f"{text}. DP and the belief-space method then estimate nothing for "
                "that skill: competence after n tries is min(1, S + R * n), in planning "
                "and deployment. EES ignores it.",
            )
        parser.add_argument(
            "--skill-prior",
            action="append",
            default=None,
            metavar="SKILL=C_MEAN,C_STRENGTH,RATE_MEAN,RATE_SD",
            help="One skill's prior, given identically to DP and the belief-space method: "
            "Beta(C_MEAN*C_STRENGTH, (1-C_MEAN)*C_STRENGTH) on its competence and a normal "
            "(RATE_MEAN, RATE_SD) truncated at 0 on its learning rate. DP holds no spread on "
            "the rate, so it takes RATE_MEAN as its starting Delta. Repeatable.",
        )
        parser.add_argument(
            "--deploy-current-competence",
            action="store_true",
            help="Deploy on each skill's current competence with learning included: the "
            "posterior mean of start + rate * tries under its --skill-prior, conditioned on "
            "each practice outcome at the try it happened (deployment.CurrentCompetence), "
            "instead of the recent-rounds average. Same estimator for DP and the "
            "belief-space method.",
        )
        parser.add_argument(
            "--practice-try-skills",
            nargs="+",
            default=None,
            metavar="SKILL",
            help="The skills whose completed execution counts as one practice try under "
            "--practice-episode-budget, for the practice loop and the belief-space "
            "planner alike. Default: every skill with learnable parameters.",
        )
        parser.add_argument(
            "--record-ees-decisions",
            action="store_true",
            help="Write EES target scores and selection diagnostics to ees_decisions.jsonl; "
            "requires output-dir. Does not recompute scores or draw random numbers.",
        )
        parser.add_argument(
            "--practice-groundings",
            choices=("observed", "all"),
            default="observed",
            help="EES/DP: offer observed or all typed robot groundings as practice targets. "
            "EES practices the selected grounding. DP also includes untried deployment-MDP "
            "skills.",
        )
        # 10 cycles = predicators' num_online_learning_cycles default; 150 steps =
        # the paper's stated Light Switch free-period length.
        PracticeCycleCli.add_arguments(parser=parser, default_num_cycles=10, default_max_steps=150)
        parser.add_argument(
            "--exploration-epsilon",
            type=float,
            default=EesMethod.model_fields["exploration_epsilon"].default,
            help="Epsilon-greedy exploration rate for the practice-time sampler "
            "(the paper uses 0.5).",
        )
        parser.add_argument(
            "--competence-after-first-success",
            action="store_true",
            help="A skill with parameters conditions competence on its outcomes only from "
            "its first practice success on; failures before it are uniform search.",
        )
        parser.add_argument(
            "--refit-samplers-every-attempt",
            action="store_true",
            help="Refit a skill's learned sampler after each of its practice attempts, "
            "not only at the end of a practice session.",
        )
        parser.add_argument(
            "--sampler-max-train-iters",
            type=int,
            default=EesMethod.model_fields["sampler_max_train_iters"].default,
            help="Gradient steps per sampler refit. The default 10000 matches "
            "predicators' settings.py default; the paper's launch configs override it "
            "to 100000, which trains the classifier to interpolation on Ball-Ring.",
        )
        parser.add_argument(
            "--curve-controlled-sampler",
            action="store_true",
            help="Oracle control (experiment only): draw each skill's parameters from its "
            "measured success region with probability min(1, 0.1 + 0.15 n), n its own "
            "practice tries, else from its measured failure region, at practice and at "
            "test, in place of the learned sampler. Needs a domain with measured regions.",
        )
        parser.add_argument(
            "--competence-from-informed-only",
            action="store_true",
            help="Learn each skill's competence only from the sampler's informed picks: "
            "a uniform draw made before the sampler's first success still counts as a "
            "try but its outcome is not observed; one from a fit that has seen a success "
            "counts. Off reproduces every earlier run.",
        )
        # Each default is the EesMethod field's; see that field for why it is what it
        # is. Only --reproduce-predicators-practice-target-history defaults on.
        parser.add_argument(
            "--reproduce-predicators-double-observe",
            action=argparse.BooleanOptionalAction,
            default=EesMethod.model_fields["reproduce_predicators_double_observe"].default,
            help="Default off matches the audited vendor: observe non-exploration attempts "
            "once and exploration attempts zero times. On matches the audited release's "
            "observation counts (two and one); it is not a complete release-mode switch.",
        )
        parser.add_argument(
            "--reproduce-predicators-practice-target-history",
            action=argparse.BooleanOptionalAction,
            default=EesMethod.model_fields["reproduce_predicators_practice_target_history"].default,
            help="Compute the UCB num_tries/total from an all-attempts history (greedy "
            "+ random), matching predicators' _ground_op_hist (default on). --no-... "
            "reads the random-excluding competence history instead.",
        )
        parser.add_argument(
            "--reproduce-predicators-explore-target-only",
            action=argparse.BooleanOptionalAction,
            default=EesMethod.model_fields["reproduce_predicators_explore_target_only"].default,
            help="Explore (epsilon-greedy) only on the practice-target skill, greedy "
            "for the prefix that reaches it, matching predicators (default off). "
            "--no-... explores every skill during practice.",
        )
        parser.add_argument(
            "--reproduce-predicators-seen-task-order",
            action=argparse.BooleanOptionalAction,
            default=EesMethod.model_fields["reproduce_predicators_seen_task_order"].default,
            help="Score practice candidates against the first 10 seen tasks, as "
            "predicators' sorted(seen_train_task_idxs)[:10] does (default off: the 10 "
            "most recent).",
        )
        parser.add_argument(
            "--reproduce-predicators-skip-perfect",
            action=argparse.BooleanOptionalAction,
            default=EesMethod.model_fields["reproduce_predicators_skip_perfect"].default,
            help="Rank a candidate whose measured success rate is exactly 1.0 last, "
            "scoring it -inf, as predicators' active_sampler_explorer_skip_perfect does "
            "(default off).",
        )
        parser.add_argument(
            "--reproduce-predicators-random-when-stranded",
            action=argparse.BooleanOptionalAction,
            default=EesMethod.model_fields["reproduce_predicators_random_when_stranded"].default,
            help="When no practice candidate is reachable, act randomly (uniform "
            "initiable skill, one proposal draw, not flagged as exploration) for the rest "
            "of the period, as predicators' explorer does (default off: one random "
            "applicable skill, then back to scoring).",
        )
        parser.add_argument(
            "--goal-pursuit-horizon",
            type=int,
            default=EesMethod.model_fields["goal_pursuit_horizon"].default,
            help="Skills spent pursuing the assigned train-task goal before switching "
            "to practice for the rest of the period (predicators' per-env CFG.horizon: "
            "8 for Ball-Ring, num_cells+2 for Light Switch). Omit for uncapped.",
        )
        parser.add_argument(
            "--goal-pursuit-init-cycles",
            type=int,
            default=EesMethod.model_fields["goal_pursuit_init_cycles"].default,
            help="Pursue the task goal in the first N practice periods regardless of "
            "--goal-pursuit-interval (predicators' "
            "active_sampler_learning_init_cycles_to_pursue_goal, default 1).",
        )
        parser.add_argument(
            "--goal-pursuit-interval",
            type=int,
            default=EesMethod.model_fields["goal_pursuit_interval"].default,
            help="Pursue the task goal in periods where period %% N == 0 (predicators' "
            "active_sampler_learning_explore_pursue_goal_interval: 5 in settings.py, 1 in "
            "the paper's yaml). Default 1: every period, as before.",
        )
        parser.add_argument(
            "--planning-timeout",
            type=float,
            default=EesMethod.model_fields["planning_timeout"].default,
            help="Per-call Fast Downward timeout, in seconds.",
        )
        parser.add_argument(
            "--ees-reset-gate",
            "--no-ees-reset-gate",
            dest="ees_reset_gate",
            action=EesCli.RemovedMode,
            removed="--ees-reset-gate",
            value=False,
            default=False,
            help="EES has no reset gate: it declined a reset priced above the costliest "
            "robot skill, and EES no longer sees a reset's price. --no-ees-reset-gate "
            "is accepted and changes nothing.",
        )
        for name, field in (("alpha", "prior_alpha"), ("beta", "prior_beta")):
            parser.add_argument(
                f"--ees-prior-{name}",
                type=lambda value: EesCli.positive_float(value=value),
                default=EesMethod.model_fields[field].default,
                help=f"{name} of EES's Beta competence prior (default Beta(10, 1), the "
                "paper's). The SweepOffShelf3D rerun uses Beta(1, 3), as every other "
                "method there does: a labelled deviation from the paper.",
            )
        parser.add_argument(
            "--competence-prior-mean",
            type=lambda value: EesCli.open_unit_float(value=value),
            default=None,
            help="Mean of every skill's initial competence prior, robot and human alike, "
            "with --competence-prior-strength. EES and dp: Beta(mean * strength, "
            "(1 - mean) * strength), replacing --ees-prior-alpha/-beta. pomdp: the same "
            "Beta as the practice domain's initial competence prior. Omit both to keep "
            "each method's own default.",
        )
        parser.add_argument(
            "--competence-prior-strength",
            type=lambda value: EesCli.positive_float(value=value),
            default=None,
            help="Pseudo-observations the --competence-prior-mean is worth (alpha + beta).",
        )
        parser.add_argument(
            "--skill-cost-prior-steps",
            type=lambda value: EesCli.non_negative_float(value=value),
            default=None,
            help="pomdp and dp: control steps an untried skill, the human reset included, "
            "is priced at until its first observed cost (method default 1). EES has no "
            "execution-cost estimate and refuses it.",
        )
        parser.add_argument(
            "--ees-score-human-skills",
            "--no-ees-score-human-skills",
            dest="ees_score_human_skills",
            action=EesCli.RemovedMode,
            removed="--no-ees-score-human-skills",
            value=True,
            # None, not True, so --method pomdp can tell a flag it would ignore from no
            # flag at all.
            default=None,
            help="EES always scores each human skill against its effects and plans it at "
            "-log(competence), like a robot skill; the unscored, always-successful human "
            "of the paper is gone. --ees-score-human-skills is accepted and changes "
            "nothing.",
        )
        parser.add_argument(
            "--ees-preview-test-goals",
            action="store_true",
            help="EES only: before practice, register each goal of the domain's test-task "
            "distribution as a pinned seen task and make every robot skill on its plan a "
            "practice candidate, so planning-progress scoring weighs every test goal from "
            "the start rather than only the training tasks' goals. Requires a domain that "
            "enumerates its test goals (DomainContext.test_task_goals).",
        )
        parser.add_argument(
            "--always-ask-reset",
            action="store_true",
            help="Wrap the planner (EES, or --method pomdp with either solver) so the "
            "robot always asks: a human full reset to a freshly sampled start state after "
            "every skill with continuous parameters, success or failure, and whenever the "
            "goal is unreachable without a human. The planner still chooses every robot "
            "action. Off by default.",
        )
        parser.add_argument(
            "--always-ask-stop-only-reset",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="With --always-ask-reset: also force the reset after a practice session "
            "that was only a STOP (default on). --no-always-ask-stop-only-reset asks only "
            "after parameterized skills and when stranded, as the Tossing v13h runs did.",
        )
        parser.add_argument(
            "--always-ask-reset-skill",
            default=SAMPLED_START_RESET_SKILL_NAME,
            help="The human reset --always-ask-reset forces, by its cost-file name: the "
            "full reset to a sampled start (default), or a domain's own human reset for a "
            "domain that cannot re-sample its scene mid-practice (pouring: "
            "human_bulk_pour_back).",
        )
        parser.add_argument(
            "--always-ask-reset-cost",
            type=float,
            default=None,
            help="Price of one --always-ask-reset reset when no --practice-cost-config "
            "prices reset_to_sampled_start. A costs file's price always wins.",
        )
        parser.add_argument(
            "--always-ask-reset-skills",
            nargs="+",
            default=None,
            help="Only these parameterized skills trigger --always-ask-reset's reset "
            "after them (default: every skill with continuous parameters).",
        )
        parser.add_argument(
            "--always-ask-reset-failure-skills",
            nargs="+",
            default=None,
            help="These skills trigger --always-ask-reset's reset only when they fail "
            "(default: none).",
        )
        parser.add_argument(
            "--defer-rendering",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="Build no in-run renderer, so no episode.mp4 or period videos are "
            "encoded during the run (default off: render as before). Read only by "
            "domains that render in-run (Tossing3D); --method pomdp forces it on.",
        )
        parser.add_argument(
            "--competence-window-size",
            type=int,
            default=EesMethod.model_fields["competence_window_size"].default,
            help="Optimistic competence model window (predicators' default 5; the "
            "paper overrides to 2 for the simulated Ball-Ring).",
        )
        parser.add_argument(
            "--competence-recency-size",
            type=int,
            default=EesMethod.model_fields["competence_recency_size"].default,
            help="Optimistic competence model recency window (predicators' default 5; "
            "the paper overrides to 2 for the simulated Ball-Ring).",
        )

    @staticmethod
    def run(*, args: argparse.Namespace, env_cli: type[EnvironmentCli]) -> None:
        # Resolved in place, so the config snapshot records what the run used: EES
        # always scores human skills.
        if args.ees_score_human_skills is None:
            args.ees_score_human_skills = True
        if getattr(args, "skill_cost_prior_steps", None) is not None:
            raise ValueError(
                "--skill-cost-prior-steps: EES prices a skill by -log(competence) alone and "
                "keeps no execution-cost estimate"
            )
        # Built here rather than inside the factory lambda so a missing --output-dir is
        # rejected before the environment is constructed, and so it is built exactly
        # once even if a caller ever invokes the factory more than once (two recorders
        # on one path would truncate each other's file).
        draw_recorder = SamplerDrawRecorder.open_if_requested(args=args)
        env_cli.run_method(
            args=args,
            method_factory=lambda ctx: EesMethod(
                **EesCli.method_kwargs(args=args, ctx=ctx, draw_recorder=draw_recorder)
            ),
            num_cycles=args.num_cycles,
            max_steps_per_interaction=args.max_steps_per_interaction,
        )

    @staticmethod
    def method_kwargs(
        *, args: argparse.Namespace, ctx: Any, draw_recorder: SamplerDrawRecorder | None
    ) -> dict[str, Any]:
        """EesMethod's constructor arguments from EES's flags, shared by every method
        that is EES with a different practice-target choice (`DpCli`)."""
        if args.record_ees_decisions and args.output_dir is None:
            raise ValueError("--record-ees-decisions requires --output-dir")
        # DpCli.run rejects the EES flag, so at most one of the two is set.
        dp_preview = getattr(args, "dp_preview_test_goals", False)
        preview = dp_preview or getattr(args, "ees_preview_test_goals", False)
        if preview and not ctx.test_task_goals:
            flag = "--dp-preview-test-goals" if dp_preview else "--ees-preview-test-goals"
            raise ValueError(f"{flag}: --env {args.env} enumerates no test goals")
        prior = EesCli.competence_prior(args=args)
        if prior is None:
            prior = (args.ees_prior_alpha, args.ees_prior_beta)
        elif (args.ees_prior_alpha, args.ees_prior_beta) != (
            EesMethod.model_fields["prior_alpha"].default,
            EesMethod.model_fields["prior_beta"].default,
        ):
            raise ValueError(
                "--competence-prior-mean/-strength replace --ees-prior-alpha/-beta: pass one"
            )
        return dict(
            preview_test_goals=(
                tuple(EesMethod.named_goal(goal=goal.atoms) for goal in ctx.test_task_goals)
                if preview
                else ()
            ),
            env=ctx.env,
            skill_provider=ctx.skill_provider,
            seed=args.seed,
            practice_groundings=args.practice_groundings,
            ees_decision_log=(
                Path(args.output_dir) / "ees_decisions.jsonl" if args.record_ees_decisions else None
            ),
            draw_recorder=draw_recorder,
            exploration_epsilon=args.exploration_epsilon,
            competence_after_first_success=args.competence_after_first_success,
            refit_samplers_every_attempt=args.refit_samplers_every_attempt,
            sampler_max_train_iters=args.sampler_max_train_iters,
            competence_from_informed_only=args.competence_from_informed_only,
            goal_pursuit_horizon=args.goal_pursuit_horizon,
            goal_pursuit_init_cycles=args.goal_pursuit_init_cycles,
            goal_pursuit_interval=args.goal_pursuit_interval,
            planning_timeout=args.planning_timeout,
            competence_window_size=args.competence_window_size,
            competence_recency_size=args.competence_recency_size,
            practice_try_skills=(
                frozenset(args.practice_try_skills) if args.practice_try_skills else None
            ),
            deploy_curve_priors=EesCli.deploy_curve_priors(args=args),
            always_ask_reset=EesCli.always_ask_reset(args=args),
            curve_controlled_sampler=EesCli.curve_controlled_sampler(
                args=args, provider=ctx.skill_provider
            ),
            prior_alpha=prior[0],
            prior_beta=prior[1],
            reproduce_predicators_double_observe=args.reproduce_predicators_double_observe,
            reproduce_predicators_practice_target_history=(
                args.reproduce_predicators_practice_target_history
            ),
            reproduce_predicators_explore_target_only=(
                args.reproduce_predicators_explore_target_only
            ),
            reproduce_predicators_seen_task_order=args.reproduce_predicators_seen_task_order,
            reproduce_predicators_skip_perfect=args.reproduce_predicators_skip_perfect,
            reproduce_predicators_random_when_stranded=(
                args.reproduce_predicators_random_when_stranded
            ),
        )


class Tossing3DPomdpCli(EesCli):
    """Belief-space practice selection for the registered 3D manipulation domains."""

    # The practice domain for each supported environment CLI, by class name: a
    # method-CLI never imports an environment.
    DOMAINS: dict[str, PracticeDomain | Callable[[SkillProvider], PracticeDomain]] = {
        "Tossing3DCli": TOSSING3D_DOMAIN,
        "Tossing3DRealCli": TOSSING3D_DOMAIN,
        "SweepOffShelf3DCli": SWEEP_OFF_SHELF_DOMAIN,
        # The kitchen is Tossing3D re-flavoured: the same skills, so the same domain.
        "KitchenRecyclingCli": TOSSING3D_DOMAIN,
        # Built from the provider: the routes and their rewards are the domain's flags.
        "TwoRoutesCli": lambda provider: RewardedRoutesPracticeDomain.from_provider(
            provider=provider
        ),
        # Serving is the chained toy's interface over the 3D scene: the toy's own
        # domain, read the same way.
        "RackServingCli": lambda provider: RewardedRoutesPracticeDomain.from_provider(
            provider=provider
        ),
    }

    @staticmethod
    def with_prior_means(*, domain: PracticeDomain, means: Mapping[str, float]) -> PracticeDomain:
        """The domain with each named skill starting from the Beta of mean m whose
        smaller parameter is 1 -- Beta(1, (1 - m) / m) below a half, Beta(m / (1 - m), 1)
        above -- the family the domains' own Beta(1, 3) is in (m = 0.25); every other
        skill keeps the shared prior. A name the domain holds no belief for is an error."""
        if not means:
            return domain
        known = {name for name, _ in domain.belief_sources}
        unknown = sorted(set(means) - known)
        if unknown:
            raise ValueError(f"no belief for {unknown}; the domain infers {sorted(known)}")
        if any(not 0 < mean < 1 for mean in means.values()):
            raise ValueError("a competence prior mean must lie strictly between 0 and 1")
        return domain.model_copy(
            update={
                "competence_prior_overrides": tuple(
                    (name, max(1.0, mean / (1 - mean)), max(1.0, (1 - mean) / mean))
                    for name, mean in means.items()
                )
            }
        )

    @staticmethod
    def with_known_curves(
        *,
        domain: PracticeDomain,
        curves: Mapping[str, tuple[float, float]],
        rates: Mapping[str, float] | None = None,
        priors: Mapping[str, tuple[float, float, float, float]] | None = None,
    ) -> PracticeDomain:
        """The domain with each named skill's learning curve known (perfect information),
        and each skill named by `rates` alone with its learning rate known; the domain
        itself when neither names a skill."""
        if curves:
            domain = domain.model_copy(
                update={
                    "known_competence_curves": tuple(
                        (name, start, rate) for name, (start, rate) in curves.items()
                    )
                }
            )
        if rates:
            domain = domain.model_copy(update={"known_learning_rates": tuple(rates.items())})
        if priors:
            domain = domain.model_copy(
                update={"skill_priors": tuple((n, *v) for n, v in priors.items())}
            )
        return domain

    @staticmethod
    def with_competence_prior(
        *, domain: PracticeDomain, prior: tuple[float, float] | None
    ) -> PracticeDomain:
        """The domain with every skill's initial competence prior replaced, or as is."""
        if prior is None:
            return domain
        alpha, beta = prior
        return domain.model_copy(
            update={"initial_competence_alpha": alpha, "initial_competence_beta": beta}
        )

    @staticmethod
    def num_rollouts(text: str, /) -> int | None:  # noqa: PLR0917 -- argparse's `type`
        if text == "all":
            return None
        value = int(text)
        if value < 1:
            raise argparse.ArgumentTypeError("num rollouts must be 'all' or at least 1")
        return value

    @staticmethod
    def add_arguments(*, parser: argparse.ArgumentParser) -> None:
        EesCli.add_arguments(parser=parser)
        parser.set_defaults(goal_pursuit_horizon=0)
        parser.add_argument(
            "--pomdp-num-samples",
            type=int,
            default=100,
            help="Theta samples per unique expectimax state.",
        )
        parser.add_argument(
            "--pomdp-search-depth",
            type=int,
            default=None,
            help="Exact belief-space expectimax depth in future skill executions "
            "(default: the domain's -- 3 for Tossing3D/RackServing3D, 7 for SweepOffShelf3D). "
            "Expectimax only: determinized_astar refuses it.",
        )
        parser.add_argument(
            "--pomdp-solver",
            choices=("expectimax", "determinized_astar"),
            default=Tossing3DPomdpMethod.model_fields["pomdp_solver"].default,
            help="Belief-space traversal: exact expectimax or sampled best-first search.",
        )
        parser.add_argument(
            "--pomdp-max-search-iterations",
            type=int,
            default=Tossing3DPomdpMethod.model_fields["pomdp_max_search_iterations"].default,
            help="Priority-queue iterations per determinized A* search (Algorithm 3's H).",
        )
        parser.add_argument(
            "--pomdp-observation-probability-weight",
            type=float,
            default=Tossing3DPomdpMethod.model_fields[
                "pomdp_observation_probability_weight"
            ].default,
            help=(
                "Weight on negative log observation probability: averaged over outcomes "
                "in expectimax, or accumulated on the determinized sampled path."
            ),
        )
        parser.add_argument(
            "--pomdp-draw-scope",
            choices=get_args(DrawScope),
            default=Tossing3DPomdpMethod.model_fields["pomdp_draw_scope"].default,
            help="Determinized A* only: which search nodes share one sampled outcome per "
            "action. node: none (each node draws afresh, so a cheap reset re-rolls); "
            "state: nodes with the same atoms and acting-skill belief; skill: nodes with "
            "the same acting-skill belief, wherever it is attempted.",
        )
        parser.add_argument(
            "--pomdp-determinized-variant",
            choices=get_args(DeterminizedVariant),
            default=Tossing3DPomdpMethod.model_fields["pomdp_determinized_variant"].default,
            help="Determinized A* only. algorithm3: one sampled outcome per (node, action), "
            "nodes keyed with their cost. curtis: Curtis et al.'s PO_DAStar -- one child per "
            "distinct outcome, each charged -w log p, nodes keyed by the belief alone.",
        )
        parser.add_argument(
            "--pomdp-num-rollouts",
            type=Tossing3DPomdpCli.num_rollouts,
            default=Tossing3DPomdpMethod.model_fields["pomdp_num_rollouts"].default,
            help="Curtis variant only: outcome draws per (node, action), branching on their "
            "empirical frequencies; 'all' (the default) enumerates every outcome.",
        )
        parser.add_argument(
            "--pomdp-value-bound-heuristic",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="Order the determinized search's open list by g minus an optimistic bound "
            "on the deployment value the practice left could still add (the domain's "
            "optimistic_policy_value); g alone still selects the plan.",
        )
        parser.add_argument(
            "--pomdp-log-full-search-tree",
            action=argparse.BooleanOptionalAction,
            default=Tossing3DPomdpMethod.model_fields["pomdp_log_full_search_tree"].default,
            help="Log every determinized A* node, queue pop, and generated edge.",
        )
        parser.add_argument(
            "--pomdp-compress-decision-log",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Write pomdp_decisions.jsonl.zst, one zstd frame per record, instead of "
            "plain pomdp_decisions.jsonl. Belief dumps make the plain log reach TB per run.",
        )
        parser.add_argument(
            "--pomdp-num-particles",
            type=int,
            default=Tossing3DPomdpMethod.model_fields["pomdp_num_particles"].default,
            help="Particles per robot skill.",
        )
        parser.add_argument(
            "--pomdp-competence-model",
            choices=("global_curve", "local_trend"),
            default="local_trend",
            help="Competence dynamics: notebook Model A (phi curve) or Model B (local trend).",
        )
        parser.add_argument(
            "--pomdp-inference-engine",
            choices=("particle", "grid"),
            default="particle",
            help="Bayesian filtering representation; costs retain their shared particle model.",
        )
        parser.add_argument(
            "--pomdp-competence-evidence",
            choices=[evidence.value for evidence in CompetenceEvidence],
            default=Tossing3DPomdpMethod.model_fields["pomdp_competence_evidence"].default.value,
            help="Which toss practice outcomes condition competence: all attempts, "
            "all but epsilon-greedy random picks (default), only the classifier's "
            "informed argmax picks, or sampler_succeeded: all but epsilon picks and "
            "uniform draws made before the sampler's first success. Every attempt still "
            "trains the sampler and "
            "advances the training clock (unless --pomdp-clock-on-conditioned-only); "
            "skills without a sampler are always conditioned.",
        )
        parser.add_argument(
            "--pomdp-clock-on-conditioned-only",
            action="store_true",
            help="A try --pomdp-competence-evidence keeps out of competence also leaves "
            "the learning curve's training clock alone, in the observed update and in "
            "the planner's forecast. Off (default): every try advances the clock.",
        )
        parser.add_argument("--pomdp-grid-competence-bins", type=int, default=25)
        parser.add_argument("--pomdp-grid-learning-rate-bins", type=int, default=16)
        parser.add_argument("--pomdp-competence-process-noise-std", type=float, default=0.03)
        parser.add_argument("--pomdp-learning-rate-decay", type=float, default=0.9)
        parser.add_argument("--pomdp-learning-rate-max", type=float, default=0.15)
        parser.add_argument(
            "--pomdp-learning-rate-process-noise-std",
            type=float,
            default=Tossing3DPomdpMethod.model_fields[
                "pomdp_learning_rate_process_noise_std"
            ].default,
            help="Model B learning-rate transition noise; "
            "eta is inferred from success/failure only.",
        )
        parser.add_argument(
            "--pomdp-learning-time-scale",
            type=float,
            default=Tossing3DPomdpMethod.model_fields["pomdp_learning_time_scale"].default,
            help="Positive multiplier for the forecast learning time scale; above one "
            "slows Model A's phi rates or Model B's rate magnitudes and decay. "
            "Actual training-example counts and competence noise stay unchanged.",
        )
        parser.add_argument(
            "--pomdp-linear-cost-lambda",
            type=float,
            default=Tossing3DPomdpMethod.model_fields["pomdp_linear_cost_lambda"].default,
            help="Select linear G(C, theta) = g(theta) - lambda * C with this "
            "coefficient. Omit to use hard-budget G with B=20 instead.",
        )
        parser.add_argument(
            "--pomdp-competence-prior-for",
            action=DpCli.SkillValues,
            default={},
            metavar="SKILL=MEAN",
            help="One skill's own starting competence belief: the Beta of this mean whose "
            "smaller parameter is 1, e.g. 0.9 is Beta(9, 1) and 0.25 is Beta(1, 3) "
            "(repeatable, one per skill); skills not named keep the shared prior.",
        )
        parser.add_argument(
            "--pomdp-plan-beyond-session",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="A plan may run past the end of the practice session. It is bounded by "
            "the practice budget that is left (steps, and tries under "
            "--practice-episode-budget) and by --pomdp-max-search-iterations "
            "(determinized_astar) or --pomdp-search-depth (expectimax) instead of by the "
            "session's remaining actions. The search models no learning update at the "
            "session boundary: an approximation.",
        )
        parser.add_argument(
            "--pomdp-merge-interchangeable-outcomes",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="pouring3d_kitchen: merge forecast outcomes that differ only by which "
            "dumpling is which, and pool each robot skill's cost forecast over its "
            "groundings (bc508225e, fix B). --no- restores the Table I never-ask and "
            "always-ask trees, which predate it. No effect on other environments.",
        )
        parser.add_argument(
            "--pomdp-cost-estimator",
            choices=["running_mean", "histogram"],
            default="running_mean",
            help="How ours prices a skill from the costs it was charged: their running "
            "mean, from --skill-cost-prior-steps until the first (default; every Table I "
            "run), or the posterior mean of a flat-prior Gaussian histogram filter, 0 "
            "until the first. The two agree once a skill has been observed.",
        )
        parser.add_argument(
            "--pomdp-plan-within-step-budget",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="determinized_astar only: a plan may spend only the practice steps that "
            "are left, and an action whose forecast steps overshoot them is not taken "
            "(default). --no-pomdp-plan-within-step-budget tells the planner nothing "
            "about the steps left, as the Table I trees before 41ef31e6b did.",
        )
        parser.add_argument(
            "--pomdp-learn-skill-costs",
            action="store_true",
            help="Price each robot skill, like the human's, at the mean cost its "
            "executions were charged (the --skill-cost-prior-steps prior until it has "
            "run), instead of its steps times the current robot step price.",
        )
        parser.add_argument(
            "--pomdp-known-skill-cost",
            action="append",
            default=[],
            metavar="NAME=COST",
            help="Tell ours a skill's cost per execution (a human skill's too) instead of "
            "learning it. Repeatable.",
        )
        parser.add_argument(
            "--pomdp-skill-step-costs",
            type=Path,
            default=None,
            help="A SkillStepCosts JSON (scripts/skill_step_costs.py): price each robot "
            "skill at this fixed number of control steps instead of the learned "
            "per-grounding average. The practice budget is still charged real steps.",
        )

    @staticmethod
    def run(*, args: argparse.Namespace, env_cli: type[EnvironmentCli]) -> None:
        if args.record_ees_decisions:
            raise ValueError(
                "--record-ees-decisions is an EES flag; pomdp has its own decision log"
            )
        if args.ees_score_human_skills is not None:
            raise ValueError(
                "--ees-score-human-skills is an EES flag: --method pomdp already scores "
                "every human skill its practice domain does not treat as deterministic"
            )
        if args.practice_groundings != "observed":
            raise ValueError("--practice-groundings applies only to --method ees or dp")
        if getattr(args, "ees_preview_test_goals", False):
            raise ValueError("--ees-preview-test-goals applies only to --method ees")
        defaults = (
            EesMethod.model_fields["prior_alpha"].default,
            EesMethod.model_fields["prior_beta"].default,
        )
        if (args.ees_prior_alpha, args.ees_prior_beta) != defaults:
            raise ValueError(
                "--ees-prior-alpha/--ees-prior-beta are EES flags: --method pomdp takes its "
                "competence priors from its practice domain or --competence-prior-mean/-strength"
            )
        if args.pomdp_solver == "determinized_astar" and args.pomdp_search_depth is not None:
            raise ValueError(
                "--pomdp-search-depth is an expectimax flag: --pomdp-solver "
                "determinized_astar is bounded by --pomdp-max-search-iterations and the "
                "session's remaining actions, never a search depth"
            )
        domain = Tossing3DPomdpCli.DOMAINS.get(env_cli.__name__)
        if env_cli.__name__ in {"FrozenPourCli", "KitchenCli"}:
            kitchen = env_cli.__name__ == "KitchenCli"
            reset_name = "human_bulk_pour_back" if kitchen else "reset_shrimp"
            counts = tuple(args.requested_counts or (2,))
            if args.requested_count is not None:
                counts = (args.requested_count,)
            support = (
                "PickPitcher",
                "PlacePitcherAtHome",
                "PickShrimpFromTray",
                "PickShrimpFromFloor",
                "DropShrimpIntoPitcher",
                reset_name,
                *(("PickShrimpFromSurface",) if kitchen else ()),
            )
            pours = tuple(f"Pour{k}" for k in range(1, args.payload_count + 1))
            domain = SkillPlansPracticeDomain(
                deployment_horizon=3,
                deployment_plans=tuple(
                    ("PickPitcher", f"Pour{k}", "PlacePitcherAtHome") for k in counts
                ),
                belief_sources=(
                    *(
                        (
                            name,
                            PracticeExampleSource.NO_TRAINING
                            if name == reset_name
                            else PracticeExampleSource.OUTCOME,
                        )
                        for name in support
                    ),
                    *((name, PracticeExampleSource.SAMPLER) for name in pours),
                ),
                initial_competence_alpha=1.0,
                initial_competence_beta=3.0,
                default_search_depth=4,
                # The kitchen offers no Wait (KitchenSkillProvider.domain).
                deterministic_skills=frozenset() if kitchen else frozenset({"Wait"}),
                human_skill_names=frozenset({reset_name}),
                failure_effect_skills=frozenset((*support, *pours)),
                # Measured on the kitchen only; pouring3d keeps a P(solve)-only value.
                skill_steps=POURING_KITCHEN_SKILL_STEPS if kitchen else {},
                # A kitchen pour's success alternatives differ only by which dumpling
                # leaves; one branch per subset charged Pour1 and Pour2 a surprise
                # Pour3 never paid.
                merge_interchangeable_outcomes=kitchen
                and getattr(args, "pomdp_merge_interchangeable_outcomes", True),
            )
        if domain is None:
            raise ValueError(
                "--method pomdp supports tossing3d, sweepoffshelf3d, pouring3d, "
                "pouring3d_kitchen, kitchen_recycling3d, racktoserving3d and tworoutes"
            )
        competence_prior = EesCli.competence_prior(args=args)
        if args.pomdp_solver == "expectimax" and args.pomdp_search_depth is None:
            # Resolved here so config_snapshot.json records the depth actually searched.
            # Determinized A* searches no depth, so its snapshot records None.
            args.pomdp_search_depth = (
                domain.default_search_depth if isinstance(domain, PracticeDomain) else 3
            )
        # Preserve replayable simulator states, but do not render or encode frames in
        # the training process. POMDP runs reconstruct their diagnostic videos from
        # the state and decision logs after the experiment finishes.
        args.defer_rendering = True
        # Cached recursion adds interpreter frames per depth; this is not a search cutoff.
        if args.pomdp_solver == "expectimax":
            sys.setrecursionlimit(max(sys.getrecursionlimit(), 10 * args.pomdp_search_depth + 1000))
        draw_recorder = SamplerDrawRecorder.open_if_requested(args=args)
        skill_step_costs = (
            None
            if args.pomdp_skill_step_costs is None
            else dict(SkillStepCosts.load(path=args.pomdp_skill_step_costs).skill_steps)
        )
        env_cli.run_method(
            args=args,
            method_factory=lambda ctx: Tossing3DPomdpMethod(
                env=ctx.env,
                skill_provider=ctx.skill_provider,
                seed=args.seed,
                draw_recorder=draw_recorder,
                practice_try_skills=(
                    frozenset(args.practice_try_skills) if args.practice_try_skills else None
                ),
                deploy_curve_priors=EesCli.deploy_curve_priors(args=args),
                exploration_epsilon=args.exploration_epsilon,
                competence_after_first_success=args.competence_after_first_success,
                refit_samplers_every_attempt=args.refit_samplers_every_attempt,
                sampler_max_train_iters=args.sampler_max_train_iters,
                competence_from_informed_only=args.competence_from_informed_only,
                goal_pursuit_horizon=args.goal_pursuit_horizon,
                goal_pursuit_init_cycles=args.goal_pursuit_init_cycles,
                goal_pursuit_interval=args.goal_pursuit_interval,
                planning_timeout=args.planning_timeout,
                competence_window_size=args.competence_window_size,
                competence_recency_size=args.competence_recency_size,
                always_ask_reset=EesCli.always_ask_reset(args=args),
                curve_controlled_sampler=EesCli.curve_controlled_sampler(
                    args=args, provider=ctx.skill_provider
                ),
                reproduce_predicators_double_observe=args.reproduce_predicators_double_observe,
                reproduce_predicators_practice_target_history=(
                    args.reproduce_predicators_practice_target_history
                ),
                reproduce_predicators_explore_target_only=(
                    args.reproduce_predicators_explore_target_only
                ),
                reproduce_predicators_seen_task_order=args.reproduce_predicators_seen_task_order,
                reproduce_predicators_skip_perfect=args.reproduce_predicators_skip_perfect,
                reproduce_predicators_random_when_stranded=(
                    args.reproduce_predicators_random_when_stranded
                ),
                pomdp_search_depth=args.pomdp_search_depth,
                pomdp_solver=args.pomdp_solver,
                pomdp_max_search_iterations=args.pomdp_max_search_iterations,
                pomdp_plan_beyond_session=args.pomdp_plan_beyond_session,
                pomdp_plan_within_step_budget=args.pomdp_plan_within_step_budget,
                pomdp_observation_probability_weight=args.pomdp_observation_probability_weight,
                pomdp_log_full_search_tree=args.pomdp_log_full_search_tree,
                pomdp_value_bound_heuristic=args.pomdp_value_bound_heuristic,
                pomdp_draw_scope=args.pomdp_draw_scope,
                pomdp_determinized_variant=args.pomdp_determinized_variant,
                pomdp_num_rollouts=args.pomdp_num_rollouts,
                pomdp_num_samples=args.pomdp_num_samples,
                pomdp_num_particles=args.pomdp_num_particles,
                pomdp_competence_model=args.pomdp_competence_model,
                pomdp_inference_engine=args.pomdp_inference_engine,
                pomdp_competence_evidence=CompetenceEvidence(args.pomdp_competence_evidence),
                pomdp_clock_on_conditioned_only=args.pomdp_clock_on_conditioned_only,
                pomdp_grid_competence_bins=args.pomdp_grid_competence_bins,
                pomdp_grid_learning_rate_bins=args.pomdp_grid_learning_rate_bins,
                pomdp_competence_process_noise_std=args.pomdp_competence_process_noise_std,
                pomdp_learning_rate_decay=args.pomdp_learning_rate_decay,
                pomdp_learning_rate_max=args.pomdp_learning_rate_max,
                pomdp_learning_rate_process_noise_std=(args.pomdp_learning_rate_process_noise_std),
                pomdp_learning_time_scale=args.pomdp_learning_time_scale,
                pomdp_linear_cost_lambda=args.pomdp_linear_cost_lambda,
                pomdp_skill_step_costs=skill_step_costs,
                pomdp_learn_skill_costs=args.pomdp_learn_skill_costs,
                pomdp_cost_estimator=args.pomdp_cost_estimator,
                pomdp_known_skill_costs=tuple(
                    (name, float(cost))
                    for name, cost in (item.split("=", 1) for item in args.pomdp_known_skill_cost)
                ),
                **(
                    {}
                    if args.skill_cost_prior_steps is None
                    else {"skill_cost_prior_steps": args.skill_cost_prior_steps}
                ),
                pomdp_domain=Tossing3DPomdpCli.with_known_curves(
                    curves=EesCli.known_curves(args=args),
                    rates=EesCli.known_rates(args=args),
                    priors=EesCli.skill_priors(args=args),
                    domain=Tossing3DPomdpCli.with_prior_means(
                        means=args.pomdp_competence_prior_for,
                        domain=Tossing3DPomdpCli.with_competence_prior(
                            domain=(
                                domain
                                if isinstance(domain, PracticeDomain)
                                else domain(ctx.skill_provider)
                            ),
                            prior=competence_prior,
                        ),
                    ),
                ),
                decision_log=(
                    args.output_dir
                    / (
                        "pomdp_decisions.jsonl.zst"
                        if args.pomdp_compress_decision_log
                        else "pomdp_decisions.jsonl"
                    )
                    if args.output_dir is not None
                    else None
                ),
            ),
            num_cycles=args.num_cycles,
            max_steps_per_interaction=args.max_steps_per_interaction,
        )


class DpCli(EesCli):
    """Plugs DpMethod, the Deliberate Practice baseline, into the global CLI under
    --method dp. It is EES with a different practice-target choice, so it takes every
    EES flag (its priors seed DP's competence models too) plus its own."""

    class SkillValues(argparse.Action):
        """Collects repeated SKILL=VALUE floats into one dict, refusing a repeated skill."""

        def __call__(  # noqa: PLR0917
            self,
            parser: argparse.ArgumentParser,
            namespace: argparse.Namespace,
            values: str | Sequence[Any] | None,
            option_string: str | None = None,
        ) -> None:
            name, separator, raw = str(values).partition("=")
            try:
                competence = float(raw)
            except ValueError:
                competence = None
            if not separator or not name or competence is None:
                parser.error(f"{option_string} expects SKILL=VALUE, got {values!r}")
            current = dict(getattr(namespace, self.dest) or {})
            if name in current:
                parser.error(f"{option_string} names {name} twice")
            current[name] = competence
            setattr(namespace, self.dest, current)

    @staticmethod
    def unit_interval(*, value: str) -> float:
        parsed = float(value)
        if not 0.0 <= parsed <= 1.0:
            raise argparse.ArgumentTypeError(f"must be in [0, 1], got {value}")
        return parsed

    @staticmethod
    def positive_int(*, value: str) -> int:
        parsed = int(value)
        if parsed < 1:
            raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
        return parsed

    @staticmethod
    def add_arguments(*, parser: argparse.ArgumentParser) -> None:
        EesCli.add_arguments(parser=parser)
        fields = DpMethod.model_fields
        parser.add_argument(
            "--dp-budget",
            type=lambda value: EesCli.positive_float(value=value),
            required=True,
            help="DP budget B in --dp-budget-unit: cost, target episodes or executions.",
        )
        parser.add_argument(
            "--dp-budget-unit",
            choices=["cost", "episodes", "executions"],
            default=fields["dp_budget_unit"].default,
            help="Cost includes robot steps and human resets; episodes count completed target "
            "rollouts, successful or failed, excluding setup executions and human resets; "
            "executions count every completed robot try-skill run (--practice-try-skills), "
            "setup included, human resets excluded.",
        )
        parser.add_argument(
            "--dp-protocol",
            choices=["ours", "author"],
            default=fields["dp_protocol"].default,
            help="ours: the protocol every published DP number used. author: the DP "
            "authors' released code where it decides (re-solve after every target attempt, "
            "windowed competence with their acceptance rule, their Delta update, lazy skill "
            "choice, discount 0.99), on the same budget, unit and charges.",
        )
        parser.add_argument(
            "--dp-author-initial-competence",
            type=float,
            default=fields["dp_author_initial_competence"].default,
            help="--dp-protocol author: every robot skill's starting competence (upstream "
            "0.001). Unset, each starts at the competence its prior gives it.",
        )
        parser.add_argument(
            "--curve-count-setup-tries",
            action="store_true",
            help="Trial, with --curve-controlled-sampler only: a setup run of a skill also "
            "counts toward that skill's n in alpha(n). It still trains nothing else.",
        )
        parser.add_argument(
            "--dp-allocation-schedule",
            choices=["once", "period"],
            default=fields["dp_allocation_schedule"].default,
            help="Allocate once before the curriculum, or reallocate every practice period.",
        )
        parser.add_argument(
            "--dp-solver",
            choices=["gurobi", "enumeration"],
            default=fields["dp_solver"].default,
            help="Gurobi globally solves the bilinear joint allocation/policy model. "
            "Enumeration is an explicit small-problem reference, never an automatic fallback.",
        )
        parser.add_argument(
            "--dp-solver-time-limit",
            type=lambda value: EesCli.positive_float(value=value),
            default=fields["dp_solver_time_limit"].default,
            help="Total Gurobi seconds per allocation, including least-cost tie breaking; "
            "failure to certify optimality raises instead of silently proceeding.",
        )
        parser.add_argument(
            "--dp-prior-calibration",
            type=Path,
            default=None,
            help="Validated held-out per-skill DP priors. Overrides robot competence and "
            "learning-rate priors without changing EES or human scoring. Source drift raises.",
        )
        parser.add_argument(
            "--dp-initial-competence",
            action=DpCli.SkillValues,
            default={},
            metavar="SKILL=P",
            help="A robot skill's starting competence P in (0, 1), set directly as "
            "Beta(2P, 2(1-P)) with the default Delta (repeatable, one per skill). Skills not "
            "named keep the EES prior. Excludes --dp-prior-calibration.",
        )
        parser.add_argument(
            "--dp-initial-learning-rate-for",
            action=DpCli.SkillValues,
            default={},
            metavar="SKILL=D",
            help="A robot skill's own Delta prior D >= 0, finite (repeatable, one per skill); "
            "skills not named keep --dp-initial-learning-rate. Excludes --dp-prior-calibration.",
        )
        parser.add_argument(
            "--dp-initial-learning-rate",
            type=float,
            default=fields["dp_initial_learning_rate"].default,
            help="Every skill's prior Delta, its predicted competence gain per practice "
            "attempt (default 0.1, the paper's illustrative value; it gives no "
            "experimental one).",
        )
        parser.add_argument(
            "--dp-smoothing",
            type=lambda value: DpCli.unit_interval(value=value),
            default=fields["dp_smoothing"].default,
            help="The smoothing factor eps of DP's running-average Delta update, in "
            "[0, 1] (default 0.5; the paper gives no experimental value).",
        )
        parser.add_argument(
            "--dp-min-learning-rate",
            type=lambda value: EesCli.positive_float(value=value),
            default=fields["dp_min_learning_rate"].default,
            help="Floor every fitted Delta the allocator sees at this positive value "
            "(default: none, rates stay signed). Under --dp-allocation-schedule period a "
            "Delta fitted negative from a few noisy outcomes otherwise writes a skill off "
            "for the rest of the run. Not from the paper, which is silent on it.",
        )
        parser.add_argument(
            "--dp-max-skills",
            type=lambda value: DpCli.positive_int(value=value),
            default=fields["dp_max_skills"].default,
            help="Raise, rather than approximate, when more skills than this would be "
            "enumerated by the exact allocator.",
        )
        parser.add_argument(
            "--dp-max-allocations",
            type=lambda value: DpCli.positive_int(value=value),
            default=fields["dp_max_allocations"].default,
            help="Raise, rather than approximate, when the exact allocator could "
            "enumerate more allocations than this.",
        )
        parser.add_argument(
            "--dp-max-states",
            type=lambda value: DpCli.positive_int(value=value),
            default=fields["dp_max_states"].default,
            help="Raise rather than approximate when the reachable deployment MDP "
            "exceeds this many symbolic states.",
        )
        parser.add_argument(
            "--dp-preview-test-goals",
            action="store_true",
            help="DP's twin of --ees-preview-test-goals: DP's deployment MDP weighs each "
            "goal of the domain's test-task distribution once, and no training task, and "
            "every robot skill on those goals' plans is a practice candidate from the "
            "start. Without it DP solves only for the training tasks' goals.",
        )

    @staticmethod
    def check_args(*, args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
        """Directly set priors (either flag) and a calibration file exclude each other."""
        if args.dp_prior_calibration is not None and (
            args.dp_initial_competence or args.dp_initial_learning_rate_for
        ):
            parser.error(
                "--dp-initial-competence / --dp-initial-learning-rate-for exclude "
                "--dp-prior-calibration"
            )

    @staticmethod
    def run(*, args: argparse.Namespace, env_cli: type[EnvironmentCli]) -> None:
        if getattr(args, "ees_preview_test_goals", False):
            raise ValueError("--ees-preview-test-goals applies only to --method ees")
        if args.curve_count_setup_tries and not args.curve_controlled_sampler:
            raise ValueError("--curve-count-setup-tries needs --curve-controlled-sampler")
        if args.dp_prior_calibration is not None:
            calibration = DpPriorCalibration.load(path=args.dp_prior_calibration)
            if (calibration.environment, calibration.layout, calibration.variant) != (
                args.env,
                getattr(args, "layout", None),
                getattr(args, "variant", None),
            ):
                raise ValueError("DP prior calibration does not match this environment")
        draw_recorder = SamplerDrawRecorder.open_if_requested(args=args)
        env_cli.run_method(
            args=args,
            method_factory=lambda ctx: DpMethod(
                **EesCli.method_kwargs(args=args, ctx=ctx, draw_recorder=draw_recorder),
                **(
                    {}
                    if args.skill_cost_prior_steps is None
                    else {"skill_cost_prior_steps": args.skill_cost_prior_steps}
                ),
                dp_budget=args.dp_budget,
                dp_budget_unit=args.dp_budget_unit,
                dp_allocation_schedule=args.dp_allocation_schedule,
                dp_protocol=args.dp_protocol,
                dp_author_initial_competence=args.dp_author_initial_competence,
                curve_count_setup_tries=args.curve_count_setup_tries,
                dp_solver=args.dp_solver,
                dp_solver_time_limit=args.dp_solver_time_limit,
                dp_prior_calibration=args.dp_prior_calibration,
                dp_initial_competence=args.dp_initial_competence,
                dp_known_competence_curves=EesCli.known_curves(args=args),
                dp_known_learning_rates=EesCli.known_rates(args=args),
                dp_skill_priors={
                    n: (c, k, r) for n, (c, k, r, _) in EesCli.skill_priors(args=args).items()
                },
                dp_initial_learning_rate_for=args.dp_initial_learning_rate_for,
                dp_solver_log=(
                    args.output_dir / "dp_allocations.jsonl" if args.output_dir else None
                ),
                dp_initial_learning_rate=args.dp_initial_learning_rate,
                dp_smoothing=args.dp_smoothing,
                dp_min_learning_rate=args.dp_min_learning_rate,
                dp_max_skills=args.dp_max_skills,
                dp_max_allocations=args.dp_max_allocations,
                dp_max_states=args.dp_max_states,
            ),
            num_cycles=args.num_cycles,
            max_steps_per_interaction=args.max_steps_per_interaction,
        )


class RandomSkillsCli:
    """Plugs RandomSkillsMethod into the global CLI under --method random-skills.
    Lives alongside RandomSkillsMethod under methods/practice_makes_perfect/ (not
    environments/lightswitch/), matching methods/oracle/cli.py's SkillOracleCli
    precedent: a method-CLI is method-specific glue, not environment-specific. A
    static-method container, never instantiated, same as every other
    business-logic class in this project."""

    @staticmethod
    def add_arguments(*, parser: argparse.ArgumentParser) -> None:
        """RandomSkillsMethod's own RNG reuses the global --seed (already
        registered by hitl_pmp/cli.py), so there's no separate seed flag here.

        --num-cycles defaults to 0 because this baseline never learns, so a single
        evaluation sweep tells you everything -- but it still accepts the flag, so
        it can be run over the *same* transition budget as --method ees when the
        two need to appear on one chart (this baseline collects transitions
        without improving, which is exactly the paper's point about it)."""
        PracticeCycleCli.add_arguments(parser=parser, default_num_cycles=0, default_max_steps=150)

    @staticmethod
    def run(*, args: argparse.Namespace, env_cli: type[EnvironmentCli]) -> None:
        env_cli.run_method(
            args=args,
            method_factory=lambda ctx: RandomSkillsMethod(
                env=ctx.env, skill_provider=ctx.skill_provider, seed=args.seed
            ),
            num_cycles=args.num_cycles,
            max_steps_per_interaction=args.max_steps_per_interaction,
        )
