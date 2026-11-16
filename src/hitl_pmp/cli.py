"""The global CLI: pick an environment, then drive a registered core.Method through
PracticeLoop (--method) -- the one execution harness every Method runs through,
whether it learns or not (a non-learning Method, e.g. a privileged oracle, is simply
--num-cycles 0 through the same loop; see practice_loop.py's own docstring). Every
flag is named -- no positional arguments anywhere.

Global flags (--seed, --num-test-tasks, --env, --method) are generic runner concepts
meaningful for any environment/method. Environment-specific flags depend on --env's
value, and a method's own flags come from its own add_arguments:
    python -m hitl_pmp.cli --env lightswitch --method skill-oracle --num-test-tasks 5

Every environment plugs into this file by having its own cli.py that exposes an
add_arguments(*, parser) pair (see environments/lightswitch/cli.py's LightSwitchCli)
and registering itself in ENVIRONMENTS below, purely for its own config flags
(--grid-size etc.) -- an environment is never run directly, only via a --method that
wires itself to it. Every method plugs in the same way via its own
add_arguments(*, parser)/run(*, args) pair, registering in METHODS -- this file
itself has no domain- or method-specific knowledge.
"""

import argparse
import sys
from pathlib import Path
from typing import ClassVar

from hitl_pmp.cli_protocols import EnvironmentCli, MethodCli, StepProtocolEnvironment
from hitl_pmp.environments.ballring.cli import BallRingCli
from hitl_pmp.environments.cleanup.cli import CleanupCli
from hitl_pmp.environments.cleanup.step_protocol import CleanupStepProtocol
from hitl_pmp.environments.kitchen_recycling3d.cli import KitchenRecyclingCli
from hitl_pmp.environments.kitchen_recycling3d.step_protocol import KitchenRecyclingStepProtocol
from hitl_pmp.environments.lightswitch.cli import LightSwitchCli
from hitl_pmp.environments.pouring3d.kitchen.cli import KitchenCli
from hitl_pmp.environments.pouring3d.kitchen.step_protocol import KitchenStepProtocol
from hitl_pmp.environments.pouring3d.practice.cli import FrozenPourCli
from hitl_pmp.environments.pouring3d.practice.step_protocol import FrozenPourStepProtocol
from hitl_pmp.environments.racktoserving3d.cli import RackServingCli
from hitl_pmp.environments.racktoserving3d.step_protocol import RackServingStepProtocol
from hitl_pmp.environments.sweepoffshelf3d.cli import SweepOffShelf3DCli
from hitl_pmp.environments.sweepoffshelf3d.step_protocol import SweepOffShelf3DStepProtocol
from hitl_pmp.environments.tossing3d.cli import Tossing3DCli
from hitl_pmp.environments.tossing3d.real.cli import Tossing3DRealCli
from hitl_pmp.environments.tossing3d.real.step_protocol import Tossing3DRealStepProtocol
from hitl_pmp.environments.tossing3d.step_protocol import Tossing3DStepProtocol
from hitl_pmp.environments.tossingroom.cli import (
    TossingRoomCli,
)
from hitl_pmp.environments.tworoutes.cli import TwoRoutesCli
from hitl_pmp.environments.tworoutes.step_protocol import TwoRoutesStepProtocol
from hitl_pmp.launch_gate import LaunchGate
from hitl_pmp.methods.oracle.cli import SkillOracleCli
from hitl_pmp.methods.practice_makes_perfect.cli import (
    DpCli,
    EesCli,
    RandomSkillsCli,
    Tossing3DPomdpCli,
)
from hitl_pmp.practice_loop import PracticeResetPolicy
from hitl_pmp.presets.preset import CliPreset

# Registering tossing3d here costs nothing on a machine without KINDER: importing
# Tossing3DCli imports no simulator (see environments/tossing3d/kinder_backend.py), so
# --env lightswitch still works, --help still lists every flag, and only actually
# *running* --env tossing3d needs the optional dependency.
ENVIRONMENTS: dict[str, type[EnvironmentCli]] = {
    "pouring3d": FrozenPourCli,
    "pouring3d_kitchen": KitchenCli,
    "ballring": BallRingCli,
    "kitchen_recycling3d": KitchenRecyclingCli,
    "lightswitch": LightSwitchCli,
    "racktoserving3d": RackServingCli,
    "sweepoffshelf3d": SweepOffShelf3DCli,
    "tossing3d": Tossing3DCli,
    # The same domain on the real TidyBot, or a fake robot: see tossing3d/real/cli.py.
    "tossing3d_real": Tossing3DRealCli,
    # Tossing Room: split `ThrowTrash`/`ThrowRecycling` lifted skills, with the item
    # WEIGHT drawn at pickup off a per-task pre-sampled array instead of frozen into the
    # task's initial state, and the bin throw distance fixed. Drawing the weight at
    # pickup is a BUG FIX, not a variant: --practice-reset-policy never freezes every
    # state feature no action writes -- including the sampler's own input row -- at its
    # hard_reset value, so under the old frozen-weight domains a reset-free arm practised
    # at ONE point of the task distribution. Drawing at pickup puts the variation on an
    # action the robot takes. The three forks that carried the frozen-weight defect
    # (`tossingroom`, `tossingroomsplit`, `tossingroomsplitidentity`) are retired; their
    # published results stay in docs/experiment-logs/ behind staleness notes.
    "tossingroom": TossingRoomCli,
    # A toy with no physics: two routes to one goal, one of which needs a human reset.
    "tworoutes": TwoRoutesCli,
    # The DP paper's Cleanup, as a parameterised surrogate with no physics.
    "cleanup": CleanupCli,
}


# The domains `--practice-step-budget` (the step protocol, `step_protocol.py`) can run.
STEP_PROTOCOL_ENVIRONMENTS: dict[str, type[StepProtocolEnvironment]] = {
    "pouring3d": FrozenPourStepProtocol,
    "pouring3d_kitchen": KitchenStepProtocol,
    "kitchen_recycling3d": KitchenRecyclingStepProtocol,
    "racktoserving3d": RackServingStepProtocol,
    "sweepoffshelf3d": SweepOffShelf3DStepProtocol,
    "tossing3d": Tossing3DStepProtocol,
    "tossing3d_real": Tossing3DRealStepProtocol,
    "tworoutes": TwoRoutesStepProtocol,
    "cleanup": CleanupStepProtocol,
}


METHODS: dict[str, type[MethodCli]] = {
    "skill-oracle": SkillOracleCli,
    "random-skills": RandomSkillsCli,
    "ees": EesCli,
    "dp": DpCli,
    "pomdp": Tossing3DPomdpCli,
}


class Cli:
    """The global CLI dispatcher. A static-method container, never instantiated,
    same as every other business-logic class in this project (including
    LightSwitchCli, which this delegates to once --env is known)."""

    @staticmethod
    def parse_positive_int(*, value: str) -> int:
        parsed = int(value)
        if parsed < 1:
            raise argparse.ArgumentTypeError(f"must be >= 1, got {parsed}")
        return parsed

    @staticmethod
    def parse_positive_float(*, value: str) -> float:
        parsed = float(value)
        if not parsed > 0 or parsed == float("inf"):
            raise argparse.ArgumentTypeError(f"must be a finite number > 0, got {value}")
        return parsed

    @staticmethod
    def add_global_arguments(*, parser: argparse.ArgumentParser) -> None:
        LaunchGate.add_argument(parser=parser)
        parser.add_argument(
            "--preset",
            choices=CliPreset.names(),
            default=None,
            help="A committed set of flag values (src/hitl_pmp/presets/<name>.json) "
            "applied as defaults: any flag given explicitly still wins, and every value "
            "lands in config_snapshot.json like a typed-in one.",
        )
        parser.add_argument(
            "--practice-step-budget",
            type=lambda value: Cli.parse_positive_int(value=value),
            default=None,
        )
        parser.add_argument(
            "--practice-episode-budget",
            type=lambda value: Cli.parse_positive_int(value=value),
            default=None,
            metavar="N",
            help="Step protocol: end practice once N practice tries have completed, a try "
            "being one execution of a skill with learnable parameters that ran to its "
            "end (failed and refused tries included; setup skills, STOPs, human resets "
            "and a try the step budget cut are not tries). Practice ends right after the "
            "N-th try is observed and learned from. Requires --practice-step-budget, "
            "which stays in force as the backstop: a run it ends first says so in "
            "status.json (practice_endpoint, practice_episode_budget_reached).",
        )
        parser.add_argument(
            "--measurement-interval-episodes",
            type=lambda value: Cli.parse_positive_int(value=value),
            default=None,
            metavar="K",
            help="With --practice-episode-budget: also measure the policy right after "
            "every K-th completed try (beside --measurement-interval-steps' thresholds), "
            "as it stands inside the session. The last try is covered by the final "
            "measurement.",
        )
        parser.add_argument(
            "--evaluate-only",
            action="store_true",
            help="Step protocol: build the run exactly as a fresh one (same seed, preset "
            "and method factory), measure the untrained policy once -- the step-0 "
            "measurement -- and exit: no practice, no learning update, no checkpoint, no "
            "restore prompt. --practice-step-budget is optional and ignored (recorded in "
            "config_snapshot.json as given). Refused with --resume.",
        )
        parser.add_argument("--stop-after-perfect-evaluations", type=int, default=0)
        parser.add_argument(
            "--no-early-stop",
            action="store_true",
            help="Step protocol: continue to the budget despite perfect evaluations, STOPs, "
            "or no-progress sessions. Charge an explicit STOP step for a zero-step session. "
            "External STOP files, execution errors and an explicit --repeated-stop-limit "
            "still terminate the run.",
        )
        parser.add_argument(
            "--initial-measurement",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Measure the untrained policy at practice step 0 (step protocol). With "
            "--env tossing3d_real it runs in this process, after practice's scene is set "
            "up, and the person then puts that scene back before practice starts.",
        )
        parser.add_argument(
            "--checkpoint-cycles",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="Write <output-dir>/checkpoint.pickle at the end of every practice cycle "
            "(step protocol), so an interrupted run can be resumed with --resume. On by "
            "default for --env tossing3d_real; simulated Tossing and kitchen recycling opt in.",
        )
        parser.add_argument(
            "--stop-after-cycles",
            type=lambda value: Cli.parse_positive_int(value=value),
            default=None,
            help="Pause after this many additional complete practice cycles, settling "
            "evaluations and writing a resumable checkpoint. Requires --checkpoint-cycles. "
            "Operational only: omit or change this flag on --resume; keep the original budget.",
        )
        parser.add_argument(
            "--resume",
            type=Path,
            default=None,
            metavar="OUTPUT_DIR",
            help="Carry on the interrupted step-protocol run in OUTPUT_DIR from its last "
            "cycle checkpoint. Pass the original command's flags too: a resolved config "
            "that differs from OUTPUT_DIR/config_snapshot.json is refused. The scene is "
            "re-observed on the real robot; supported simulators restore full engine state. "
            "A cycle cut off part-way is discarded.",
        )
        parser.add_argument(
            "--stop-on-no-practice-action",
            action="store_true",
            help="End the run when a practice session executes zero actions. Off by "
            "default; on reproduces step-protocol runs recorded before it was opt-in.",
        )
        parser.add_argument(
            "--repeated-stop-limit",
            type=lambda value: Cli.parse_positive_int(value=value),
            default=None,
            metavar="K",
            help="End practice as repeated_stop after K STOP-only sessions in a row (step "
            "protocol), with or without --no-early-stop, which leaves the other early stops "
            "off. Unset: 10, or no limit under --no-early-stop.",
        )
        parser.add_argument(
            "--repeated-zero-step-limit",
            type=lambda value: Cli.parse_positive_int(value=value),
            default=5,
            help="End practice after this many sessions in a row that execute actions "
            "but no robot control step and no human reset (step protocol). A STOP's own "
            "charge is not a control step; a STOP-only session is left to repeated_stop.",
        )
        parser.add_argument(
            "--repeated-zero-step-call-limit",
            type=lambda value: Cli.parse_positive_int(value=value),
            default=20,
            metavar="K",
            help="End practice as repeated_zero_step_calls after K robot skill calls in a "
            "row that execute no control step, with no human reset and no moving robot "
            "call between them, counted across session boundaries (step protocol). STOP "
            "decisions are not robot calls: they neither extend nor break the count. Off "
            "under --no-early-stop. --repeated-zero-step-limit still counts sessions.",
        )
        parser.add_argument(
            "--practice-cost-config",
            type=Path,
            default=None,
            help="Shared step-cost JSON: robot step and per-human-skill prices. Required "
            "by every domain that offers a human reset (the step-protocol domains); "
            "the cycle-mode PracticeLoop reads none.",
        )
        parser.add_argument(
            "--measurement-interval-steps",
            type=lambda value: Cli.parse_positive_int(value=value),
            default=1700,
        )
        parser.add_argument(
            "--extra-measurement-steps",
            nargs="+",
            type=lambda value: Cli.parse_positive_int(value=value),
            default=[],
            help="Step protocol: practice steps measured as well as every "
            "--measurement-interval-steps multiple, e.g. 5000 10000 to see learning "
            "before the first 25,000-step checkpoint. Duplicates are measured once.",
        )
        parser.add_argument(
            "--measure-after-learning-updates",
            nargs="+",
            type=lambda value: Cli.parse_positive_int(value=value),
            default=[],
            metavar="K",
            help="Step protocol: also measure right after the K-th learning update, for "
            "each K listed (e.g. 1 2 4), beside every --measurement-interval-steps "
            "multiple. Unlike a fixed practice step, it never measures a policy no update "
            "has fitted. Evaluations spawned beside practice only; tossing3d_real has "
            "--measure-every-cycles.",
        )
        parser.add_argument(
            "--human-skill-steps", type=lambda value: Cli.parse_positive_int(value=value), default=1
        )
        parser.add_argument(
            "--evaluation-control-steps",
            type=lambda value: Cli.parse_positive_int(value=value),
            default=500,
        )
        parser.add_argument(
            "--evaluation-max-pour-attempts",
            type=lambda value: Cli.parse_positive_int(value=value),
            default=None,
            help="Step protocol: end a held-out task unsolved once this many of its "
            "one-shot skills (the pouring domains' Pours) have failed, with the domain's "
            "reason (pour_failed). Default: no limit. Practice is unaffected.",
        )
        parser.add_argument(
            "--evaluation-workers",
            type=lambda value: Cli.parse_positive_int(value=value),
            default=1,
            help="Step protocol: run each evaluation's test tasks in up to this many "
            "concurrent processes (one fresh process per task), beside practice. 1 runs "
            "them one after another in one process. More than 1 needs "
            "--evaluation-task-rng per-task.",
        )
        parser.add_argument(
            "--evaluation-task-rng",
            choices=("shared", "per-task"),
            default="shared",
            help="Step protocol: 'shared' carries one deployment RNG from test task to "
            "test task, so a task depends on the tasks before it; 'per-task' reseeds "
            "every RNG from the snapshot and the task before each task.",
        )
        parser.add_argument(
            "--evaluation-policy",
            choices=("method", "shared-ees"),
            default=None,
            help="Step protocol: the deployment policy encoded in new snapshots. "
            "Default for Tossing simulation: method (DP's absorbing-failure task MDP; "
            "Curtis/expectimax's finite-horizon pick/open/toss policy; EES's planner). "
            "Other environments retain shared-ees. Old snapshots retain their saved policy.",
        )
        parser.add_argument(
            "--evaluation-task-timeout-seconds",
            type=lambda value: Cli.parse_positive_float(value=value),
            default=None,
            help="Step protocol: terminate and report an evaluation process (with "
            "--evaluation-workers > 1, one task's) still running after this long.",
        )
        parser.add_argument(
            "--env",
            choices=sorted(ENVIRONMENTS),
            required=True,
            default=argparse.SUPPRESS,
            help="Which environment to run. Determines which other flags are valid. "
            "Also reserves this name and --seed/--num-test-tasks/--output-dir/--method: "
            "no environment's own add_arguments may redefine them (argparse itself will "
            "raise a clear conflicting-option-string error if one ever tries).",
        )
        parser.add_argument(
            "--method",
            choices=sorted(METHODS),
            required=True,
            default=argparse.SUPPRESS,
            help="Which core.Method to drive through PracticeLoop. Determines which "
            "method-specific flags are valid.",
        )
        parser.add_argument(
            "--seed",
            type=int,
            default=0,
            help="Base RNG seed for task sampling. Meaning of derived streams (e.g. "
            "train/test) is up to the selected environment.",
        )
        parser.add_argument(
            "--num-test-tasks",
            type=lambda value: Cli.parse_positive_int(value=value),
            default=10,
            help="Number of test tasks to evaluate the policy on. Must be >= 1. Drawn "
            "once and reused by every evaluation sweep. 10 is the paper's own value "
            "(active_sampler_learning.yaml's num_test_tasks).",
        )
        parser.add_argument(
            "--output-dir",
            type=Path,
            default=None,
            help="If set, additionally write <output-dir>/stats.json (the run's "
            "Metrics) and render demo episodes to <output-dir>/episode*.mp4. "
            "Disabled (nothing written) if omitted.",
        )
        parser.add_argument(
            "--practice-reset-policy",
            type=PracticeResetPolicy,
            choices=list(PracticeResetPolicy),
            default=PracticeResetPolicy.SCHEDULED,
            help="Whether each interaction period starts by putting the environment "
            "back to its train task's initial state. 'scheduled' (the default) is the "
            "long-standing behaviour: one reset at the top of every period, plus "
            "whatever --practice-reset-interval adds within it. 'never' turns the "
            "per-period reset off entirely, so practice state runs continuously across "
            "period boundaries -- the reset-free condition. 'never' is incompatible "
            "with --practice-reset-interval, and is only meaningful on an environment "
            "whose evaluation runs on its own instance (tossingroom and tossing3d "
            "today).",
        )
        parser.add_argument(
            "--practice-reset-interval",
            type=lambda value: Cli.parse_positive_int(value=value),
            default=None,
            help="Put the environment back to the current practice task's initial "
            "state every N steps *within* an interaction period, without ending the "
            "cycle or retraining. Omitted (the default) means the only reset is the "
            "one at the top of each cycle, so reset frequency is whatever "
            "--max-steps-per-interaction happens to be. Set it to decouple how often "
            "the robot is rescued from how often the method refits.",
        )
        parser.add_argument(
            "--record-full-loop",
            type=Path,
            default=None,
            help="Record the ENTIRE outer loop to this .mp4: every practice period, "
            "every evaluation episode of every sweep, and every environment reset, in "
            "one continuous seekable timeline, with a status bar showing which phase "
            "the loop is in and a distinct marker per reset kind. Independent of "
            "--output-dir/--num-render-checkpoints, which record evaluation episodes "
            "only. Off by default; a recorded run takes exactly the same actions as an "
            "unrecorded one, it just renders far more of them, so keep the run small "
            "(a few cycles) if the point is to see the structure.",
        )
        parser.add_argument(
            "--record-sampler-draws",
            action="store_true",
            help="Additionally write <output-dir>/sampler_draws.jsonl: one line per "
            "sampler-backed practice execution, carrying the parameters the learned "
            "sampler chose, which pool chose them, whether the skill's add effects "
            "held, and the post-action features of the objects it bound. A sibling of "
            "stats.json rather than a field in it -- stats.json's byte-stability is "
            "what verifies a change did not alter results. Off by default and a pure "
            "observer: a recorded run takes the same actions and writes a "
            "byte-identical stats.json. Only a Method that consults a sampler (--method "
            "ees) writes anything.",
        )
        parser.add_argument(
            "--record-skill-competence",
            action="store_true",
            help="Additionally write <output-dir>/competence_log.jsonl: one line per "
            "(evaluation checkpoint, ground skill) pair, carrying that ground skill's "
            "currently tracked competence -- the same posterior mean its plan costs "
            "are computed from (sum(-log(competence))), which was previously never "
            "persisted anywhere. A sibling of stats.json rather than a field in it, "
            "for the same byte-stability reason as --record-sampler-draws. Off by "
            "default and a pure observer: a recorded run takes the same actions and "
            "writes a byte-identical stats.json. Only a Method that tracks a "
            "competence model (--method ees) writes anything.",
        )
        parser.add_argument(
            "--record-episode-traces",
            action="store_true",
            help="Additionally write <output-dir>/episode_traces.jsonl: one line per "
            "step of every evaluation episode of every sweep, carrying the action "
            "taken, which skill produced it, and the resulting state -- the full "
            "trajectory TaskOutcome's solved/unsolved bit cannot answer questions "
            "like step-by-step trace length from. A sibling of stats.json rather "
            "than a field in it, for the same byte-stability reason as "
            "--record-sampler-draws. Off by default and a pure observer: a recorded "
            "run takes the same actions and writes a byte-identical stats.json.",
        )
        parser.add_argument(
            "--record-wandb",
            action="store_true",
            help="Additionally mirror this run's evaluation sweeps into Weights & "
            "Biases: one logged point per sweep keyed on num_online_transitions, the "
            "resolved argparse namespace as the run config, and a summary at the end. "
            "Offline unless WANDB_MODE says otherwise, writing to <output-dir>/wandb/ "
            "so it lands beside stats.json and needs no network or credential; sync "
            "later with `wandb sync`. Off by default and a pure observer: a recorded "
            "run takes the same actions and writes a byte-identical stats.json. Needs "
            "--output-dir and the optional wandb dependency (pip install -e '.[wandb]'), "
            "and says so up front rather than mid-run if either is missing.",
        )
        parser.add_argument(
            "--wandb-tag",
            action="append",
            default=None,
            help="An additional tag to attach to this run's W&B record, on top of the "
            "--env/--method tags every run already gets (see WandbResultsWriter.tags). "
            "Repeatable (--wandb-tag foo --wandb-tag bar attaches both) so a whole "
            "experiment's runs can be filtered to in the W&B UI regardless of what "
            "else the shared project history holds. No effect without --record-wandb.",
        )
        parser.add_argument(
            "--re-run",
            action="store_true",
            help="Authorise repeating an experiment that has already been recorded. "
            "A results writer that indexes runs by name (--record-wandb) checks at "
            "setup that this run's name is not already taken by a DIFFERENT "
            "configuration, so that one experiment has one canonical run; an existing "
            "run whose configuration is identical to this one's is a deliberate repeat "
            "and needs this flag. Deliberately narrow: it authorises one identical "
            "re-run, and does NOT silence the other case, where an existing run of the "
            "same name has a different configuration -- that means the run namer is "
            "missing an axis of variation, which is a bug to fix rather than to "
            "override. No effect without a writer that checks (nothing checks offline: "
            "there is no API to ask).",
        )
        parser.add_argument(
            "--num-render-checkpoints",
            type=lambda value: Cli.parse_positive_int(value=value),
            default=1,
            help="How many evaluation sweeps to record, spread evenly from before "
            "any practice through the end of training. 1 (default) records only "
            "the finished policy; a larger value produces a visible progression. "
            "Only meaningful with --output-dir and a learning --method.",
        )

    @staticmethod
    def parse_args(*, argv: list[str] | None = None) -> argparse.Namespace:
        # --env/--method determine which other flags are valid, so they can't all
        # be registered up front. A plain two-pass parse_known_args here would exit
        # early on --help before ever reaching those specific flags (argparse's
        # help action fires mid-scan, during the *first* pass) -- so this discovery
        # pass disables its own help handling and doesn't require --env/--method,
        # purely to learn their values without ever printing anything or exiting.
        # The real parser built below always has the full flag set (global + the
        # selected environment's/method's), so it's the one that ever shows --help
        # or reports a genuine "missing --env"/"missing --method" error.
        discovery = argparse.ArgumentParser(add_help=False)
        discovery.add_argument("--env", choices=sorted(ENVIRONMENTS))
        discovery.add_argument("--method", choices=sorted(METHODS))
        discovery.add_argument("--preset", choices=CliPreset.names())
        known_args, _ = discovery.parse_known_args(argv)

        parser = argparse.ArgumentParser(
            description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
        )
        Cli.add_global_arguments(parser=parser)
        if known_args.env is not None:
            ENVIRONMENTS[known_args.env].add_arguments(parser=parser)
        if known_args.method is not None:
            METHODS[known_args.method].add_arguments(parser=parser)
        if known_args.preset is not None and known_args.env and known_args.method:
            CliPreset.load(name=known_args.preset).apply(
                parser=parser, env=known_args.env, method=known_args.method
            )
        args = parser.parse_args(argv)
        # An environment may name the expectimax depth its runs default to (the real
        # robot's canonical 6). Expectimax only: determinized A* refuses any depth.
        environment_depth = getattr(ENVIRONMENTS.get(args.env), "EXPECTIMAX_SEARCH_DEPTH", None)
        if (
            environment_depth is not None
            and getattr(args, "pomdp_solver", None) == "expectimax"
            and args.pomdp_search_depth is None
        ):
            args.pomdp_search_depth = environment_depth
        # A method may refuse flag combinations argparse cannot express on its own.
        method_check = getattr(METHODS.get(args.method), "check_args", None)
        if method_check is not None:
            method_check(args=args, parser=parser)
        if args.evaluate_only and args.resume is not None:
            parser.error("--evaluate-only measures a fresh run's policy; it cannot --resume")
        step_protocol = args.practice_step_budget is not None or args.evaluate_only
        if args.practice_episode_budget is not None and args.practice_step_budget is None:
            parser.error(
                "--practice-episode-budget needs --practice-step-budget as its backstop: "
                "a method can spend a whole run on skills that are not episodes"
            )
        if args.measurement_interval_episodes is not None and args.practice_episode_budget is None:
            parser.error("--measurement-interval-episodes requires --practice-episode-budget")
        if args.preset is not None and not step_protocol:
            # A preset prices practice with its cost file, which only the step protocol
            # reads: in cycle mode the run would silently not be the preset's arm.
            parser.error(f"--preset {args.preset} runs only under --practice-step-budget")
        if args.env in STEP_PROTOCOL_ENVIRONMENTS:
            # These domains offer human resets, and only a costs file prices one; the
            # cycle-mode PracticeLoop reads none, so they run only under the step
            # protocol.
            if not step_protocol:
                parser.error(
                    f"--env {args.env} offers human resets and runs only under "
                    "--practice-step-budget (or --evaluate-only)"
                )
            if args.practice_cost_config is None:
                parser.error(f"--env {args.env} needs --practice-cost-config")
        return args

    OBSERVATION_WEIGHT_FLAG: ClassVar[str] = "--pomdp-observation-probability-weight"

    @staticmethod
    def require_explicit_observation_weight(*, argv: list[str], args: argparse.Namespace) -> None:
        """Refuse a pomdp launch that leaves the observation weight at its default.

        At the 0.1 default the w * (-ln p) charge on practice outcomes makes STOP beat
        practising at the priors, so the arm silently never practises; that has broken
        four launches. The default stays 0.1 so earlier results keep their meaning; a
        launch must say which weight it means, or use a preset that does.
        """
        if not hasattr(args, "pomdp_observation_probability_weight") or args.preset:
            return
        flag = Cli.OBSERVATION_WEIGHT_FLAG
        # argparse accepts `--flag=value` and any unambiguous prefix of the flag.
        if any(
            len(name := token.split("=", 1)[0]) > len("--pomdp-o") and flag.startswith(name)
            for token in argv
        ):
            return
        raise SystemExit(
            f"error: --method {args.method} needs {flag} set explicitly (or a --preset). "
            "At its 0.1 default the planner prefers STOP to practising at the priors; "
            "the canonical arms use 0.0. Pass 0.1 to keep the old behaviour."
        )

    @staticmethod
    def main(*, argv: list[str] | None = None) -> None:
        args = Cli.parse_args(argv=argv)
        Cli.require_explicit_observation_weight(
            argv=sys.argv[1:] if argv is None else argv, args=args
        )
        if args.practice_step_budget is not None or args.evaluate_only:
            from hitl_pmp.step_protocol import StepProtocolEntry

            if args.env not in STEP_PROTOCOL_ENVIRONMENTS:
                raise ValueError(f"The step protocol does not support --env {args.env}")
            LaunchGate.enforce(domain=args.env, override=args.skip_skill_benchmark_gate)
            StepProtocolEntry.run(
                args=args,
                method_cli=METHODS[args.method],
                env_cli=ENVIRONMENTS[args.env],
                environment=STEP_PROTOCOL_ENVIRONMENTS[args.env],
            )
            return
        # cli.py is the one place allowed to import both environments/ and methods/,
        # so it is where the selected env-CLI (its composition root) and method-CLI
        # are wired together -- the method-CLI drives `env_cli.run_method`, so a
        # method never imports a specific environment.
        METHODS[args.method].run(args=args, env_cli=ENVIRONMENTS[args.env])


if __name__ == "__main__":
    Cli.main()
