"""Compose the practice and evaluation scenes for --env cleanup."""

import argparse
from collections.abc import Callable

from hitl_pmp.core.method.method import Method
from hitl_pmp.core.method.skill_provider import DomainContext
from hitl_pmp.humans.oracle import UnconditionalHumanOracle

from .environment import CleanupEnvironment
from .problem import CleanupProblem
from .skill_provider import CleanupOracle, CleanupSkillProvider
from .tasks import CleanupTasks


class CleanupCli:
    @staticmethod
    def add_arguments(*, parser: argparse.ArgumentParser) -> None:
        fields = CleanupEnvironment.model_fields
        for flag, field, text in (
            ("--top-reward", "top_reward", "What clearing into the top drawer is worth"),
            ("--middle-reward", "middle_reward", "What clearing into the middle drawer is worth"),
            ("--bottom-reward", "bottom_reward", "What clearing into the bottom drawer is worth"),
            ("--box-half-width", "box_half_width", "Each skill's success box, either side"),
            ("--noise-std", "noise_std", "Execution noise on each parameter"),
        ):
            parser.add_argument(flag, type=float, default=fields[field].default, help=text)
        parser.add_argument("--test-env-seed-offset", type=int, default=10000)
        parser.add_argument("--human-reset", action=argparse.BooleanOptionalAction, default=True)

    @staticmethod
    def build_problem(*, args: argparse.Namespace, practice: bool) -> CleanupProblem:
        """Practice and evaluation draw execution noise from streams of their own."""
        env = CleanupEnvironment(
            top_reward=args.top_reward,
            middle_reward=args.middle_reward,
            bottom_reward=args.bottom_reward,
            box_half_width=args.box_half_width,
            noise_std=args.noise_std,
            seed=args.seed + (0 if practice else args.test_env_seed_offset),
        )
        env.hard_reset()
        return CleanupProblem(env=env, tasks=CleanupTasks(env=env), human=UnconditionalHumanOracle)

    @staticmethod
    def context(*, args: argparse.Namespace, problem: CleanupProblem) -> DomainContext:
        return DomainContext(
            env=problem.env,
            oracle=CleanupOracle(env=problem.env),
            skill_provider=CleanupSkillProvider(
                env=problem.env, offer_human_reset=args.human_reset
            ),
            test_task_goals=(problem.tasks.goal(),),
        )

    @staticmethod
    def run_method(
        *,
        args: argparse.Namespace,
        method_factory: Callable[[DomainContext], Method],
        num_cycles: int,
        max_steps_per_interaction: int,
    ) -> None:
        """Never reached: Cleanup runs only under the step protocol."""
        del args, method_factory, num_cycles, max_steps_per_interaction
        raise ValueError("--env cleanup runs only under --practice-step-budget")
