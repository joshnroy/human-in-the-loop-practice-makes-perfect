"""The step protocol's hooks for Cleanup: one control step per robot skill."""

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from hitl_pmp.cli_protocols import SimulatedStepProtocolHooks
from hitl_pmp.core.method.skill_provider import DomainContext
from hitl_pmp.core.problem.environment.types import Action, State
from hitl_pmp.core.problem.problem import Problem
from hitl_pmp.core.problem.tasks.types import Task
from hitl_pmp.recording.run_record.types import RecordingHeader
from hitl_pmp.recording.run_record.writer import RunRecordWriter

from .cli import CleanupCli
from .environment import HUMAN_RESET, ROBOT_SKILL_NAMES, CleanupEnvironment
from .problem import CleanupProblem
from .skill_provider import CleanupSkillProvider


class CleanupStepProtocol(SimulatedStepProtocolHooks):
    @staticmethod
    def env(*, problem: Problem) -> CleanupEnvironment:
        assert isinstance(problem.env, CleanupEnvironment)
        return problem.env

    @staticmethod
    def build_practice_problem(*, args: argparse.Namespace) -> CleanupProblem:
        return CleanupCli.build_problem(args=args, practice=True)

    @staticmethod
    def build_evaluation_problem(*, args: argparse.Namespace) -> CleanupProblem:
        return CleanupCli.build_problem(args=args, practice=False)

    @staticmethod
    def evaluation_pool() -> None:
        return None

    @staticmethod
    def practice_context(*, args: argparse.Namespace, problem: Problem) -> DomainContext:
        assert isinstance(problem, CleanupProblem)
        return CleanupCli.context(args=args, problem=problem)

    @staticmethod
    def evaluation_skill_provider(*, problem: Problem) -> CleanupSkillProvider:
        return CleanupSkillProvider(
            env=CleanupStepProtocol.env(problem=problem), offer_human_reset=False
        )

    @staticmethod
    def evaluation_progress(
        *, problem: Problem, index: int, label: str, task: int, num_tasks: int
    ) -> None:
        """What practice learned is in the snapshot's samplers, not the scene."""
        del problem, index, label, task, num_tasks

    @staticmethod
    def live_state(*, env: CleanupEnvironment) -> dict[str, list[float]]:
        return {"robot": [float(v) for v in env.get_current_state()[env.robot]]}

    @staticmethod
    def attach_recording(
        *, args: argparse.Namespace, problem: Problem, output_path: Path
    ) -> RunRecordWriter:
        env = CleanupStepProtocol.env(problem=problem)
        return RunRecordWriter(
            output_path=output_path,
            header=RecordingHeader(environment="cleanup", method=args.method, run_seed=args.seed),
            state_provider=lambda: CleanupStepProtocol.live_state(env=env),
        )

    @staticmethod
    def human_skill_names() -> dict[str, str]:
        return {HUMAN_RESET: HUMAN_RESET}

    @staticmethod
    def task_seed(*, task: Task) -> int:
        del task
        return 0

    @staticmethod
    def goal_check(*, problem: Problem, task: Task) -> Callable[[], bool]:
        env = CleanupStepProtocol.env(problem=problem)
        return lambda: task.goal.is_satisfied(state=env.get_current_state())

    @staticmethod
    def interrupted(*, problem: Problem, action: Action) -> None:
        del problem, action

    @staticmethod
    def adopt_interrupted_skill(*, problem: Problem, action: Action, reason: str) -> State:
        """A refused step changed nothing, so the scene is the one before it."""
        del action
        env = CleanupStepProtocol.env(problem=problem)
        env.last_error = reason
        return env.get_current_state()

    @staticmethod
    def one_shot_failure_reason(*, action: Action) -> str | None:
        """Every robot skill is one-shot in evaluation (`--evaluation-max-pour-attempts
        1`): a failure ends the task, as DP's absorbing failure state does."""
        values = np.asarray(action, dtype=float)
        if values.shape != (3,) or not 0 <= values[0] < len(ROBOT_SKILL_NAMES):
            return None
        return "skill_failed"

    @staticmethod
    def last_skill_error(*, problem: Problem) -> str | None:
        return CleanupStepProtocol.env(problem=problem).last_error

    @staticmethod
    def last_skill_trace(*, problem: Problem) -> dict[str, Any] | None:
        env = CleanupStepProtocol.env(problem=problem)
        return {"flags": env.flags(), "success": env.last_success}
